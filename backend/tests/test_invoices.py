"""Invoices: the taxes on them, who they are made out to, and that one issued
stays as it was."""
import io

import pypdf
import pytest

from app.config import config
from app.services import gst, invoices, status
from app.services.user_store import user_store
from test_billing import ADMIN, world  # noqa: F401  (a fixture)
from test_payment_recovery import pay, shop, stores, told  # noqa: F401  (fixtures)

SELLER = "27AAPFU0939F1ZV"           # Maharashtra
FIRM = {"name": "Example Retail", "address": "5, 2nd Cross\nBengaluru", "state": "",
        "gstin": "29aagcb 7383j1z4"}


@pytest.fixture
def registered(monkeypatch):
    for name, value in {"gstin": SELLER, "gst_rate": 18.0, "invoice_sac": "998314",
                        "business_name": "Shop Pvt. Ltd.", "business_address": "Pune 411001",
                        "support_email": "help@shop.example"}.items():
        monkeypatch.setattr(config, name, value)


def _text(pdf: bytes) -> str:
    return "\n".join(p.extract_text() for p in pypdf.PdfReader(io.BytesIO(pdf)).pages)


def _issue(amount=19900, currency="INR", buyer=None, ref="upi:1", **more):
    return invoices.invoice_book.issue(**{
        "user": "asha", "email": "asha@example.com", "description": "50 credits — Starter pack",
        "credits": 50, "amount": amount, "currency": currency, "provider": "upi", "ref": ref,
        "buyer": buyer, **more})[0]


# ── the taxes ─────────────────────────────────────────────

@pytest.mark.parametrize("seller,buyer,names", [
    ("27", "27", ["CGST", "SGST"]), ("04", "04", ["CGST", "UTGST"]), ("07", "07", ["CGST", "SGST"]),
    ("27", "29", ["IGST"]), ("04", "27", ["IGST"]), ("27", gst.ABROAD, ["IGST"])])
def test_which_taxes_depend_on_both_states(seller, buyer, names):
    assert [t["name"] for t in gst.taxes(19900, 18, seller, buyer)] == names


@pytest.mark.parametrize("rate", [0, 5, 12, 18, 28, 40, 0.25])
def test_the_taxes_are_the_part_of_the_price_they_should_be(rate):
    for amount in [*range(1, 3000), 19900, 49900, 149900, 99999999]:
        one, = gst.taxes(amount, rate, "27", "29")
        a, b = gst.taxes(amount, rate, "27", "27")
        exact = amount * rate / (100 + rate)
        assert a["amount"] == b["amount"] and a["rate"] + b["rate"] == one["rate"] == rate
        assert abs(one["amount"] - exact) <= 0.5 and abs(a["amount"] - exact / 2) <= 0.5


def test_every_state_is_named_once_and_found_from_a_gstin():
    assert len(gst.STATES) == len(set(gst.STATES.values())) == 37
    assert gst.state_of(SELLER) == "27" and gst.place_name("27") == "Maharashtra (27)"
    assert gst.state_of("") == gst.state_of("25AAPFU0939F1ZV") == gst.place_name("") == ""
    names = [p["name"] for p in gst.places()]
    assert names[:-2] == sorted(names[:-2]) and names[-1] == "Outside India"


# ── who it is made out to ─────────────────────────────────

def test_details_are_tidied_and_a_gstin_decides_the_state():
    assert gst.buyer(" Asha   Rao ", "12 MG Road \n\n  Pune", "27") == {
        "name": "Asha Rao", "address": "12 MG Road\nPune", "state": "27", "gstin": ""}
    assert gst.buyer(**{**FIRM, "state": "27"}) == {**FIRM, "state": "29", "gstin": "29AAGCB7383J1Z4"}
    assert gst.buyer() == {"name": "", "address": "", "state": "", "gstin": ""}


@pytest.mark.parametrize("wrong,said", [
    ({"state": "28"}, "State from the list"), ({"state": "x" * 20}, "State from the list"),
    ({**FIRM, "gstin": "29AAGCB7383J1Z5"}, "29AAGCB7383J1Z5 is not a valid GSTIN"),
    ({"gstin": "29AAGCB7383J1Z4", "address": "Pune"}, "name and address"),
    ({"gstin": "29AAGCB7383J1Z4", "name": "Example"}, "name and address"),
    ({"name": "x" * 121}, "under 120"), ({"address": "\n".join("1234567")}, "six lines")])
def test_wrong_details_are_refused_in_words(client, world, wrong, said):  # noqa: F811
    r = client.post("/api/billing/details", headers=world("careless"), json=wrong)
    assert r.status_code == 422 and said in r.json()["detail"], r.text
    assert user_store.get("careless").billing == {}


def test_a_rupee_purchase_waits_for_the_state_and_others_do_not(shop, client, registered,  # noqa: F811
                                                                monkeypatch):
    monkeypatch.setattr(config, "upi_id", "shop@bank")

    def start(provider):
        return client.post("/api/billing/checkout", headers=shop.h,
                           json={"provider": provider, "pack": "starter"})

    def transfer():
        return client.post("/api/billing/upi", headers=shop.h,
                           json={"pack": "starter", "utr": "412345678901"})
    page = shop.page()
    assert page["tax_invoices"] and page["details"] == {} and len(page["places"]) == 38
    for refused in (start("razorpay"), transfer()):
        assert refused.status_code == 422 and "choose your State" in refused.json()["detail"]
    assert start("paypal").status_code == start("stripe").status_code == 200, "in dollars"
    saved = client.post("/api/billing/details", headers=shop.h, json={"state": "29"})
    assert saved.status_code == 200 and shop.page()["details"]["state"] == "29"
    assert start("razorpay").status_code == transfer().status_code == 200
    monkeypatch.setattr(config, "gstin", "")
    assert not shop.another("unregistered").page()["tax_invoices"]


def test_the_invoice_of_a_purchase_names_the_buyer_and_the_place(shop, client, registered, pay):  # noqa: F811
    client.post("/api/billing/details", headers=shop.h, json=FIRM)
    key = shop.buy("razorpay", "business")
    pay.payments["pay_1"] = {"id": "pay_1", "order_id": key.split(":")[1], "status": "captured",
                             "amount": 149900, "currency": "INR"}
    assert shop.back(key).json()["credited"] == 600
    number, = [i["number"] for i in shop.page()["invoices"]]
    pdf = client.get(f"/api/billing/invoices/{number}", headers=shop.h)
    text = _text(pdf.content)
    for part in ("Tax invoice", "Shop Pvt. Ltd.", "GSTIN: " + SELLER, "State: Maharashtra (27)",
                 "Example Retail", "2nd Cross", "GSTIN: 29AAGCB7383J1Z4", "Account: buyer",
                 "Place of supply: Karnataka (29)", number, "SAC 998314", "₹1,270.34",
                 "IGST at 18%", "₹228.66", "₹1,499.00", "reverse charge: No"):
        assert part in text, part
    assert "CGST" not in text
    # The operator can open any of them; nobody else but the buyer can.
    assert client.get(f"/api/admin/invoices/{number}", headers=ADMIN).status_code == 200
    assert client.get("/api/admin/invoices/AQ-1", headers=ADMIN).status_code == 404
    stranger = shop.another("stranger")
    assert client.get(f"/api/billing/invoices/{number}", headers=stranger.h).status_code == 404


# ── once issued ───────────────────────────────────────────

def test_an_issued_invoice_stays_as_it_was(stores, registered, monkeypatch):  # noqa: F811
    """The seller's name and address were read from the settings each time: an
    old invoice changed when the business moved."""
    inv = _issue(buyer=gst.buyer("Asha Rao", "Pune", "27"))
    before = _text(invoices.render_pdf(inv))
    for name in ("business_name", "business_address", "support_email", "invoice_sac"):
        monkeypatch.setattr(config, name, "changed")
    monkeypatch.setattr(config, "gstin", FIRM["gstin"])
    monkeypatch.setattr(config, "gst_rate", 5.0)
    kept = invoices.invoice_book.get(inv["number"])
    assert kept == inv and _text(invoices.render_pdf(kept)) == before
    assert "CGST at 9%" in before and "SGST at 9%" in before and before.count("₹15.18") == 2
    assert _issue() == inv, "one payment, one invoice"


def test_a_buyer_without_a_state_is_supplied_where_the_seller_is(stores, registered):  # noqa: F811
    inv = _issue()
    assert inv["details"]["place"] == "27" and len(inv["details"]["taxes"]) == 2
    assert inv["taxable"] + inv["gst"] == inv["amount"]


def test_a_purchase_in_dollars_or_without_a_gstin_gets_a_receipt(stores, registered, monkeypatch):  # noqa: F811
    text = _text(invoices.render_pdf(_issue(500, "usd", gst.buyer("Jane Doe", "Boston"), "stripe:1")))
    assert "Receipt" in text and "$5.00" in text and "Jane Doe" in text
    assert not any(x in text for x in ("GST", "SAC", "Place of supply", "Tax invoice", "reverse"))
    monkeypatch.setattr(config, "gstin", "")
    inv = _issue(ref="upi:2")
    assert not inv["tax_invoice"] and inv["gst"] == 0 and inv["taxable"] == 19900


def test_an_invoice_from_before_the_details_were_kept_still_prints(stores, registered):  # noqa: F811
    old = {k: v for k, v in _issue().items() if k != "details"}
    text = _text(invoices.render_pdf(old))
    assert "Shop Pvt. Ltd." in text and "GST at 18%" in text and "₹30.36" in text


@pytest.mark.parametrize("name", ["श्री गणेश व्यापार मंडल", "<b>Bold & Co</b>", "X" * 120, "محمد التجارية"])
def test_any_name_can_be_printed(stores, registered, name):  # noqa: F811
    pdf = invoices.render_pdf(_issue(buyer=gst.buyer(name, "a\nb\nc\nd\ne\nf", gst.ABROAD)))
    text = _text(pdf)
    assert "Place of supply: Outside India" in text and "IGST" in text
    assert "<b>Bold & Co</b>" not in name or "<b>Bold & Co</b>" in text


@pytest.mark.parametrize("amount,currency,said", [
    (19900, "INR", "₹199.00"), (5, "INR", "₹0.05"), (9999999, "INR", "₹99,999.99"),
    (10000000, "INR", "₹1,00,000.00"), (1234567890, "INR", "₹1,23,45,678.90"),
    (123456789, "USD", "$1,234,567.89"), (500, "EUR", "EUR 5.00")])
def test_money_is_written_the_way_its_country_does(amount, currency, said):
    assert invoices._money(amount, currency) == said


def test_a_missing_sac_is_said_on_the_admin_screen(registered, monkeypatch):
    assert not any("INVOICE_SAC" in p for p in status.problems())
    monkeypatch.setattr(config, "invoice_sac", "")
    assert any("INVOICE_SAC" in p for p in status.problems())
