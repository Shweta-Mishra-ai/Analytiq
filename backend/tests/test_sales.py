"""What the operator sees of the money: sales and their totals, the payments
only they can settle, refunds, and the list for the accountant."""
import csv
import io
import time
from datetime import date, datetime

import pytest

from app.config import config
from app.services import billing, gst, invoices, sales
from app.services.credits import credit_store
from app.services.invoices import IST
from app.services.user_store import user_store
from test_billing import ADMIN, world  # noqa: F401  (a fixture)
from test_payment_recovery import (DAY, _authorised, _razorpay, _stripe, later, pay,  # noqa: F401
                                   shop, stores, told)

UTR = "412345678901"


@pytest.fixture
def desk(client, shop, monkeypatch):  # noqa: F811
    """The operator's side of the shop."""
    monkeypatch.setattr(config, "upi_id", "shop@bank")

    class Desk:
        def see(self, **params):
            r = client.get("/api/admin/sales", headers=ADMIN, params=params)
            assert r.status_code == 200, r.text
            return r.json()

        def settle(self, key):
            return client.post("/api/admin/sales/settle", headers=ADMIN, json={"id": key})

        def sheet(self, **params):
            r = client.get("/api/admin/invoices.csv", headers=ADMIN, params=params)
            assert r.status_code == 200 and r.content.startswith(b"\xef\xbb\xbf")
            return list(csv.DictReader(io.StringIO(r.content.decode("utf-8-sig"))))

        def by_upi(self, buyer=shop, utr=UTR, pack="starter"):
            r = client.post("/api/billing/upi", headers=buyer.h, json={"pack": pack, "utr": utr})
            assert r.status_code == 200, r.text
            r = client.post("/api/admin/upi-payments/" + r.json()["id"], headers=ADMIN,
                            json={"approve": True})
            assert r.status_code == 200, r.text
            return "upi:" + utr

        def by_card(self, buyer=shop, pack="starter", cents=500):
            key = buyer.buy("stripe", pack)
            assert _stripe("completed", key, "paid", cents)["credited"]
            return key
    return Desk()


# ── what was sold ─────────────────────────────────────────

def test_sales_are_listed_newest_first_with_totals_by_currency(desk, shop, pay, monkeypatch):  # noqa: F811
    monkeypatch.setattr(config, "gstin", "27AAPFU0939F1ZV")
    user_store.set_billing("buyer", gst.buyer(state="27"))
    upi, card = desk.by_upi(), desk.by_card()
    other = shop.another("other")
    big = desk.by_card(other, "pro", 1200)
    shop.buy("stripe")                                   # started, never paid
    seen = desk.see()
    assert [s["id"] for s in seen["sales"]] == [big, card, upi] and seen["total"] == 3
    assert seen["totals"] == [
        {"currency": "INR", "purchases": 1, "amount": 19900, "gst": 3036, "refunded": 0},
        {"currency": "USD", "purchases": 2, "amount": 1700, "gst": 0, "refunded": 0}]
    assert seen["waiting"] == []
    first = seen["sales"][0]
    assert (first["user"], first["pack"], first["credits"], first["status"]) \
        == ("other", "pro", 150, "paid")
    assert first["invoice"] == invoices.invoice_book.for_user("other")[0]["number"]
    page = desk.see(limit=1, offset=1)
    assert [s["id"] for s in page["sales"]] == [card] and page["total"] == 3
    assert page["totals"] == seen["totals"]


def test_a_sale_is_found_by_name_invoice_or_reference_whenever_it_was(desk, shop, later):  # noqa: F811
    key = desk.by_upi()
    number = invoices.invoice_book.all()[0]["number"]
    later(200)
    assert desk.see()["total"] == 0, "not this month"
    for find in ("BUY", number.lower(), UTR[3:9]):
        assert [s["id"] for s in desk.see(find=find)["sales"]] == [key], find
    assert desk.see(find="nobody")["total"] == 0


def test_a_sale_belongs_to_the_indian_day_of_its_invoice(desk, shop, pay, monkeypatch):  # noqa: F811
    """Ordered on 30 November, paid on 2 December at 1 in the morning (still
    1 December in London)."""
    user_store._users["buyer"].created_at = 0
    clock = {"now": datetime(2026, 11, 30, 20, tzinfo=IST).timestamp()}
    monkeypatch.setattr(time, "time", lambda: clock["now"])
    key = shop.buy("paypal")
    clock["now"] = datetime(2026, 12, 2, 1, tzinfo=IST).timestamp()
    pay.captures["PP1"] = {"status": "COMPLETED"}
    assert shop.back(key).json()["credited"] == 50
    for start, end, found in (("2026-11-01", "2026-11-30", 0), ("2026-12-01", "2026-12-01", 0),
                              ("2026-12-02", "2026-12-02", 1), ("2026-12-01", "2026-12-31", 1)):
        assert desk.see(start=start, end=end)["total"] == found, (start, end)
        assert len(desk.sheet(start=start, end=end)) == found, (start, end)


@pytest.mark.parametrize("params,code", [
    ({"start": "yesterday"}, 422), ({"limit": 0}, 422), ({"offset": -1}, 422),
    ({"start": "0001-01-01", "end": "9999-12-31"}, 200), ({"start": "2026-12-31", "end": "2026-01-01"}, 200)])
def test_odd_periods_are_answered(client, desk, params, code):
    assert client.get("/api/admin/sales", headers=ADMIN, params=params).status_code == code
    if "limit" not in params and "offset" not in params:
        assert client.get("/api/admin/invoices.csv", headers=ADMIN, params=params).status_code == code


def test_a_month_is_the_period_when_none_is_given():
    start, end = sales.period(None, date(2026, 12, 30))
    assert (end - start) == 30 * DAY
    assert datetime.fromtimestamp(start, IST) == datetime(2026, 12, 1, tzinfo=IST)


def test_only_the_operator_sees_any_of_it(client, shop):  # noqa: F811
    for path in ("sales", "invoices.csv", "invoices/AQ-2627-00001"):
        assert client.get("/api/admin/" + path, headers=shop.h).status_code == 401
    assert client.post("/api/admin/sales/settle", headers=shop.h, json={"id": "x"}).status_code == 401


# ── given back ────────────────────────────────────────────

@pytest.mark.parametrize("way", ["by_upi", "by_card"])
def test_a_refund_takes_back_what_is_left_of_the_pack_once(client, desk, shop, stores, way):  # noqa: F811
    key = getattr(desk, way)()
    stores.deduct("buyer", 13, "spent")
    r = desk.settle(key)
    assert r.json() == {"status": "refunded", "taken": 37, "credits": 50}
    assert shop.bought() == 0
    sold, = desk.see()["sales"]
    total, = desk.see()["totals"]
    assert sold["status"] == "refunded" and total["refunded"] == sold["amount"]
    assert (total["purchases"], total["amount"], total["gst"]) == (0, 0, 0)
    stores.grant("buyer", 100, "a gift")
    assert desk.settle(key).status_code == 409 and shop.bought() == 100
    assert "starter pack refunded" in [e["note"] for e in shop.page()["history"]]


def test_a_refund_takes_no_more_than_the_pack(desk, shop, stores):  # noqa: F811
    key = desk.by_card()
    desk.by_upi()
    assert desk.settle(key).json()["taken"] == 50 and shop.bought() == 50


def test_a_late_message_does_not_sell_a_refunded_pack_again(desk, shop, stores, told):  # noqa: F811
    key = desk.by_card()
    desk.settle(key)
    for _ in range(2):
        _stripe("completed", key, "paid")
    billing.catch_up()
    assert shop.bought() == 0 and desk.see()["sales"][0]["status"] == "refunded" and not told


def test_a_refund_cut_off_half_way_is_finished_by_the_next_press(desk, shop, stores, monkeypatch):  # noqa: F811
    key = desk.by_card()
    with monkeypatch.context() as m:
        m.setattr(billing.order_book, "mark", lambda *a, **k: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            sales.settle(key)
    assert shop.bought() == 0 and desk.see()["sales"][0]["status"] == "paid"
    stores.grant("buyer", 5, "a gift")
    assert desk.settle(key).json() == {"status": "refunded", "taken": 0, "credits": 50}
    assert shop.bought() == 5


def test_the_refund_of_a_deleted_client_takes_nothing_from_a_new_one(desk, shop, stores):  # noqa: F811
    key = desk.by_card()
    user_store.delete("buyer")
    credit_store.forget("buyer")
    stores.forget("buyer")
    user_store.create("buyer", "another-password-1")
    user_store._users["buyer"].created_at += DAY
    stores.grant("buyer", 70, "theirs")
    assert desk.settle(key).json()["taken"] == 0 and shop.bought() == 70


# ── what waits for the operator ───────────────────────────

def test_a_payment_that_does_not_fit_waits_until_it_is_settled(client, desk, shop, pay, told):  # noqa: F811
    key = shop.buy("razorpay")
    _razorpay(_authorised(key, 100, "captured"))
    waiting, = desk.see()["waiting"]
    assert (waiting["id"], waiting["status"], waiting["reference"], waiting["settle"]) \
        == (key, "mismatch", "pay_1", True)
    assert [p["status"] for p in shop.page()["payments"]] == ["mismatch"]
    assert desk.settle(key).json() == {"status": "settled", "taken": 0, "credits": 50}
    assert desk.see()["waiting"] == [] and shop.bought() == 0
    _razorpay(_authorised(key, 100, "captured"))         # Razorpay says it again
    assert desk.see()["waiting"] == [] and len(told) == 1
    assert desk.settle(key).status_code == 409


def test_a_payment_on_its_way_is_shown_and_can_be_closed_after_a_month(desk, shop, pay, later):  # noqa: F811
    key = shop.buy("stripe")
    _stripe("completed", key, "unpaid")
    waiting, = desk.see()["waiting"]
    assert waiting["status"] == "processing" and not waiting["settle"]
    later(31)
    waiting, = desk.see()["waiting"]
    assert waiting["settle"] and desk.settle(key).json()["status"] == "settled"
    # The money after all, a month and a half later: the buyer gets the credits.
    later(45)
    assert _stripe("async_payment_succeeded", key, "paid")["credited"] and shop.bought() == 50
    assert desk.see(find="buyer")["sales"][0]["status"] == "paid"


@pytest.mark.parametrize("key,code", [
    ("stripe:cs_404", 404), ("upi:000000000000", 404), ("nonsense", 404), ("", 404), ("x" * 201, 422)])
def test_an_unknown_payment_cannot_be_settled(desk, key, code):
    assert desk.settle(key).status_code == code


def test_a_purchase_nobody_paid_has_nothing_to_settle(desk, shop, pay):  # noqa: F811
    r = desk.settle(shop.buy("stripe"))
    assert r.status_code == 409 and "pending" in r.json()["detail"]


# ── credits by hand ───────────────────────────────────────

def test_credits_given_by_mistake_can_be_taken_back(client, desk, shop, stores):  # noqa: F811
    def change(amount, note=""):
        return client.post("/api/admin/users/buyer/credits", headers=ADMIN,
                           json={"amount": amount, "note": note})
    assert change(500, "typed one nought too many").json()["changed"] == 500
    assert change(-450).json()["paid"] == 50
    assert change(-80, "the rest").json() == {**stores.balance("buyer"), "changed": -50}
    assert shop.bought() == 0
    assert [(e["change"], e["note"]) for e in stores.history("buyer", 5)] == [
        (-50, "the rest"), (-450, "taken back by the administrator"),
        (500, "typed one nought too many")]
    for wrong in (0, 1_000_001, -1_000_001):
        assert change(wrong).status_code == 422


# ── for the accountant ────────────────────────────────────

def test_the_accountants_list_has_every_invoice_with_its_taxes(desk, shop, monkeypatch):  # noqa: F811
    monkeypatch.setattr(config, "gstin", "04AAPFU0939F1ZN")
    monkeypatch.setattr(config, "invoice_sac", "998314")
    user_store.set_billing("buyer", gst.buyer("श्री गणेश", "Sector 17", "04"))
    first = desk.by_upi()
    user_store.set_billing("buyer", gst.buyer("Example", "Bengaluru", gstin="29AAGCB7383J1Z4"))
    desk.by_upi(utr="412345678902", pack="business")
    desk.by_card()
    desk.settle(first)
    a, b, c = desk.sheet()
    assert (a["Customer"], a["Type"], a["Place of supply"], a["SAC"]) \
        == ("श्री गणेश", "Tax invoice", "Chandigarh (04)", "998314")
    assert [a[k] for k in ("Taxable value", "CGST", "SGST or UTGST", "IGST", "Total", "Refunded")] \
        == ["168.64", "15.18", "15.18", "0.00", "199.00", "yes"]
    assert (b["Customer GSTIN"], b["IGST"], b["CGST"], b["Total"], b["Refunded"]) \
        == ("29AAGCB7383J1Z4", "228.66", "0.00", "1499.00", "")
    assert (c["Type"], c["Currency"], c["Taxable value"], c["Total"], c["Customer"]) \
        == ("Receipt", "USD", "5.00", "5.00", "Example")
    assert [r["Number"][-5:] for r in (a, b, c)] == ["00001", "00002", "00003"]
    assert a["Payment reference"] == UTR and a["Date"] == datetime.now(IST).strftime("%Y-%m-%d")


def test_a_name_cannot_run_as_a_formula_in_the_accountants_spreadsheet(desk, shop):  # noqa: F811
    user_store.set_billing("buyer", gst.buyer('=HYPERLINK("http://evil.example")'))
    desk.by_card()
    assert desk.sheet()[0]["Customer"] == '\'=HYPERLINK("http://evil.example")'
