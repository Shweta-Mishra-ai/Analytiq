"""
services/invoices.py — a numbered invoice (or receipt) for every purchase.

Numbers run without gaps within each Indian financial year (April-March):
AQ-2627-00001, AQ-2627-00002, ... (prefix INVOICE_PREFIX). An invoice is
issued once per payment, whatever number of times the payment is confirmed,
and is kept even if the account is later deleted, as tax records must be.

With GSTIN set, a rupee purchase gets a tax invoice: the GST included in the
price at GST_RATE, as CGST and SGST or as IGST by the buyer's State
(services/gst.py). Purchases in other currencies, and any without a GSTIN, get
a receipt: how an export is treated depends on facts this app does not know,
so confirm the setup with your CA.

An invoice keeps the seller's and the buyer's details as they were when it was
issued. Drawn from the settings, an old one changed when the business moved.
"""
from __future__ import annotations

import io
import json
import logging
import os
import re
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Optional

from app.config import config
from app.services import files, gst

logger = logging.getLogger(__name__)

# Indian Standard Time (no daylight saving). The financial year and the date
# printed on an invoice are Indian dates whatever clock zone the server runs
# in: a server on UTC would otherwise date a payment made at 2 a.m. IST the
# day before, and on 1 April number it in the year that has ended.
IST = timezone(timedelta(hours=5, minutes=30))


def _local(ts: float) -> datetime:
    return datetime.fromtimestamp(ts, IST)


def _fy(ts: float) -> str:
    d = _local(ts)
    start = d.year if d.month >= 4 else d.year - 1
    return f"{start % 100:02d}{(start + 1) % 100:02d}"


def taxed(currency: str) -> bool:
    """Whether a purchase in this currency gets a tax invoice."""
    return bool(config.gstin) and currency.upper() == "INR"


def _seller() -> dict:
    return {"name": config.business_name or config.app_name, "address": config.business_address,
            "email": config.support_email}


def _new_invoice(*, number_fy: str, seq: int, now: float, user: str, email: str,
                 description: str, credits: int, amount: int, currency: str,
                 provider: str, ref: str, buyer: Optional[dict]) -> dict:
    details = {"seller": _seller(), "buyer": buyer or {}}
    rate, taxes = 0.0, []
    if taxed(currency):
        rate = float(config.gst_rate)
        home = gst.state_of(config.gstin)
        # A buyer whose State nobody asked for is supplied where the seller is.
        place = details["buyer"].get("state") or home
        taxes = gst.taxes(amount, rate, home, place)
        details["seller"]["state"] = home
        details.update(place=place, taxes=taxes, sac=config.invoice_sac)
    tax = sum(t["amount"] for t in taxes)
    return {"number": f"{config.invoice_prefix}-{number_fy}-{seq:05d}", "issued_at": now,
            "user": user, "email": email, "description": description,
            "credits": credits, "amount": amount, "currency": currency.upper(),
            "provider": provider, "ref": ref, "tax_invoice": taxed(currency),
            "gst_rate": rate, "taxable": amount - tax, "gst": tax,
            "gstin": config.gstin if taxed(currency) else "", "details": details}


class InvoiceBook:
    def __init__(self, root: Optional[str] = None):
        self._lock = threading.RLock()
        self.open(root)

    def open(self, root: Optional[str] = None) -> None:
        self.path = os.path.join(root or os.path.join(config.data_dir, "billing"),
                                 "invoices.json")
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with self._lock:
            self._data = self._load()

    def _load(self) -> dict:
        return files.load_json(self.path, {"invoices": [], "counters": {}})

    def _save(self):
        try:
            files.save_json(self.path, self._data)
        except BaseException:
            # An invoice that is not on disk was not issued: its number goes
            # to the next one, so nobody may be shown it meanwhile.
            self._data = self._load()
            raise

    def issue(self, *, user: str, email: str, description: str, credits: int,
              amount: int, currency: str, provider: str, ref: str,
              buyer: Optional[dict] = None) -> tuple[dict, bool]:
        """The invoice for payment `ref`, issued now if it has none yet;
        and whether it was issued now."""
        with self._lock:
            for inv in self._data["invoices"]:
                if inv["ref"] == ref:
                    return dict(inv), False
            now = time.time()
            fy = _fy(now)
            seq = self._data["counters"].get(fy, 0) + 1
            self._data["counters"][fy] = seq
            inv = _new_invoice(number_fy=fy, seq=seq, now=now, user=user, email=email,
                               description=description, credits=credits, amount=amount,
                               currency=currency, provider=provider, ref=ref, buyer=buyer)
            self._data["invoices"].append(inv)
            self._save()
            return dict(inv), True

    def for_user(self, user: str, since: float = 0.0) -> list[dict]:
        """The account's invoices from `since` on, newest first."""
        with self._lock:
            return [dict(i) for i in self._data["invoices"]
                    if i["user"] == user and i["issued_at"] >= since][::-1]

    def get(self, number: str) -> Optional[dict]:
        with self._lock:
            for i in self._data["invoices"]:
                if i["number"] == number:
                    return dict(i)
        return None

    def all(self, since: float = 0.0) -> list[dict]:
        """Every invoice issued after `since`, newest first."""
        with self._lock:
            return [dict(i) for i in self._data["invoices"] if i["issued_at"] > since][::-1]


class SqlInvoiceBook(InvoiceBook):
    """The same book in the database every server shares. The year's
    counter row is locked while a number is taken, so two servers issuing
    at the same moment get consecutive numbers, never the same one and never
    a gap; a payment's invoice is unique by its reference."""

    def __init__(self, engine=None):
        from app.services import db
        self._db = db
        self._engine = engine
        self._lock = threading.RLock()

    def open(self, root: Optional[str] = None) -> None:
        """Nothing to reopen: the invoices are in the database."""

    def _eng(self):
        return self._engine or self._db.engine()

    @staticmethod
    def _inv(row) -> dict:
        return {"number": row.number, "issued_at": row.issued_at, "user": row.username,
                "email": row.email, "description": row.description, "credits": row.credits,
                "amount": row.amount, "currency": row.currency, "provider": row.provider,
                "ref": row.ref, "tax_invoice": bool(row.tax_invoice), "gst_rate": row.gst_rate,
                "taxable": row.taxable, "gst": row.gst, "gstin": row.gstin,
                "details": json.loads(row.details or "{}")}

    @staticmethod
    def row_of(inv: dict) -> dict:
        return {"number": inv["number"], "ref": inv["ref"], "username": inv["user"],
                "email": inv["email"], "issued_at": inv["issued_at"],
                "description": inv["description"][:500], "credits": int(inv["credits"]),
                "amount": int(inv["amount"]), "currency": inv["currency"],
                "provider": inv["provider"], "tax_invoice": bool(inv["tax_invoice"]),
                "gst_rate": float(inv["gst_rate"]), "taxable": int(inv["taxable"]),
                "gst": int(inv["gst"]), "gstin": inv["gstin"],
                "details": json.dumps(inv.get("details") or {}, ensure_ascii=False)}

    def _by(self, column: str, value: str) -> Optional[dict]:
        from sqlalchemy import select
        t = self._db.invoices
        with self._db.transaction(self._eng()) as c:
            row = c.execute(select(t).where(t.c[column] == value)).first()
        return self._inv(row) if row is not None else None

    def issue(self, *, user: str, email: str, description: str, credits: int,
              amount: int, currency: str, provider: str, ref: str,
              buyer: Optional[dict] = None) -> tuple[dict, bool]:
        from sqlalchemy import insert, select, update
        from sqlalchemy.exc import IntegrityError
        t, ctr = self._db.invoices, self._db.invoice_counters

        def existing(c):
            row = c.execute(select(t).where(t.c.ref == ref)).first()
            return self._inv(row) if row is not None else None

        def run(c):
            found = existing(c)
            if found:
                return found, False
            now = time.time()
            fy = _fy(now)
            self._db.insert_ignore(c, ctr, {"fy": fy, "seq": 0}, ["fy"])
            seq = c.execute(select(ctr.c.seq).where(ctr.c.fy == fy)
                            .with_for_update()).scalar_one() + 1
            # Another server may have issued this payment's invoice while we
            # waited for the counter.
            found = existing(c)
            if found:
                return found, False
            c.execute(update(ctr).where(ctr.c.fy == fy).values(seq=seq))
            inv = _new_invoice(number_fy=fy, seq=seq, now=now, user=user, email=email,
                               description=description, credits=credits, amount=amount,
                               currency=currency, provider=provider, ref=ref, buyer=buyer)
            c.execute(insert(t).values(**self.row_of(inv)))
            return inv, True
        try:
            return self._db.atomic(run, self._eng())
        except IntegrityError:
            # The same payment's invoice was issued elsewhere at the same
            # moment (its transaction, counter included, is rolled back).
            found = self._by("ref", ref)
            if found:
                return found, False
            raise

    def for_user(self, user: str, since: float = 0.0) -> list[dict]:
        from sqlalchemy import select
        t = self._db.invoices
        with self._db.transaction(self._eng()) as c:
            rows = c.execute(select(t).where(t.c.username == user)
                             .where(t.c.issued_at >= since)
                             .order_by(t.c.issued_at.desc())).all()
        return [self._inv(r) for r in rows]

    def get(self, number: str) -> Optional[dict]:
        return self._by("number", number)

    def all(self, since: float = 0.0) -> list[dict]:
        from sqlalchemy import select
        t = self._db.invoices
        with self._db.transaction(self._eng()) as c:
            rows = c.execute(select(t).where(t.c.issued_at > since)
                             .order_by(t.c.issued_at.desc())).all()
        return [self._inv(r) for r in rows]


def _make_invoice_book() -> InvoiceBook:
    from app.services import db
    return SqlInvoiceBook() if db.enabled() else InvoiceBook()


invoice_book = _make_invoice_book()


def _money(amount: int, currency: str) -> str:
    whole, rest = divmod(int(amount), 100)
    digits = f"{whole:,}"
    if currency == "INR" and whole >= 100_000:          # 12,34,567
        digits = re.sub(r"(?<=\d)(?=(\d\d)+$)", ",", str(whole)[:-3]) + "," + digits[-3:]
    return "{}{}.{:02d}".format({"INR": "\u20b9", "USD": "$"}.get(currency, currency + " "),
                                digits, rest)


_PROVIDERS = {"upi": "UPI", "paypal": "PayPal"}


def render_pdf(inv: dict) -> bytes:
    """The invoice as it was issued: the seller and the buyer are printed as
    they were then, whatever the settings or the account say now."""
    from reportlab.lib.colors import HexColor
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    from xml.sax.saxutils import escape

    from app.engines.pdf_fonts import FONT_BOLD, FONT_REG
    from app.engines.report_theme import THEMES
    from app.services import gst

    theme = THEMES["Corporate"]
    money = lambda amount: _money(amount, inv["currency"])          # noqa: E731
    details = inv.get("details") or {}
    seller, buyer = details.get("seller") or _seller(), details.get("buyer") or {}
    taxed = bool(inv["tax_invoice"])
    levied = details.get("taxes") or ([{"name": "GST", "rate": inv["gst_rate"],
                                        "amount": inv["gst"]}] if taxed else [])

    text = ParagraphStyle("text", fontName=FONT_REG, fontSize=9.5, leading=13.5,
                          textColor=HexColor(theme["text"]))
    small = ParagraphStyle("small", parent=text, fontSize=8.5, leading=12, leftIndent=-6,
                           textColor=HexColor(theme["text_muted"]))
    name = ParagraphStyle("name", parent=text, fontName=FONT_BOLD, fontSize=13, leading=18)
    right = ParagraphStyle("right", parent=text, alignment=2)
    strong = ParagraphStyle("strong", parent=right, fontName=FONT_BOLD, fontSize=11, leading=15)
    title = ParagraphStyle("title", parent=right, fontName=FONT_BOLD, fontSize=17, leading=21,
                           textColor=HexColor(theme["primary"]))
    head = ParagraphStyle("head", parent=text, fontName=FONT_BOLD, textColor=HexColor("#ffffff"))
    head_right = ParagraphStyle("head-right", parent=head, alignment=2)

    def lines(*parts) -> str:
        """Markup of the parts that are there, one to a line."""
        return "<br/>".join(escape(x) for part in parts if part for x in str(part).splitlines())

    def pairs(*rows) -> str:
        return "<br/>".join(f"{label}: <b>{escape(str(value))}</b>" for label, value in rows
                            if value)

    who = seller["name"]
    width = A4[0] - 36 * mm
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=18 * mm, bottomMargin=18 * mm,
                            title=f"{inv['number']} {who}", author=who)
    flat = TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (0, -1), 0),
                       ("RIGHTPADDING", (-1, 0), (-1, -1), 0)])
    header = Table([[
        [Paragraph(escape(who), name),
         Paragraph(lines(seller.get("address"), seller.get("email"),
                         inv["gstin"] and "GSTIN: " + inv["gstin"],
                         seller.get("state") and "State: " + gst.place_name(seller["state"])),
                   text)],
        Paragraph("Tax invoice" if taxed else "Receipt", title)]],
        colWidths=[width * 0.6, width * 0.4])
    header.setStyle(flat)
    parties = Table([[
        Paragraph("<b>Billed to</b><br/>" + lines(
            buyer.get("name"), buyer.get("address"),
            buyer.get("gstin") and "GSTIN: " + buyer["gstin"],
            buyer.get("state") and "State: " + gst.place_name(buyer["state"]),
            "Account: " + inv["user"], inv["email"]), text),
        Paragraph(pairs(("Number", inv["number"]),
                        ("Date", _local(inv["issued_at"]).strftime("%d %b %Y")),
                        ("Place of supply", taxed and gst.place_name(details.get("place", ""))),
                        ("Paid by", _PROVIDERS.get(inv["provider"], inv["provider"].title())),
                        ("Payment reference", inv["ref"].split(":", 1)[-1])), text)]],
        colWidths=[width * 0.55, width * 0.45])
    parties.setStyle(flat)

    item = escape(inv["description"])
    sac = details.get("sac", "" if details else config.invoice_sac)
    if taxed and sac:
        item += "<br/>SAC " + escape(sac)
    rows = [[Paragraph("Description", head), Paragraph("Quantity", head_right),
             Paragraph("Taxable value" if taxed else "Amount", head_right)],
            [Paragraph(item, text), Paragraph("1", right),
             Paragraph(money(inv["taxable"]), right)]]
    rows += [[Paragraph("{} at {:g}%".format(tax["name"], tax["rate"]), text), "",
              Paragraph(money(tax["amount"]), right)] for tax in levied]
    rows.append([Paragraph("Total paid", ParagraphStyle("total", parent=strong, alignment=0)),
                 "", Paragraph(money(inv["amount"]), strong)])
    table = Table(rows, colWidths=[width * 0.62, width * 0.14, width * 0.24])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), HexColor(theme["primary"])),
        ("LINEBELOW", (0, 1), (-1, -2), 0.4, HexColor(theme["border"])),
        ("LINEABOVE", (0, -1), (-1, -1), 1, HexColor(theme["primary"])),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))
    notes = (["Tax payable on reverse charge: No."] if taxed else
             ["This receipt confirms that the payment was received."])
    notes.append("The credits are in the account named above and do not expire.")
    doc.build([header, Spacer(1, 10 * mm), parties, Spacer(1, 9 * mm), table, Spacer(1, 7 * mm),
               Paragraph("<br/>".join(notes), small)])
    return buf.getvalue()


def issue_and_send(*, user: str, description: str, credits: int, amount: int,
                   currency: str, provider: str, ref: str) -> dict:
    """Issue the invoice for a completed payment, unless it has one, and
    email a new one, if mail is set up and the account has an address. Mail
    trouble never undoes the payment: the invoice stays downloadable on the
    Billing page."""
    from app.services.user_store import user_store
    account = user_store.get(user)
    email = account.email if account else ""
    inv, new = invoice_book.issue(user=user, email=email, description=description,
                                  credits=credits, amount=amount, currency=currency,
                                  provider=provider, ref=ref,
                                  buyer=account.billing if account else None)
    from app.services import emails
    if new and email and emails.enabled():
        text = (f"Hello {user},\n\nThank you for your payment of {_money(amount, currency)}. "
                f"{credits} credits have been added to your account.\n\n"
                f"Your {'tax invoice' if inv['tax_invoice'] else 'receipt'} {inv['number']} is "
                "attached, and on the Billing page.\n")
        emails.send_later(f"receipt {inv['number']}", lambda: emails.send(
            email, f"Your {config.app_name} receipt {inv['number']}", text,
            attachment=(inv["number"] + ".pdf", render_pdf(inv), "application/pdf")))
    return inv
