"""
services/sales.py — what was sold, for whoever runs the business: every
purchase with its invoice, the payments only they can settle, and the list of
invoices an accountant asks for.

Days are Indian days, and a sale belongs to the day of its invoice: a payment
ordered on 30 November that arrives on 2 December is December's.
"""
from __future__ import annotations

import csv
import io
import logging
import time
from datetime import date, datetime
from typing import Optional

from fastapi import HTTPException

from app.services import billing, gst
from app.services.invoices import IST, _local
from app.services.serialize import spreadsheet_text

logger = logging.getLogger(__name__)

_DAY = 86400
# Paid for, whatever became of it; and those that wait for the operator.
SOLD = ("paid", "refunded")
OPEN = ("mismatch", "refund", "processing")


def _start_of(day: date) -> float:
    return datetime(day.year, day.month, day.day, tzinfo=IST).timestamp()


def period(start: Optional[date], end: Optional[date]) -> tuple[float, float]:
    """From the first moment of `start` to the last of `end`: this month so
    far when not given."""
    end = end or _local(time.time()).date()
    return _start_of(start or end.replace(day=1)), _start_of(end) + _DAY


def _order(key: str, o: dict, invoice: Optional[dict] = None) -> dict:
    return {"id": key, "at": o["created"], "user": o["user"], "provider": o["provider"],
            "pack": o["pack"], "credits": o["credits"], "amount": o["amount"],
            "currency": o["currency"], "status": o["status"],
            "reference": str(o.get("provider_ref") or key.split(":", 1)[1]),
            **_of_invoice(invoice)}


def _transfer(item: dict, invoice: Optional[dict] = None) -> dict:
    """A UPI transfer, which an administrator checked, as a sale."""
    status = {"approved": "paid"}.get(item["status"], item["status"])
    return {"id": "upi:" + item["utr"], "at": item["created"], "user": item["user"],
            "provider": "upi", "pack": item["pack"], "credits": item["credits"],
            "amount": item["amount"], "currency": "INR", "status": status,
            "reference": item["utr"], **_of_invoice(invoice)}


def _of_invoice(invoice: Optional[dict]) -> dict:
    if invoice is None:
        return {"invoice": None, "gst": 0}
    return {"invoice": invoice["number"], "gst": invoice["gst"], "at": invoice["issued_at"]}


def _sold(since: float, until: float) -> list[dict]:
    """The purchases of a period, newest first."""
    from app.services.invoices import invoice_book
    issued = {i["ref"]: i for i in invoice_book.all(since)}
    ordered = since - billing.PROCESSING_SEC         # ordered before, paid since
    rows = [_order(k, o, issued.get(k)) for k, o in billing.order_book.all(ordered)]
    rows += [_transfer(i, issued.get("upi:" + i["utr"])) for i in billing.upi_queue.all(ordered)]
    rows = [r for r in rows if r["status"] in SOLD and since <= r["at"] < until]
    return sorted(rows, key=lambda r: -r["at"])


def overview(start: Optional[date] = None, end: Optional[date] = None, find: str = "",
             limit: int = 50, offset: int = 0) -> dict:
    """The sales of a period with their totals by currency, and every payment
    that waits for the operator. `find` looks for a name, an invoice or a
    payment reference, whenever it was."""
    find = find.strip().lower()
    since, until = (0.0, time.time() + _DAY) if find else period(start, end)
    rows = [r for r in _sold(since, until)
            if any(find in str(r[k] or "").lower() for k in ("user", "invoice", "reference"))]
    totals: dict[str, dict] = {}
    for r in rows:
        t = totals.setdefault(r["currency"], {"currency": r["currency"], "purchases": 0,
                                              "amount": 0, "gst": 0, "refunded": 0})
        if r["status"] == "refunded":
            t["refunded"] += r["amount"]
        else:
            t["purchases"] += 1
            t["amount"] += r["amount"]
            t["gst"] += r["gst"]
    now = time.time()
    waiting = [{**_order(k, o), "reason": str(o.get("reason") or ""),
                "settle": o["status"] != "processing"
                or now - o["created"] > billing.PROCESSING_SEC}
               for k, o in billing.order_book.having(OPEN)]
    return {"totals": sorted(totals.values(), key=lambda t: -t["amount"]), "waiting": waiting,
            "total": len(rows), "sales": rows[offset:offset + limit]}


_COLUMNS = ("Number", "Date", "Type", "Customer", "Customer GSTIN", "Place of supply", "Account",
            "Email", "Description", "SAC", "Currency", "Taxable value", "GST rate %", "CGST",
            "SGST or UTGST", "IGST", "Total", "Paid by", "Payment reference", "Refunded")


def invoices_csv(start: Optional[date] = None, end: Optional[date] = None) -> bytes:
    """Every invoice of a period in the order of its number, for the
    accountant: one row each, amounts in rupees (or dollars), not paise."""
    from app.services.invoices import invoice_book
    since, until = period(start, end)
    # Refunded today, sold whenever: no period of orders would hold them all.
    back = {k for k, _o in billing.order_book.having(("refunded",))}
    back |= {"upi:" + i["utr"] for i in billing.upi_queue.all() if i["status"] == "refunded"}
    out = io.StringIO()
    write = csv.writer(out).writerow
    write(_COLUMNS)
    for inv in reversed(invoice_book.all(since)):
        if inv["issued_at"] >= until:
            continue
        details = inv.get("details") or {}
        buyer = details.get("buyer") or {}
        taxes = {t["name"].replace("UTGST", "SGST"): t["amount"] for t in details.get("taxes", [])}
        money = [f"{amount / 100:.2f}" for amount in (
            taxes.get("CGST", 0), taxes.get("SGST", 0), taxes.get("IGST", 0), inv["amount"])]
        write([spreadsheet_text(cell) for cell in (
            inv["number"], _local(inv["issued_at"]).strftime("%Y-%m-%d"),
            "Tax invoice" if inv["tax_invoice"] else "Receipt", buyer.get("name") or inv["user"],
            buyer.get("gstin", ""), gst.place_name(details.get("place", "")), inv["user"],
            inv["email"], inv["description"], details.get("sac", ""), inv["currency"],
            f"{inv['taxable'] / 100:.2f}", "{:g}".format(inv["gst_rate"]), *money,
            inv["provider"], inv["ref"].split(":", 1)[-1],
            "yes" if inv["ref"] in back else "")])
    return out.getvalue().encode("utf-8-sig")


def settle(key: str) -> dict:
    """The operator has dealt with a payment by hand. A purchase they refunded
    loses what is left of its credits; a payment that could not be credited is
    off the list. Once each: a second press changes nothing."""
    provider, _, ref = key.partition(":")
    upi = provider == "upi"
    sale = billing.upi_queue.sold(ref) if upi else billing.order_book.get(key)
    if sale is None:
        raise HTTPException(404, "No such payment.")
    status = "paid" if sale["status"] == "approved" else sale["status"]
    if status not in SOLD + OPEN:
        raise HTTPException(409, f"There is nothing to settle: this payment is {status}.")
    taken = 0
    if status in SOLD and billing._buyer_is_here(sale["user"], sale["created"]):
        # Before the status, and once by its reference: a server that stops
        # in between is finished by pressing again.
        taken = billing.credit_store.deduct(
            sale["user"], sale["credits"], "{} pack refunded".format(sale["pack"]),
            ref="refund:" + key)
    if status in SOLD:
        changed = (billing.upi_queue.give_back(ref) if upi
                   else billing.order_book.mark(key, "refunded", settled_at=time.time()))
    else:
        changed = billing.order_book.mark(key, "settled", settled_at=time.time())
    if not changed and not taken:
        raise HTTPException(409, "This payment has already been settled.")
    logger.info("payment %s settled by the administrator; %d credits taken back", key, taken)
    return {"status": "refunded" if status in SOLD else "settled", "taken": taken,
            "credits": sale["credits"]}
