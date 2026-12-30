"""
api/billing.py — credits balance, buying credits, and the providers'
webhooks. The money logic is in services/billing.py and credits.py.
"""
from __future__ import annotations

import logging
import time

from fastapi import APIRouter, Depends, File, Request, UploadFile
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from app.config import config
from app.services import billing, links
from app.services.auth import current_owner, require_admin
from app.services.auth import is_admin as _admin
from app.services.credits import ACTIONS, costs, credit_store

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/billing", tags=["billing"])


def _public_plans() -> dict:
    return {
        "packs": [{"id": p["id"], "name": p["name"], "credits": p["credits"],
                   "inr": p["inr"], "usd": p["usd"]} for p in billing.packs()],
        "costs": [{"action": k, "label": ACTIONS[k], "credits": v} for k, v in costs().items()],
        "free_daily": config.free_daily_credits,
        "providers": billing.providers(),
        "stripe_currency": config.stripe_currency.upper(),
        "signup_enabled": config.signup_enabled,
        "upi": ({"id": config.upi_id,
                 "payee": config.upi_payee_name or config.business_name or config.app_name,
                 "links": {p["id"]: billing.upi_link(p) for p in billing.packs()}}
                if config.upi_id else None),
    }


@router.get("/plans")
def plans():
    """Prices and what things cost. Public: the pricing page shows it."""
    return _public_plans()


def _opened(owner: str) -> float:
    """When this account was opened. Invoices and the credit history are kept
    when an account is deleted; older ones under this name are that client's,
    not this one's, and carry their email address."""
    from app.services.user_store import user_store
    account = user_store.get(owner)
    return account.created_at if account is not None else 0.0


@router.get("")
def overview(request: Request, owner: str = Depends(current_owner)):
    """Balance and recent activity. Also credits any payment of this
    account's that was completed but never confirmed."""
    caught_up = billing.reconcile(owner)
    from app.services.invoices import invoice_book
    opened = _opened(owner)
    return {"balance": credit_store.balance(owner, _admin(request)),
            "history": credit_store.history(owner, 30, since=opened),
            "invoices": [{"number": i["number"], "issued_at": i["issued_at"],
                          "amount": i["amount"], "currency": i["currency"],
                          "credits": i["credits"], "tax_invoice": i["tax_invoice"]}
                         for i in invoice_book.for_user(owner, since=opened)],
            "upi_requests": billing.upi_queue.for_user(owner, since=opened),
            # Paid, and the money not here yet; or refused after all.
            "payments": [{"provider": o["provider"], "credits": o["credits"],
                          "amount": o["amount"], "currency": o["currency"],
                          "created": o["created"], "status": o["status"]}
                         for _k, o in billing.order_book.for_user(
                             owner, since=max(opened, time.time() - billing.PROCESSING_SEC))
                         if o["status"] in ("processing", "failed")][:10],
            "recovered": caught_up, **_public_plans()}


@router.get("/invoices/{number}")
def invoice_pdf(number: str, request: Request, owner: str = Depends(current_owner)):
    from fastapi import HTTPException
    from fastapi.responses import Response
    from app.services.invoices import invoice_book, render_pdf
    inv = invoice_book.get(number)
    mine = inv is not None and inv["user"] == owner and inv["issued_at"] >= _opened(owner)
    if inv is None or not (mine or _admin(request)):
        raise HTTPException(404, "No such invoice.")
    return Response(render_pdf(inv), media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="{number}.pdf"'})


class UpiReport(BaseModel):
    pack: str
    utr: str


@router.post("/upi")
def report_upi_payment(req: UpiReport, owner: str = Depends(current_owner)):
    """The buyer has paid the UPI ID directly; an admin will check it."""
    from fastapi import HTTPException
    from app.services.user_store import user_store
    if user_store.get(owner) is None:
        raise HTTPException(400, "Buying credits needs a signed-in account.")
    return billing.upi_queue.submit(owner, req.pack, req.utr)


class CheckoutRequest(BaseModel):
    provider: str
    pack: str


@router.post("/checkout")
def checkout(req: CheckoutRequest, request: Request, owner: str = Depends(current_owner)):
    from fastapi import HTTPException
    from app.services.user_store import user_store
    account = user_store.get(owner)
    if account is None:
        raise HTTPException(400, "Buying credits needs a signed-in account.")
    return billing.start_checkout(req.provider, req.pack, owner, account.email,
                                  links.base_url(request.headers, request.url.scheme))


class RazorpayResult(BaseModel):
    order_id: str
    payment_id: str
    signature: str


@router.post("/razorpay/verify")
def razorpay_verify(req: RazorpayResult, owner: str = Depends(current_owner)):
    return billing.razorpay_verify(owner, req.order_id, req.payment_id, req.signature)


class StripeResult(BaseModel):
    session_id: str


@router.post("/stripe/confirm")
def stripe_confirm(req: StripeResult, owner: str = Depends(current_owner)):
    return billing.stripe_confirm(owner, req.session_id)


class PaypalResult(BaseModel):
    order_id: str


@router.post("/paypal/confirm")
def paypal_confirm(req: PaypalResult, owner: str = Depends(current_owner)):
    return billing.paypal_confirm(owner, req.order_id)


@router.post("/webhook/razorpay")
async def razorpay_webhook(request: Request):
    body = await request.body()
    return await run_in_threadpool(billing.razorpay_webhook, body,
                                   request.headers.get("x-razorpay-signature", ""))


@router.post("/webhook/stripe")
async def stripe_webhook(request: Request):
    body = await request.body()
    return await run_in_threadpool(billing.stripe_webhook, body,
                                   request.headers.get("stripe-signature", ""))


# ── admin ────────────────────────────────────────────────────

admin_router = APIRouter(prefix="/api/admin", tags=["admin"],
                         dependencies=[Depends(require_admin)])


class GrantRequest(BaseModel):
    amount: int
    note: str = Field(default="", max_length=200)


@admin_router.post("/users/{username}/credits")
def grant_credits(username: str, req: GrantRequest):
    """Give credits by hand: a payment taken outside the app (bank
    transfer, a UPI transfer you checked yourself), a refund, a goodwill
    gesture."""
    from fastapi import HTTPException
    from app.services.user_store import user_store
    username = username.strip().lower()
    if not user_store.exists(username):
        raise HTTPException(404, "No such user")
    if not 0 < req.amount <= 1_000_000:
        raise HTTPException(422, "Amount must be between 1 and 1,000,000 credits.")
    credit_store.grant(username, req.amount, req.note or "given by the administrator")
    logger.info("admin gave %s credits to %s", req.amount, username)
    return credit_store.balance(username)


@admin_router.get("/upi-payments")
def upi_payments():
    """UPI transfers waiting for you to find them in the bank account."""
    return {"pending": billing.upi_queue.pending()}


class UpiDecision(BaseModel):
    approve: bool
    note: str = Field(default="", max_length=200)


# Before "/upi-payments/{item_id}", which would take "statement" as an id.
@admin_router.post("/upi-payments/statement")
def match_upi_statement(file: UploadFile = File(...)):
    """Approve the UPI payments found in a bank or UPI-app statement
    (CSV or Excel): same UTR and same amount."""
    from fastapi import HTTPException
    from app.engines.data_loader import load_file
    from app.services.incoming import MAX_STATEMENT_MB
    from app.services.uploads import FileShim, guard_upload, received
    incoming = received(file, "statement.csv", MAX_STATEMENT_MB)
    data = incoming.read()
    guard_upload(incoming.name, data)
    res = load_file(FileShim(incoming.name, data))
    if not res.success:
        raise HTTPException(422, "The statement could not be read: {}".format(res.error))
    df = res.df.astype(str)
    # The header row too: a statement's first line is sometimes a payment.
    out = billing.upi_queue.match_statement([list(df.columns)] + df.values.tolist())
    logger.info("UPI statement matched: %d approved, %d wrong amount",
                len(out["approved"]), len(out["wrong_amount"]))
    return out


@admin_router.post("/upi-payments/{item_id}")
def decide_upi_payment(item_id: str, req: UpiDecision):
    item = billing.upi_queue.decide(item_id, req.approve, req.note)
    logger.info("UPI payment %s %s", item_id, item["status"])
    return item


class UnlimitedRequest(BaseModel):
    unlimited: bool


@admin_router.post("/users/{username}/unlimited")
def set_unlimited(username: str, req: UnlimitedRequest):
    """Never charge this account (your own, a partner's, a demo)."""
    from fastapi import HTTPException
    from app.services.user_store import user_store
    username = username.strip().lower()
    if not user_store.exists(username):
        raise HTTPException(404, "No such user")
    credit_store.set_unlimited(username, req.unlimited)
    return credit_store.balance(username)
