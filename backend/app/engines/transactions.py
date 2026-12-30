"""
engines/transactions.py — what an order-line extract is made of.

A shop's export is usually one row per line item: an order (invoice)
number that repeats for every product on the order, a quantity, a unit
price, and often no revenue column at all. Every engine used to guess
these columns on its own, and each guess failed differently on the same
file: frequency counted line items as orders ("138.7 orders per
customer"), a customer's "spend" was the sum of the unit prices of what
they bought, and the scorecard found no revenue and skipped the business
figures altogether.

This module is the single place those columns are found:

  order_column      the order / invoice identifier, if any
  quantity_column   units on the line
  unit_price_column the per-unit price (never itself a revenue figure)
  derive_line_revenue adds Revenue = quantity × unit price when the file
                    has no revenue measure, so totals are real sales
  cancellation_mask the lines that reverse a sale (a negative quantity,
                    or an invoice number in the 'C…' cancellation form)

A derived revenue keeps the sign of the quantity: returns and
cancellations subtract, so a total is net sales, as an accountant would
report it.
"""
from __future__ import annotations

import logging
from typing import Optional, Tuple

import pandas as pd

from app.services.columns import RATES, money_column, order_column, pick

logger = logging.getLogger(__name__)

DERIVED_REVENUE = "Revenue"


def quantity_column(df: pd.DataFrame) -> Optional[str]:
    """The units on a line: "Quantity", "Units Sold". Not units per pack, a
    unit price, or what is left on the shelf."""
    return (pick(df, "quantity", kind="number", but=RATES + ("price", "cost", "stock", "discount"))
            or pick(df, "units", kind="number", but=RATES + (
                "price", "cost", "stock", "id", "no", "number", "code")))


def unit_price_column(df: pd.DataFrame) -> Optional[str]:
    """A per-unit price: "Price", "UnitPrice", "unit_price". Not "Total
    Price" or "Price Paid Total", which are line amounts, nor the price
    before a discount when the one after it is there too."""
    but = ("total", "amount", "sum", "line", "paid", "cost", "index", "change", "percent",
           "range", "band", "category", "competitor", "original", "old", "list", "mrp")
    return pick(df, "unit price", "selling price", "sale price", "discounted price", "price",
                kind="number", but=but)


def derive_line_revenue(df: pd.DataFrame) -> Tuple[pd.DataFrame, Optional[str]]:
    """`df` with a Revenue column (quantity × unit price) when the file has
    a quantity and a unit price but no amount of its own, and the note that
    says so; otherwise `df` unchanged and None. The note goes wherever the
    figures are shown, because a reader must know revenue was computed."""
    if DERIVED_REVENUE in df.columns or money_column(df)[0] is not None:
        return df, None
    qty, price = quantity_column(df), unit_price_column(df)
    if qty is None or price is None:
        return df, None
    line = (pd.to_numeric(df[qty], errors="coerce")
            * pd.to_numeric(df[price], errors="coerce")).round(2)
    if line.notna().sum() < 10:
        return df, None
    out = df.copy()
    out[DERIVED_REVENUE] = line
    note = (_NOTE_START + "'{r}' was added as '{q}' × '{p}' "
            "on every line. Returns and cancellations have a negative quantity "
            "and subtract, so totals are net sales.").format(
                r=DERIVED_REVENUE, q=qty, p=price)
    return out, note


_NOTE_START = "The file has no revenue column, so "


def is_derivation_note(text) -> bool:
    """True for the note derive_line_revenue writes into a dataset's
    warnings, so a report can repeat it in its basis of preparation."""
    return isinstance(text, str) and text.startswith(_NOTE_START)


def cancellation_mask(df: pd.DataFrame) -> Optional[pd.Series]:
    """Lines that reverse a sale: a negative quantity, or an invoice in the
    'C' + number form many shop systems use for a cancellation. None when
    the file has neither a quantity nor an order column to tell."""
    qty, order = quantity_column(df), order_column(df)
    if qty is None and order is None:
        return None
    mask = pd.Series(False, index=df.index)
    if qty is not None:
        mask |= pd.to_numeric(df[qty], errors="coerce").lt(0).fillna(False)
    if order is not None:
        s = df[order].astype("string")
        mask |= s.str.match(r"^\s*[Cc]\d").fillna(False).astype(bool)
    return mask


def count_orders(df: pd.DataFrame, by: Optional[str] = None):
    """Orders, not lines: distinct order numbers when there is an order
    column, otherwise rows. With `by`, a Series per group."""
    order = order_column(df, exclude=(by,) if by else ())
    if by is None:
        return int(df[order].nunique()) if order else len(df)
    g = df.groupby(by, observed=True)
    return g[order].nunique() if order else g.size()
