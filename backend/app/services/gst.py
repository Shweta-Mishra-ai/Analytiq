"""
services/gst.py — what an Indian tax invoice says beyond its amount: who the
buyer is, the State the supply is made to, and the taxes that makes.

A supply inside the seller's own State carries CGST and SGST (UTGST in a union
territory without a legislature), half the rate each; to any other State, or
abroad, IGST at the full rate. The buyer's State is asked for: for services
sold online it has to be on the invoice whatever the amount.
"""
from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)

STATES = {
    "35": "Andaman and Nicobar Islands", "37": "Andhra Pradesh", "12": "Arunachal Pradesh",
    "18": "Assam", "10": "Bihar", "04": "Chandigarh", "22": "Chhattisgarh",
    "26": "Dadra and Nagar Haveli and Daman and Diu", "07": "Delhi", "30": "Goa",
    "24": "Gujarat", "06": "Haryana", "02": "Himachal Pradesh", "01": "Jammu and Kashmir",
    "20": "Jharkhand", "29": "Karnataka", "32": "Kerala", "38": "Ladakh", "31": "Lakshadweep",
    "23": "Madhya Pradesh", "27": "Maharashtra", "14": "Manipur", "17": "Meghalaya",
    "15": "Mizoram", "13": "Nagaland", "21": "Odisha", "34": "Puducherry", "03": "Punjab",
    "08": "Rajasthan", "11": "Sikkim", "33": "Tamil Nadu", "36": "Telangana", "16": "Tripura",
    "09": "Uttar Pradesh", "05": "Uttarakhand", "19": "West Bengal", "97": "Other Territory",
}
# Not a State code: a buyer outside India who pays in rupees.
ABROAD = "abroad"
_PLACES = {**STATES, ABROAD: "Outside India"}
# The union territories without a legislature of their own.
_UTGST = {"04", "26", "31", "35", "38", "97"}

MAX_NAME, MAX_ADDRESS = 120, 300


def is_gstin(number: str) -> bool:
    """Whether the last of its 15 characters, a check digit, fits the others:
    it does not when one is mistyped or two are swapped."""
    chars = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    if len(number) != 15 or any(c not in chars for c in number):
        return False
    total = 0
    for i, c in enumerate(number[:14]):
        product = chars.index(c) * (i % 2 + 1)
        total += product // 36 + product % 36
    return chars[-total % 36] == number[14]


def state_of(gstin: str) -> str:
    """The code of the State a GSTIN is registered in, "" for none."""
    return gstin[:2] if gstin[:2] in STATES else ""


def place_name(code: str) -> str:
    """ "Karnataka (29)", as invoices print it."""
    name = _PLACES.get(code, "")
    return f"{name} ({code})" if code in STATES else name


def places() -> list[dict]:
    """What a buyer can choose from, by name."""
    return [{"code": c, "name": n} for c, n in _PLACES.items()]


def taxes(amount: int, rate: float, seller: str, buyer: str) -> list[dict]:
    """The GST inside `amount` (in paise, tax included), by the State codes of
    the seller and the buyer. The two halves are equal, as they must be."""
    if buyer != seller:
        return [{"name": "IGST", "rate": rate,
                 "amount": amount - round(amount / (1 + rate / 100))}]
    half = round(amount * rate / 2 / (100 + rate))
    second = "UTGST" if seller in _UTGST else "SGST"
    return [{"name": name, "rate": rate / 2, "amount": half} for name in ("CGST", second)]


def buyer(name: str = "", address: str = "", state: str = "", gstin: str = "") -> dict:
    """Checked billing details, to print on a buyer's invoices. ValueError
    says what is wrong with them."""
    name = " ".join(name.split())
    address = "\n".join(line for line in (" ".join(x.split()) for x in address.splitlines())
                        if line)
    gstin = re.sub(r"[\s-]", "", gstin).upper()
    state = state.strip()
    if len(name) > MAX_NAME or len(address) > MAX_ADDRESS or address.count("\n") > 5:
        raise ValueError(f"Please keep the name under {MAX_NAME} characters and the address "
                         f"under {MAX_ADDRESS}, in at most six lines.")
    if state and state not in _PLACES:
        raise ValueError("Please choose a State from the list.")
    if gstin:
        if not is_gstin(gstin) or not state_of(gstin):
            raise ValueError(f"{gstin} is not a valid GSTIN; please check it for a typing "
                             "mistake.")
        if not name or not address:
            raise ValueError("An invoice with a GSTIN needs the registered name and address "
                             "of the business.")
        state = state_of(gstin)
    return {"name": name, "address": address, "state": state, "gstin": gstin}
