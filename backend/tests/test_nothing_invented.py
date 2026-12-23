"""
A report may say what the file says. These are the things it used to add:
a currency, an authority, a price list of savings, a scale.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.engines.domains.base import infer_scale_bounds
from app.engines.health_engine import build_report_payload

APP = Path(__file__).resolve().parent.parent / "app"


def _code(path):
    return [line for line in path.read_text(encoding="utf-8").splitlines()
            if not line.strip().startswith("#")]


def test_no_text_puts_a_currency_on_a_number():
    """No file says which currency it is in, so no sentence may."""
    found = [f"{p.name}: {line.strip()}" for p in APP.rglob("*.py")
             for line in _code(p) if re.search(r"[$£€₹]\{[^}]*:?,?\.\d?f", line)]
    assert not found, found


def test_authorities_are_named_only_where_their_range_is_kept():
    """A name next to a figure is a citation. They live in one table."""
    allowed = {"industry_benchmarks.py", "report_blueprints.py",
               "prompt_builder.py"}
    names = re.compile(r"SHRM|Gallup|Mercer|McKinsey|Baymard|Amazon research")
    found = [f"{p.name}: {line.strip()}" for p in (APP / "engines").rglob("*.py")
             if p.name not in allowed for line in _code(p)
             if names.search(line) and '"' in line]
    assert not found, found


@pytest.fixture
def shop():
    rng = np.random.default_rng(4)
    n = 400
    qty = rng.integers(1, 5, n)
    price = rng.gamma(4, 25, n).round(2)
    return pd.DataFrame({
        "order_id": range(1, n + 1),
        "customer_id": np.repeat(np.arange(n // 4), 4),
        "category": rng.choice(["Toys", "Books", "Home"], n),
        "quantity": qty, "unit_price": price,
        "order_total": (qty * price).round(2)})


def test_a_price_is_not_called_an_order_value(shop):
    said = str(build_report_payload(shop, "ecommerce"))
    assert "AOV" not in said and "$" not in said


def test_nobody_is_won_back_where_everybody_came_back(shop):
    assert "one-time" not in str(build_report_payload(shop, "ecommerce"))


@pytest.mark.parametrize("values,top", [
    ([1, 2, 3, 4] * 50, 4),              # four answers, all in use
    ([1, 2, 3, 4, 5] * 50, 5),
    ([1] * 90 + [2] * 90 + [3] * 90 + [4] * 2, 5),   # hardly a top answer
    ([1.5, 2.5, 4.0] * 50, 5),           # averages
])
def test_a_four_point_scale_is_out_of_four(values, top):
    assert infer_scale_bounds(min(values), max(values), values)[1] == top


def test_the_cost_given_is_the_cost_used():
    """The form asks what replacing one person costs. The report took half
    and double of it."""
    text = "\n".join("\n".join(_code(p)) for p in
                     (APP / "engines" / "pdf").glob("*.py"))
    assert not re.search(r"avg_salary_k \* (0\.5|2)", text)
