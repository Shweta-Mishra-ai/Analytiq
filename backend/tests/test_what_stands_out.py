"""
What a report leads with: the difference that matters, told as large as it is,
and only where chance does not give the same. Each file here holds one planted
effect, or none.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest

from app.engines.domains import marketing as mk
from app.engines.domains.separates import outcome_insights
from app.engines.story_engine import generate_story
from app.services.stat_guards import same_ratio, series_move


def _days(r, n, days=720):
    return pd.Timestamp("2023-01-01") + pd.to_timedelta(r.integers(0, days, n), "D")


def _said(story) -> str:
    parts = [story.headline, *story.key_findings, *story.business_risks, *story.opportunities,
             *story.recommended_actions]
    for i in story.top_insights:
        parts += [i.title, i.problem, i.cause, i.evidence, i.action, i.impact]
    return " ".join(str(p) for p in parts)


# ── sales ─────────────────────────────────────────────────

def _sales(n=2500, seed=1, discount_hurts=True, orders=None):
    r = np.random.default_rng(seed)
    region = r.choice(["North", "South", "East", "West"], n)
    df = pd.DataFrame({"Order Date": _days(r, n), "Region": region,
                       "Category": r.choice(["Furniture", "Technology", "Supplies"], n),
                       "Discount": r.choice([0, .1, .2, .3], n),
                       "Sales": (r.gamma(4, 60, n) * np.where(region == "South", 2.2, 1)).round(2)})
    df["Profit"] = ((df["Sales"] * (.25 - df["Discount"]) if discount_hurts else 0)
                    + r.normal(0 if discount_hurts else 12, 8, n)).round(2)
    if orders:
        df.insert(0, "Order ID", ["O%05d" % i for i in (
            np.arange(n) if orders == "one line" else r.integers(0, n // 2, n))])
    return df


def test_a_region_is_never_behind_by_more_than_all_of_it():
    """"'East' trails the top region 'South' by 117%"."""
    story = generate_story(_sales())
    title = next(i.title for i in story.top_insights if i.category == "regional")
    assert re.match(r"'South' sells 2\.\d times as much per record as '(North|East|West)'", title), title
    assert not re.search(r"trails [^:.]* by \d|1\d\d% (smaller|below|behind)", _said(story))
    card = next(i for i in story.top_insights if i.category == "regional")
    behind = re.search(r"is (\d+)% smaller than", card.problem)
    assert behind and 45 <= int(behind[1]) <= 65, card.problem


def test_the_region_that_brings_most_is_the_one_with_most_revenue():
    """Eight in ten rupees came from one region's small orders: the report
    called revenue well spread, and named the region of a few large ones."""
    r = np.random.default_rng(2)
    region = np.repeat(["Metro", "Hills", "Coast"], [4200, 250, 250])
    df = pd.DataFrame({"Order Date": _days(r, len(region)), "Region": region,
                       "Sales": (r.gamma(4, 25, len(region)) * np.where(region == "Metro", 1, 2)).round(2)})
    said = " ".join(generate_story(df).key_findings)
    assert re.search(r"'Metro' brings in (7|8|9)\d% of revenue, the most of 3 regions", said), said


def _loss_card(df):
    return next(i for i in generate_story(df).top_insights if "loss-making" in i.title)


def test_losses_name_what_the_losing_orders_share():
    """"The cause is not identifiable from this data", in a file where every
    one of them had a high discount."""
    card = _loss_card(_sales())
    assert "'Discount'" in card.evidence and "'Discount'" in card.action
    assert "association" in card.cause and "not in the data" not in card.cause
    chance = _loss_card(_sales(discount_hurts=False, seed=5))
    assert "No column of this file separates them" in chance.cause, chance.evidence
    assert "'Discount'" not in chance.evidence + chance.action


@pytest.mark.parametrize("orders,unit", [("one line", "transaction"), ("many", "order line"),
                                         (None, "record")])
def test_losses_are_counted_in_what_a_row_is(orders, unit):
    """"771 of 3,000 transactions" was said of 1,400 orders of several lines."""
    card = _loss_card(_sales(orders=orders))
    assert re.match(r"[\d,]+ loss-making {}s \(\d+%\)".format(unit), card.title), card.title


# ── differences between groups ────────────────────────────

def _shop(seed=3, n=2400, app=1.8, web_rating=1.0, web_returns=.30, reason=False):
    r = np.random.default_rng(seed)
    channel = r.choice(["App", "Web", "Store"], n)
    back = r.random(n) < np.where(channel == "Web", web_returns, .08)
    df = pd.DataFrame({
        "visit": _days(r, n), "channel": channel, "shift": r.choice(["early", "late"], n),
        "basket": (r.gamma(4, 200, n) * np.where(channel == "App", app, 1)).round(2),
        "rating": np.clip(4 - web_rating * (channel == "Web") + r.integers(-1, 2, n), 1, 5),
        "returned": np.where(back, "Yes", "No")})
    if reason:
        df["return_reason"] = np.where(back, r.choice(["size", "colour"], n), "none")
    return df


def test_each_measure_that_differs_is_told_once():
    """Only the largest difference was told: that web orders were rated a
    point lower was, that an app's orders are worth nearly twice as much was not."""
    titles = [i.title for i in generate_story(_shop()).top_insights if i.category == "segmentation"]
    by_channel = [t for t in titles if "by 'channel'" in t]
    assert any("'basket'" in t and "'App'" in t for t in by_channel), titles
    assert any("'rating'" in t and "'Web'" in t for t in by_channel), titles
    assert len(titles) == len(set(titles)) and len(by_channel) <= 3
    assert not any("'shift'" in t for t in titles)


def test_what_separates_the_returns_is_told():
    """Yes/no results were never compared, by anything."""
    story = generate_story(_shop())
    card = next(i for i in story.top_insights if i.title.startswith("'returned'"))
    assert re.match(r"'returned': (2|3)\d% of 'channel' = 'Web', against \d% of '(App|Store)'",
                    card.title), card.title
    assert card.severity == "warning" and "association" in card.cause
    assert any("'returned' is 'Yes' on" in x for x in story.business_risks)


def test_the_reason_of_a_return_does_not_explain_returns():
    ins = []
    outcome_insights(_shop(reason=True), (), ins, [], [])
    assert ins and not any("return_reason" in i.title + i.evidence for i in ins)


def test_returns_by_chance_are_blamed_on_nothing():
    named = 0
    for seed in range(150):
        ins = []
        outcome_insights(_shop(seed, 900, app=1, web_rating=0, web_returns=.08), (), ins, [], [])
        named += bool(ins)
    assert named <= 6, named                                      # 1 in 100 is what the rule allows


# ── against the budget ────────────────────────────────────

def _budget(seed=4, n=2400, over=1.3, since=None, names=("Budget", "Actual"), by="Department"):
    r = np.random.default_rng(seed)
    dep, day, plan = r.choice(["IT", "HR", "Ops", "Sales"], n), _days(r, n, 730), r.gamma(5, 2000, n)
    much = np.where((dep == "IT") & (day >= pd.Timestamp(since or "2000-01-01")), over, 1)
    return pd.DataFrame({"Date": day, by: dep, names[0]: plan.round(),
                         names[1]: (plan * much * r.normal(1, .1, n)).round()})


def test_a_department_over_budget_all_year_is_the_headline():
    """It was a bullet in a list, under a headline that compared the
    departments' typical invoice."""
    story = generate_story(_budget())
    assert re.match(r"'IT' is (29|30|31)% over budget", story.headline), story.headline
    first = story.top_insights[0]
    assert re.match(r"'IT' is (29|30|31)% over budget: [\d,]+ more than planned$", first.title), first.title
    assert first.severity == "high"
    assert re.match(r"Without 'IT', the total is [+-]0\.\d% against budget\.", first.impact), first.impact


def test_more_income_than_planned_is_no_overspending():
    names = ("Planned Revenue", "Actual Revenue")
    above = _said(generate_story(_budget(names=names)))
    assert "over budget:" not in above and "overspending" not in above
    short = generate_story(_budget(names=names, over=.75))
    assert any(re.match(r"'IT' is 2\d% short of its plan", i.title) for i in short.top_insights), \
        [i.title for i in short.top_insights]


def test_a_budget_left_this_quarter_is_told_once():
    """Both the drift and the year's variance made a card about it."""
    cards = [i for i in generate_story(_budget(since="2024-10-01", over=1.6)).top_insights
             if i.category == "finance_budget" and "'IT'" in i.title]
    assert len(cards) == 1 and "overspending since Oct 2024" in cards[0].title, [c.title for c in cards]


def test_a_budget_kept_makes_no_card():
    story = generate_story(_budget(over=1))
    assert not [i.title for i in story.top_insights if i.category == "finance_budget"]


# ── campaigns ─────────────────────────────────────────────

def _campaigns(seed, camps=10, days=60, weak=1.0, budgets=1.0, order=150, clicks=200, channel=False):
    """Campaigns of one mix, the first converting `weak` times as well. The
    rates of the days differ, as they do."""
    r = np.random.default_rng(seed)
    size = np.exp(r.normal(0, budgets, camps))
    k = np.repeat(np.arange(camps), days)
    n = np.floor(size[k] * r.lognormal(np.log(clicks), .5, len(k))) + 1
    rate = np.where(k == 0, .03 * weak, .03)
    won = r.binomial(n.astype(int), r.beta(rate * 150, (1 - rate) * 150))
    df = pd.DataFrame({"Date": pd.Timestamp("2024-01-01") + pd.to_timedelta(np.tile(np.arange(days), camps), "D"),
                       "Campaign": ["Camp %d" % i for i in k], "Impressions": (n * 40).astype(int),
                       "Clicks": n.astype(int), "Spend": (n * r.lognormal(.5, .2, len(k))).round(2),
                       "Conversions": won, "Revenue": (won * r.gamma(9, order / 9, len(k))).round(2)})
    return df if days > 1 else df.drop(columns="Date")


def _run(df):
    ins, findings, risks, opps = [], [], [], []
    mk.run_marketing(df, ins, findings, risks, opps)
    return ins, " ".join(findings), " ".join(risks), " ".join(opps)


@pytest.mark.parametrize("budgets", [0.0, 1.2])
def test_ten_campaigns_of_one_mix_are_not_told_apart(budgets):
    """The clicks were counted as independent of each other, and the rates of
    ten equal campaigns "differed by more than chance" in 198 of 200 files."""
    cards = claims = moves = 0
    for seed in range(60):
        ins, findings, risks, opps = _run(_campaigns(seed, budgets=budgets))
        cards += bool(ins)
        claims += "Conversion rates differ" in findings
        moves += "test more budget" in opps or "returning less than" in risks
    assert cards <= 4 and claims <= 4 and moves <= 4, (cards, claims, moves)


def test_a_campaign_half_as_good_is_found():
    found = 0
    for seed in range(20):
        ins, findings, _, _ = _run(_campaigns(seed, weak=.4, budgets=.4))
        found += any("(Camp 0)" in i.title for i in ins) and "Conversion rates differ" in findings
    assert found >= 18, found


def test_what_chance_explains_is_said_so():
    _, findings, _, _ = _run(_campaigns(1, budgets=.4))
    said = r"runs from [\d.,]+ to [\d.,]+ across campaigns, (no more than chance explains|which chance may explain) \(p=0\.\d\d\)"
    assert re.search("Return on ad spend " + said, findings), findings
    assert re.search("Cost per conversion " + said, findings), findings


def test_one_row_a_campaign_is_judged_by_its_conversions():
    def totals(seed, **mix):
        """A month of each campaign in one row, as an export by campaign has it."""
        days = _campaigns(seed, camps=8, days=30, **mix)
        return days.drop(columns="Date").groupby("Campaign", as_index=False).sum()

    few, many = 0, 0
    for seed in range(40):
        few += any("per conversion as" in i.title for i in _run(totals(seed, clicks=5))[0])
        big = totals(seed, clicks=2000, weak=.3, budgets=.3)
        many += any("'Camp 0' pays" in i.title for i in _run(big)[0])
    assert few <= 2 and many >= 36, (few, many)


def test_spend_that_loses_money_everywhere_is_told_as_that():
    """No campaign is to blame: the card ranked them all the same."""
    ins, _, risks, _ = _run(_campaigns(3, order=20, budgets=.3))
    assert [i.title for i in ins] == [ins[0].title]
    assert re.match(r"Ad spend brings back 0\.\d\d for every unit spent$", ins[0].title), ins[0].title
    assert ins[0].severity == "high" and "Camp" not in ins[0].cause + risks


def test_no_conversions_count_only_where_some_were_due():
    df = _campaigns(4, budgets=0)
    quiet = df.iloc[:1].assign(Campaign="New", Conversions=0, Revenue=0)
    assert "no conversions" not in _run(pd.concat([df, quiet.assign(Spend=30.0)]))[2]
    dead = _run(pd.concat([df, quiet.assign(Spend=df["Spend"].sum() * .1)]))[2]
    assert "Campaigns with spend and no conversions: New" in dead


# ── the rules themselves ──────────────────────────────────

def test_one_ratio_for_all_is_called_different_as_often_as_p_says():
    r, low = np.random.default_rng(0), []
    for _ in range(400):
        g = np.repeat(np.arange(8), 12)
        x = np.exp(r.normal(0, 1, 8))[g] * r.lognormal(4, .6, len(g))
        low.append(same_ratio(r.poisson(x * r.gamma(5, .02, len(g))), x, g))
    low = np.array(low)
    assert (low < .01).mean() <= .035 and .01 <= (low < .05).mean() <= .10


def test_a_ratio_that_cannot_be_judged_is_not():
    one = np.arange(4)
    assert same_ratio([1, 2, 3, 4], [10, 10, 10, 10], one) is None              # one row each
    assert same_ratio([0, 0, 0, 0], [10, 10, 10, 10], [0, 0, 1, 1]) is None     # nothing came back
    assert same_ratio([1, 2], [10, 10], [0, 0]) is None                         # one group
    assert same_ratio([5, 5, 5, 5], [10, 10, 10, 10], [0, 0, 1, 1]) == 1.0      # exactly alike
    assert same_ratio([5, 5, 9, 9], [10, 10, 10, 10], [0, 0, 1, 1]) < 1e-6      # exactly not
    with_gaps = same_ratio([5, None, 5, 5, 6], [10, 10, 0, 10, 10], [0, 0, 0, 1, 1])
    assert with_gaps is None or 0 <= with_gaps <= 1


def test_a_line_moves_only_when_it_goes_somewhere():
    r = np.random.default_rng(6)
    assert series_move([5, 5, 5, 5, 5, 5]) is None
    assert series_move([1, 2, 3]) is None and series_move([1, 2, np.nan, 4, 5]) is None
    up = series_move(100 + 10 * np.arange(12) + r.normal(0, 5, 12))
    assert up.ends == 3 and up.last > up.first and 60 <= up.pct <= 100
    assert sum(series_move(r.normal(100, 15, 24)) is not None for _ in range(300)) <= 15
