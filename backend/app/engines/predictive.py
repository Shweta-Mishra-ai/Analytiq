"""
core/predictive.py — Model-based predictive drivers for a binary target.

Turns the report from purely descriptive ("attrition is 16%") into predictive
("these factors most predict who leaves, the model separates leavers from
stayers with AUC 0.84, and this profile leaves at 3x the base rate").

No Streamlit. Fully guarded — returns None on any failure so the report can
simply omit the section rather than crash. Uses scikit-learn's RandomForest
(robust to mixed types after light encoding); SHAP is NOT required.
"""
from __future__ import annotations
import logging
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from app.services.dtypes import is_categorical_like

logger = logging.getLogger(__name__)

_BINARY_TARGET_NAMES = ("attrition", "left", "churn", "churned", "exited",
                        "resigned", "terminated", "is_fraud", "default")


@dataclass
class TopCluster:
    description: str      # e.g. "Sales Representative + tenure ≤ 2 yrs"
    n: int                # size of the cluster
    n_events: int         # events (e.g. leavers) inside it
    rate: float           # event rate inside the cluster (%)
    base_rate: float      # overall event rate (%)
    share_of_events: float  # % of ALL events this cluster accounts for


def pick_heatmap_dims(df: pd.DataFrame, target_col: str):
    """Two low-cardinality categorical columns that best separate the target —
    the axes for a 2-way risk heatmap. Returns (dim_a, dim_b) or None."""
    try:
        y = _to_binary(df[target_col])
        if y is None:
            return None
        cats = []
        for c in df.columns:
            if c == target_col:
                continue
            s = df[c]
            if (is_categorical_like(s)
                    or s.nunique() <= 8):
                nun = s.nunique(dropna=True)
                if 2 <= nun <= 9:
                    # variance of group event-rate = how well it separates
                    try:
                        rate = df.assign(_e=y.values).groupby(c, observed=True)["_e"].mean()
                        cats.append((c, float(rate.std()), nun))
                    except Exception:
                        logger.warning("candidate-column event-rate calc failed for '%s'", c, exc_info=True)
        if len(cats) < 2:
            return None
        cats.sort(key=lambda x: x[1], reverse=True)
        # Prefer a small (≤3) dimension as the columns axis for a compact grid.
        a = cats[0][0]
        b = next((c for c, _, n in cats[1:] if n <= 4), cats[1][0])
        return (a, b)
    except Exception:
        logger.warning("pick_heatmap_dims failed", exc_info=True)
        return None


def find_top_cluster(df: pd.DataFrame, target_col: str) -> Optional[TopCluster]:
    """
    The single most concrete, actionable finding: the 2-way segment that
    accounts for the LARGEST share of events while having an elevated rate.
    Produces the reviewer's ideal — "Sales Reps with tenure ≤2 yrs are the
    largest attrition cluster" — instead of a generic template.
    """
    try:
        y = _to_binary(df[target_col])
        if y is None or y.sum() < 10:
            return None
        base = float(y.mean())
        total_events = int(y.sum())
        work = df.copy()
        work["_evt"] = y.values

        # Build candidate segment columns: categoricals (2-12 vals) + binned
        # key numerics (tenure/income/age/hours…) into quartile-ish bands.
        seg_cols = []
        for c in df.columns:
            if c == target_col:
                continue
            s = df[c]
            if is_categorical_like(s) or s.nunique() <= 6:
                if 2 <= s.nunique(dropna=True) <= 12:
                    seg_cols.append(c)
                    work[c] = s.astype(str)
            elif pd.api.types.is_numeric_dtype(s) and s.nunique() > 8 \
                    and any(k in c.lower() for k in
                            ("year", "tenure", "age", "income", "salary", "hour",
                             "rate", "distance", "experience", "month", "charge")):
                try:
                    q = s.quantile([0, .25, .5, .75, 1]).values
                    edges = sorted(set(round(float(e), 2) for e in q))
                    if len(edges) >= 3:
                        labels = []
                        for k in range(len(edges) - 1):
                            lo, hi = edges[k], edges[k + 1]
                            if k == 0:
                                labels.append(f"≤ {hi:g}")
                            elif k == len(edges) - 2:
                                labels.append(f"> {lo:g}")
                            else:
                                labels.append(f"{lo:g}–{hi:g}")
                        band = pd.cut(s, bins=edges, labels=labels,
                                      include_lowest=True).astype(str)
                        work[c + "__band"] = band
                        if 2 <= band.nunique() <= 6:
                            seg_cols.append(c + "__band")
                except Exception:
                    logger.warning("numeric-band candidate calc failed for '%s'", c, exc_info=True)
        if len(seg_cols) < 2:
            return None

        best = None
        # Limit combinatorics — top segments only
        for i in range(len(seg_cols)):
            for j in range(i + 1, len(seg_cols)):
                a, b = seg_cols[i], seg_cols[j]
                try:
                    grp = work.groupby([a, b], observed=True)["_evt"].agg(["mean", "sum", "count"])
                    # A genuine hotspot: rate >= 1.5x base, meaningful size,
                    # and NOT just the majority segment (< 60% of all records).
                    grp = grp[(grp["count"] >= 15)
                              & (grp["mean"] >= base * 1.5)
                              & (grp["count"] <= 0.6 * len(work))]
                    if grp.empty:
                        continue
                    # Score = events contributed x lift — rewards clusters that
                    # are both large AND sharply elevated (a true concentration).
                    grp = grp.assign(_score=grp["sum"] * (grp["mean"] / base))
                    top = grp.sort_values("_score", ascending=False).iloc[0]
                    score = float(top["_score"])
                    if best is None or score > best[4]:
                        va, vb = grp.sort_values("_score", ascending=False).index[0]
                        best = (
                            (a, va, b, vb),
                            int(top["sum"]),
                            int(top["count"]),
                            float(top["mean"]) * 100,
                            score,
                        )
                except Exception:
                    logger.debug("cluster pair failed %s x %s", a, b, exc_info=True)

        if not best:
            return None
        (a, va, b, vb), n_events, n, rate, _ = best

        def _clean(col, val):
            col = col.replace("__band", "").replace("_", " ")
            return f"{col} = {val}"

        desc = f"{_clean(a, va)} AND {_clean(b, vb)}"
        return TopCluster(
            description=desc, n=n, n_events=n_events, rate=rate,
            base_rate=base * 100,
            share_of_events=n_events / max(total_events, 1) * 100,
        )
    except Exception:
        logger.warning("find_top_cluster failed", exc_info=True)
        return None


@dataclass
class DriverResult:
    target: str
    auc: float
    accuracy: float
    n_rows: int
    n_features: int
    top_drivers: List[Tuple[str, float]] = field(default_factory=list)  # (feature, importance%)
    high_risk_profile: str = ""
    high_risk_rate: float = 0.0
    base_rate: float = 0.0
    high_risk_n: int = 0
    model_name: str = "Random Forest"
    # Which value of the target is modelled as "the outcome", stated so the
    # reader knows what a "rate" means here.
    event_label: str = ""
    # Whether the model beats chance at all. Importances always sum to 100%,
    # so on an unpredictable outcome they rank noise just as confidently.
    signal: str = "unknown"          # useful | weak | none | unknown
    auc_p_value: float = float("nan")
    verdict: str = ""
    # Said when only part of the rows was used; `high_risk_n` counts those.
    note: str = ""


def _judge_signal(auc: float, n_pos: int, n_neg: int, target: str,
                  event: str) -> Tuple[str, float, str]:
    """Is the cross-validated AUC better than a coin toss, and by how much?

    Under "no signal" the AUC is a Mann–Whitney U / (n1·n2) with variance
    (n1 + n2 + 1) / (12·n1·n2) (Hanley & McNeil). That formula ignores the
    variance added by refitting on each fold: on 20 pure-noise datasets
    (600 rows, 10% events) the cross-validated AUC averaged 0.495 with a
    spread of 0.049, not the 0.039 it assumes, and 2 of 20 passed p < 0.05.
    An AUC floor of 0.60 is therefore required as well before any signal
    is claimed; a permutation test would settle it exactly but means
    refitting the forest dozens of times per request.
    """
    from scipy.stats import norm
    what = f"{target} = “{event}”" if event else target
    if not np.isfinite(auc) or n_pos == 0 or n_neg == 0:
        return ("unknown", float("nan"),
                "The model's accuracy could not be measured, so this ranking is unverified.")
    se = np.sqrt((n_pos + n_neg + 1) / (12.0 * n_pos * n_neg))
    p = float(norm.sf((auc - 0.5) / se))
    if p >= 0.05 or auc < 0.60:
        return ("none", p,
                f"These columns do not predict {what} better than chance "
                f"(cross-validated AUC {auc:.2f}; 0.50 is a coin toss). The ranking "
                f"shows what the model leaned on, not what drives the outcome — "
                f"do not act on it.")
    if auc < 0.70:
        return ("weak", p,
                f"These columns predict {what} only weakly (AUC {auc:.2f}; 0.50 is "
                f"chance, 1.00 perfect). Treat the ranking as leads to check, not causes.")
    return ("useful", p,
            f"These columns predict {what} well (AUC {auc:.2f}). The ranking shows "
            f"what the model relies on — an association, not proof of cause.")


def find_binary_target(df: pd.DataFrame) -> Optional[str]:
    """A column suitable as a prediction target: named like a churn/attrition
    flag AND effectively binary (2 classes, both present, not degenerate)."""
    for col in df.columns:
        cl = col.lower().strip()
        if not any(k in cl for k in _BINARY_TARGET_NAMES):
            continue
        s = df[col].dropna()
        if s.nunique() == 2 and 20 <= len(s):
            vc = s.value_counts(normalize=True)
            if vc.min() >= 0.02:          # minority class at least 2%
                return col
    return None


def binary_target_candidates(df: pd.DataFrame) -> List[str]:
    """Every column that can serve as a two-outcome target, flag-like names
    first. Detection by name alone missed ordinary outcomes such as
    "returned" or "converted", and the page then said there was none."""
    from app.engines.domains.base import is_id_column
    named, flagged, other = [], [], []
    for col in df.columns:
        s = df[col].dropna()
        if len(s) < 40 or s.nunique() != 2 or is_id_column(col, df[col]):
            continue
        if s.value_counts(normalize=True).min() < 0.02:
            continue
        if any(k in str(col).lower() for k in _BINARY_TARGET_NAMES):
            named.append(col)
        elif {str(v).lower().strip() for v in s.unique()} & (_EVENT_WORDS | {"no", "false", "n", "0", "0.0"}):
            # Yes/No-style values read as an outcome; web/store does not.
            flagged.append(col)
        else:
            other.append(col)
    return named + flagged + other


_EVENT_WORDS = {"yes", "1", "1.0", "true", "left", "churned", "y", "t", "returned",
                "cancelled", "canceled", "defaulted", "converted", "lost", "failed",
                "attrited", "resigned", "terminated", "fraud", "won"}


def _to_binary(s: pd.Series) -> Optional[Tuple[pd.Series, str]]:
    """Map a 2-class column to 0/1 and name the value coded as 1.

    Values outside the known event words (e.g. "Kept"/"Lapsed") used to map
    to all zeros, leaving one class and no model. When neither value is a
    recognised event, the rarer value is modelled as the outcome — and the
    result says which.
    """
    vals = s.dropna().unique()
    if len(vals) != 2:
        return None
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        hi = max(vals)
        return (s == hi).astype(int), str(hi)
    norm = s.astype(str).str.lower().str.strip()
    lowered = {str(v).lower().strip(): v for v in vals}
    events = [k for k in lowered if k in _EVENT_WORDS]
    if len(events) == 1:
        event = events[0]
    else:
        event = norm.value_counts().idxmin()
    return (norm == event).astype(int), str(lowered.get(event, event))


def _cv_proba_and_importance(model, X: pd.DataFrame, y: pd.Series, col_origin: dict,
                             folds: int, repeats: int = 2, max_test: int = 2000):
    """Out-of-fold probabilities, and (column, % of the importance) for each
    original column: how much the model's AUC on the fold it did not train
    on drops when that column is shuffled (a category's one-hot parts
    together), averaged over the folds.

    The forest's own split counts were used before, and they favour columns
    with many distinct values whatever their link to the outcome: monthly
    income, pure noise in a test file, ranked third at 11%, level with
    tenure, which drives attrition there."""
    from sklearn.base import clone
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    proba = np.zeros(len(y))
    groups: dict = {}
    for c in X.columns:
        groups.setdefault(col_origin.get(c, c), []).append(c)
    drops = {g: 0.0 for g in groups}
    rng = np.random.default_rng(42)
    for tr, te in StratifiedKFold(folds, shuffle=True, random_state=42).split(X, y):
        m = clone(model).fit(X.iloc[tr], y.iloc[tr])
        proba[te] = m.predict_proba(X.iloc[te])[:, 1]
        sub = te[:max_test]
        X_te, y_te = X.iloc[sub], y.iloc[sub]
        if y_te.nunique() < 2:
            continue
        base = float(roc_auc_score(y_te, m.predict_proba(X_te)[:, 1]))
        for origin, cols in groups.items():
            for _ in range(repeats):
                shuffled = X_te.copy()
                shuffled[cols] = shuffled[cols].to_numpy()[rng.permutation(len(shuffled))]
                drops[origin] += base - float(roc_auc_score(y_te, m.predict_proba(shuffled)[:, 1]))
    drops = {g: max(v, 0.0) for g, v in drops.items()}
    whole = sum(drops.values())
    if whole <= 0:
        ranked = [(c, 0.0) for c in list(groups)[:8]]
    else:
        ranked = sorted(((c, v / whole * 100) for c, v in drops.items()),
                        key=lambda kv: kv[1], reverse=True)[:8]
    return proba, ranked


def compute_drivers(df: pd.DataFrame, target_col: str,
                    max_rows: int = 20000) -> Optional[DriverResult]:
    """Fit a RandomForest to predict the target and return ranked drivers +
    model quality + the highest-risk profile. Returns None if not feasible."""
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import roc_auc_score, accuracy_score
    except Exception:
        logger.warning("scikit-learn unavailable — predictive section skipped")
        return None

    try:
        data = df.dropna(subset=[target_col]).reset_index(drop=True)
        coded = _to_binary(data[target_col])
        if coded is None:
            return None
        y, event_label = coded
        if y.nunique() < 2 or len(y) < 40:
            return None
        base_rate = float(y.mean()) * 100          # of every row
        n_all = len(data)
        if n_all > max_rows:
            data = data.sample(max_rows, random_state=42)
            y = y.loc[data.index]

        # Feature matrix: numeric as-is, small categoricals one-hot encoded.
        feat = data.drop(columns=[target_col])
        num = feat.select_dtypes(include="number")
        # Drop ID-like / constant numeric columns
        from app.engines.domains.base import is_id_column
        num = num.loc[:, [c for c in num.columns
                          if num[c].nunique() > 1 and not is_id_column(c, num[c])]]
        cats = [c for c in feat.select_dtypes(include=["object", "string", "category", "bool"]).columns
                if 2 <= feat[c].nunique() <= 15]
        parts = [num.fillna(num.median(numeric_only=True))]
        col_origin = {c: c for c in num.columns}
        for c in cats:
            dummies = pd.get_dummies(feat[c].astype(str), prefix=c, prefix_sep=" = ")
            for dc in dummies.columns:
                col_origin[dc] = c
            parts.append(dummies)
        X = pd.concat(parts, axis=1)
        if X.shape[1] == 0 or X.shape[0] < 40:
            return None

        model = RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_leaf=15,
            class_weight="balanced", random_state=42, n_jobs=-1)

        # Cross-validated quality (honest — not train-set optimism), and
        # the drivers measured on the same held-out folds.
        folds = 5 if y.sum() >= 25 else 3
        try:
            proba, ranked = _cv_proba_and_importance(model, X, y, col_origin, folds)
            auc = float(roc_auc_score(y, proba))
            acc = float(accuracy_score(y, (proba >= 0.5).astype(int)))
        except Exception:
            logger.warning("CV scoring failed", exc_info=True)
            return None

        # Highest-risk profile: the model's top quintile by predicted
        # probability. proba is positional (row order of X/data), so index
        # positionally with .iloc — not .loc.
        n_pos = int(y.sum())
        signal, auc_p, verdict = _judge_signal(auc, n_pos, len(y) - n_pos,
                                               target_col, event_label)

        # A "highest-risk group" picked by a model with no signal is a random
        # fifth of the rows, whatever its rate happens to be.
        profile, hr_rate, hr_n = "", 0.0, 0
        if proba is not None and signal != "none":
            thr = float(np.quantile(proba, 0.80))
            mask = np.asarray(proba >= thr)
            hr_n = int(mask.sum())
            if hr_n >= 10:
                y_arr = y.to_numpy()
                hr_rate = float(y_arr[mask].mean()) * 100
                hi_rows = data.iloc[mask]
                drivers2 = [c for c, _ in ranked[:2]]
                bits = []
                for c in drivers2:
                    if c in num.columns:
                        med = float(hi_rows[c].median())
                        val = f"{med:,.0f}" if abs(med) >= 100 else f"{med:.2f}"
                        bits.append(f"{c} ≈ {val}")
                    elif c in cats:
                        # The value this group has far more of than everyone
                        # else, not its most common one. The most common
                        # value is usually just the largest group: the
                        # profile read "Overtime = 'Yes'; Department =
                        # 'Engineering'" because Engineering is the biggest
                        # department, while its attrition was below the
                        # company's and Support's was twice it.
                        hi_share = hi_rows[c].astype(str).value_counts(normalize=True)
                        all_share = data[c].astype(str).value_counts(normalize=True)
                        lift = (hi_share / all_share.reindex(hi_share.index)).where(
                            hi_share >= 0.10).dropna()
                        if len(lift) and float(lift.max()) >= 1.2:
                            bits.append(f"{c} = '{lift.idxmax()}'")
                profile = "; ".join(bits)

        return DriverResult(
            target=target_col, auc=auc, accuracy=acc,
            n_rows=len(data), n_features=X.shape[1],
            top_drivers=ranked, base_rate=base_rate,
            high_risk_profile=profile, high_risk_rate=hr_rate, high_risk_n=hr_n,
            event_label=event_label, signal=signal, auc_p_value=auc_p,
            verdict=verdict,
            note=("Worked out on a random {:,} of the {:,} rows.".format(len(data), n_all)
                  if n_all > len(data) else ""),
        )
    except Exception:
        logger.warning("compute_drivers failed", exc_info=True)
        return None
