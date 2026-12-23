"""
engines/governance.py — what this data is, where it came from, what is
sensitive in it, and who it could identify.

An analysis report says what the data means. A governance record says
what the data *is*, and it is the half a client's legal, security or
compliance function asks for — usually after the analysis has already
been circulated.

The part that is genuinely hard, and that almost nothing computes, is
re-identification risk. Removing names does not anonymise a dataset: a
postcode, a date of birth and a gender identify most people in a
population on their own. So this measures k-anonymity over the
quasi-identifiers it can find — how many rows share each combination —
and reports the share of people who are unique or near-unique, which is
the number that decides whether a file can be shared.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import List, Optional

import pandas as pd

from app.engines.data_cleaner import filled_in
from app.engines.present import count as _C, label as _L, plural, value as _V
from app.services.dtypes import is_categorical_like, is_text_dtype

logger = logging.getLogger(__name__)


# ── classification ───────────────────────────────────────
#
# Names are read word by word. Read as a run of letters, "discount
# percentage", "stage" and "manager" all hold an "age", and the governance
# page of a sales report told the client that its discounts describe people.

# What tells who somebody is outright. Removing these is the first thing
# anyone does and the least of what is needed.
DIRECT_IDENTIFIERS = (
    "full_name", "first_name", "last_name", "surname", "contact_name",
    "username", "address", "street",
)
# Numbers somebody was issued, and the digits a value has to have for the
# column to hold them: "Mobile" is as often a kind of device, and "Account
# Number" the four digits of a ledger account.
ISSUED_NUMBERS = {
    "phone": 7, "mobile": 7, "telephone": 7, "contact_number": 7,
    "account_number": 6, "card_number": 6, "iban": 6, "passport": 4,
    "aadhaar": 4, "aadhar": 4, "ssn": 4, "national_id": 4, "nino": 4,
    "pan_number": 4, "licence": 4, "licence_number": 4, "license_number": 4,
}
EMAIL = ("email", "e_mail", "mail")

# Whom a number or a code can stand for. One that does is personal data
# still: the name is one list away.
PEOPLE = (
    "customer", "cust", "client", "employee", "emp", "staff", "worker",
    "patient", "student", "pupil", "learner", "user", "member",
    "subscriber", "guest", "visitor", "driver", "rider", "passenger",
    "tenant", "borrower", "applicant", "candidate", "donor", "volunteer",
    "policyholder", "claimant", "beneficiary", "contact", "person",
    "participant", "respondent", "lead", "agent", "rep", "salesperson",
    "manager", "doctor", "physician", "teacher",
)
_STANDS_FOR = re.compile(
    r"(?:^|_)(?:{0})s?(?:_?(?:id|no|num|number|code|key|ref|uuid|guid|hash))+$"
    .format("|".join(PEOPLE)))

# Of these, the ones that are as often a company.
_OR_A_COMPANY = {"customer", "cust", "client", "user", "member", "tenant",
                 "subscriber", "borrower", "contact", "lead"}

# What identifies nobody alone and most people in combination. This is the
# set k-anonymity is measured over. The first are about people wherever
# they stand; the second only in a file that is.
ABOUT_A_PERSON = (
    "birth", "birthday", "birthdate", "dob", "age", "gender", "sex",
    "marital", "marital_status", "nationality", "job_title", "jobtitle",
    "job_role", "jobrole", "hire_date", "joining_date",
)
WHERE_AND_WHEN = (
    "postcode", "postal_code", "zip", "zipcode", "pincode", "pin_code",
    "city", "town", "region", "district", "department", "start_date",
)
# Things that have an age too.
_AGE_OF_A_THING = {
    "account", "vehicle", "car", "property", "building", "house", "asset",
    "equipment", "machine", "invoice", "ticket", "order", "stock",
    "inventory", "debt", "receivable", "contract", "loan", "policy",
}

# GDPR Article 9 and equivalents: processing these needs a lawful basis
# beyond legitimate interest, and they must never be a chart dimension.
SPECIAL_CATEGORY = ("race", "orientation", "trade_union", "union_member",
                    "union_membership", "union")
_SPECIAL_STEMS = ("racial", "ethnic", "religio", "politic", "medical",
                  "medicat", "diagnos", "disab", "biometric", "genetic",
                  "sexual", "criminal", "convict", "pregnan")
# "Health Score" is how a customer account is doing, and how a server is.
_HEALTH_OF_A_THING = {"account", "customer", "client", "system", "service",
                      "server", "device", "asset", "equipment", "machine",
                      "pipeline", "project", "score", "index", "grade",
                      "check", "rating"}

# Below this a combination of quasi-identifiers is treated as
# identifying. k=5 is the conventional floor for releasing data; k<5 is
# where a person becomes findable.
K_ANONYMITY_FLOOR = 5


@dataclass
class ColumnRecord:
    """One row of the data dictionary."""
    name: str
    label: str
    dtype: str
    role: str                 # identifier | measure | dimension | outcome | date
    sensitivity: str          # none | quasi-identifier | pseudonymous |
                              # direct | special
    completeness_pct: float
    distinct: int
    example: str = ""
    note: str = ""


@dataclass
class ReidentificationRisk:
    quasi_identifiers: List[str]
    k_min: int                       # smallest group size
    unique_rows: int                 # rows in a group of one
    unique_pct: float
    below_floor_rows: int            # rows in a group smaller than the floor
    below_floor_pct: float
    verdict: str
    explanation: str
    unit: str = "records"            # what was counted: records | people


@dataclass
class GovernanceRecord:
    source_file: str = ""
    ingested_at: str = ""
    rows: int = 0
    columns: int = 0
    retention_days: Optional[int] = None
    retention: str = ""               # "Until 4 May 2026"
    retention_note: str = ""
    dictionary: List[ColumnRecord] = field(default_factory=list)
    direct_identifiers: List[str] = field(default_factory=list)
    pseudonymous: List[str] = field(default_factory=list)
    quasi_identifiers: List[str] = field(default_factory=list)
    special_category: List[str] = field(default_factory=list)
    reidentification: Optional[ReidentificationRisk] = None
    lineage: List[str] = field(default_factory=list)
    obligations: List[str] = field(default_factory=list)


def _normalised(name) -> str:
    return re.sub(r"[^a-z0-9]+", "_",
                  re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(name)).lower())


def _named(flat: str, phrases) -> bool:
    """Whether the name has one of these in it, as words of its own."""
    said = "_" + flat.strip("_") + "_"
    return any("_{}_".format(p) in said or "_{}s_".format(p) in said
               for p in phrases)


def _sample(series, most: int = 200) -> Optional[pd.Series]:
    """Some of its values as they are written, or None without any."""
    if series is None:
        return None
    try:
        kept = series.dropna().head(most)
        if pd.api.types.is_float_dtype(kept) and (kept % 1 == 0).all():
            kept = kept.astype("int64")
        kept = kept.astype(str).str.strip()
        return kept if len(kept) else None
    except Exception:
        logger.debug("no sample of %r", getattr(series, "name", ""),
                     exc_info=True)
        return None


def _mostly(hits) -> bool:
    return float(hits.mean()) > 0.5


_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[a-z]{2,}$", re.I)
# Deliberately strict. A looser pattern matched "2024-01-01": a date
# stored as text is digits, dashes and the right length, and flagging
# every date column as a phone number would bury the disclosure that
# matters under noise nobody reads.
_PHONE_RE = re.compile(r"^\+?\d[\d\s()-]{7,17}$")
_DATEISH_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}|^\d{1,2}[./-]\d{1,2}[./-]\d{2,4}")
# A given name and a family name: two words or more, and no digit in them.
_NAME_RE = re.compile(r"^[^\W\d_]+(?:[ .'\u2019-]+[^\W\d_]+)+\.?$")


def _looks_like_phone(sample: pd.Series) -> bool:
    """Phone numbers as they are actually written.

    Bare digit runs are deliberately not enough. "2024000012" is a
    ten-digit order number and a plausible phone number, and there is
    nothing in the value to separate them, so detection requires the
    formatting real contact data carries (+, spaces, dashes, parens).
    A phone column stored as bare digits is caught by its header
    instead, which is where that information actually lives.
    """
    candidates = sample[~sample.str.match(_DATEISH_RE, na=False)]
    if candidates.empty:
        return False
    # 8-15 digits is the international range for a subscriber number.
    return _mostly(candidates.str.match(_PHONE_RE, na=False)
                   & candidates.str.count(r"\d").between(8, 15)
                   & candidates.str.contains(r"[+\s()-]", regex=True,
                                             na=False))


def _special(flat: str) -> bool:
    words = flat.split("_")
    if "health" in words and not _HEALTH_OF_A_THING & set(words):
        return True
    if "union" in words and not _named(
            flat, ("trade_union", "union_member", "union_membership")):
        return flat.strip("_") == "union"
    return (_named(flat, SPECIAL_CATEGORY)
            or any(w.startswith(_SPECIAL_STEMS) for w in words if w))


def _direct(flat: str, series, sample) -> bool:
    """Whether the column says who somebody is: by its name, where its
    values can be what the name says, and by its values whatever it is
    called."""
    text = series is None or is_text_dtype(series)
    for number, digits in ISSUED_NUMBERS.items():
        if _named(flat, (number,)):
            return sample is None or _mostly(
                sample.str.count(r"\d") >= digits)
    if _named(flat, EMAIL):
        # "Emails Sent" is a tally.
        return sample is None or (
            text and _mostly(sample.str.contains("@", regex=False)))
    if text and (_named(flat, DIRECT_IDENTIFIERS)
                 or re.search(r"(?:^|_)(?:{})s?_name$".format(
                     "|".join(PEOPLE)), flat)):
        return True
    if series is None or sample is None or not text:
        return False
    # Content beats the header: a column called "reference" full of email
    # addresses is personal data whatever it is named.
    return (_mostly(sample.str.match(_EMAIL_RE, na=False))
            or _looks_like_phone(sample)
            # "Sales Rep" and "Patient" are names where they read like one.
            or (_is_someone(flat) and series.nunique() > 5
                and _mostly(sample.str.match(_NAME_RE, na=False))))


def _is_someone(flat: str) -> bool:
    return flat.strip("_").split("_")[-1].rstrip("s") in PEOPLE


def classify_column(name, series=None) -> str:
    """The sensitivity class of one column, by itself.

    `sensitivities` knows more, seeing the file it stands in.
    """
    flat = _normalised(name)
    sample = _sample(series)
    if _special(flat):
        return "special"
    if _direct(flat, series, sample):
        return "direct"
    if _STANDS_FOR.search(flat.strip("_")) or (
            _is_someone(flat) and series is not None
            and is_text_dtype(series) and series.nunique() > 5):
        return "pseudonymous"
    if _named(flat, ("age",)) and _AGE_OF_A_THING & set(flat.split("_")):
        return "none"
    if _named(flat, ABOUT_A_PERSON + WHERE_AND_WHEN):
        return "quasi-identifier"
    return "none"


def sensitivities(df: pd.DataFrame) -> dict:
    """The class of every column, read as one file.

    A region or a department narrows down a person only where the rows are
    about people. In a ledger or a list of campaigns it is where the money
    went, and "these records are identifiable" was said of cost centres.
    """
    found = {c: classify_column(c, df[c]) for c in df.columns}
    people = any(
        kind in ("special", "direct", "pseudonymous")
        or (kind == "quasi-identifier"
            and _named(_normalised(c), ABOUT_A_PERSON))
        for c, kind in found.items())
    if people:
        return found
    return {c: "none" if kind == "quasi-identifier" else kind
            for c, kind in found.items()}


# Enough by itself to look somebody up, once it is next to a name.
_WHERE_AND_BORN = ("birth", "birthday", "birthdate", "dob", "postcode",
                   "postal_code", "zip", "zipcode", "pincode", "pin_code")


def says_who(df: pd.DataFrame) -> List[str]:
    """The columns a reader has to be told hold personal data."""
    return [str(c) for c, kind in sensitivities(df).items()
            if kind in ("direct", "special")
            or (kind == "quasi-identifier"
                and _named(_normalised(c), _WHERE_AND_BORN))]


def _role_of(name, series, target: Optional[str]) -> str:
    from app.engines.domains.base import is_id_column
    if target is not None and str(name) == str(target):
        return "outcome"
    if series is not None and pd.api.types.is_datetime64_any_dtype(series):
        return "date"
    if is_id_column(name, series):
        return "identifier"
    if series is not None and pd.api.types.is_numeric_dtype(series) \
            and not is_categorical_like(series):
        return "measure"
    return "dimension"


def _example(val) -> str:
    """One value of a column the way its owner would write it: a day came
    out as "2024-01-01 00:00:00" and a yes as "True"."""
    if isinstance(val, pd.Timestamp):
        day = "{} {:%b %Y}".format(val.day, val)
        return day if val == val.normalize() else "{} {:%H:%M}".format(
            day, val)
    if hasattr(val, "item"):
        val = val.item()
    if isinstance(val, float) and val.is_integer():
        val = int(val)
    return (str(val) if isinstance(val, (int, float))
            and not isinstance(val, bool) else _V(val))[:40]


def build_dictionary(df: pd.DataFrame,
                     target: Optional[str] = None) -> List[ColumnRecord]:
    """A row per column: what it is, how complete, and how sensitive.

    The thing a client's data owner asks for and that nobody writes,
    because writing it by hand for forty columns is a day's work that
    goes stale the moment the schema changes.
    """
    records: List[ColumnRecord] = []
    kinds = sensitivities(df)
    n = max(len(df), 1)
    for col in df.columns:
        series = df[col]
        present = int(series.notna().sum())
        example = ""
        try:
            non_null = series.dropna()
            if len(non_null):
                example = _example(non_null.iloc[0])
        except Exception:
            logger.debug("example extraction failed for %r", col,
                         exc_info=True)
        sensitivity = kinds[col]
        # An example value from a personal-data column does not belong in
        # a governance document that will itself be circulated.
        if sensitivity in ("direct", "special", "pseudonymous"):
            example = "(withheld)"
        records.append(ColumnRecord(
            name=str(col), label=_L(col), dtype=str(series.dtype),
            role=_role_of(col, series, target),
            sensitivity=sensitivity,
            completeness_pct=round(present / n * 100, 1),
            distinct=int(series.nunique(dropna=True)),
            example=example,
        ))
    return records


def assess_reidentification(df: pd.DataFrame,
                            quasi: Optional[List[str]] = None,
                            person: Optional[str] = None
                            ) -> Optional[ReidentificationRisk]:
    """How many people this file identifies, once the names are removed.

    Deleting the name column is what most teams mean by anonymising, and
    it is not anonymising. A postcode, a date of birth and a gender pick
    out most individuals in a population; so does department plus job
    title plus tenure in a company of any size. k-anonymity counts how
    many rows share each combination — if the smallest group is one, that
    person is identifiable to anyone holding the same three facts about
    them.

    Where a column says whose each row is, people are counted and not
    rows: five orders by one customer are not a crowd to hide in.
    """
    if quasi is None:
        kinds = sensitivities(df)
        quasi = [c for c in df.columns if kinds[c] == "quasi-identifier"]
        person = person or next(
            (c for c in df.columns if kinds[c] == "pseudonymous"), None)
    quasi = [c for c in quasi if c in df.columns][:6]
    if len(quasi) < 2 or df.empty:
        return None
    try:
        # A continuous quasi-identifier is banded first: exact ages make
        # everyone unique and say nothing about real risk.
        work = pd.DataFrame(index=df.index)
        for col in quasi:
            s = df[col]
            if pd.api.types.is_numeric_dtype(s) and s.nunique() > 20:
                work[col] = pd.qcut(s, q=10, duplicates="drop").astype(str)
            elif pd.api.types.is_datetime64_any_dtype(s):
                work[col] = s.dt.to_period("M").astype(str)
            else:
                work[col] = s.astype(str)

        groups = work.groupby(list(quasi), observed=True, dropna=False)
        whose = (df[person] if person in df.columns
                 and df[person].notna().all() else None)
        unit = "records" if whose is None else "people"
        if whose is None:
            in_group = groups[quasi[0]].transform("size")
        else:
            in_group = whose.groupby(groups.ngroup()).transform("nunique")

        def counted(rows) -> int:
            return int(rows.sum() if whose is None
                       else whose[rows].nunique())

        k_min = int(in_group.min())
        unique_rows = counted(in_group == 1)
        below = counted(in_group < K_ANONYMITY_FLOOR)
        n = len(df) if whose is None else int(whose.nunique())
        unique_pct = round(unique_rows / n * 100, 1)
        below_pct = round(below / n * 100, 1)

        if k_min >= K_ANONYMITY_FLOOR:
            verdict = "Low"
            explanation = (
                "Every combination of {} is shared by at least {} {}, "
                "so no individual is singled out by those fields alone."
                .format(_join(quasi), k_min, unit))
        elif unique_pct >= 20:
            verdict = "High"
            explanation = (
                "{} of {} {} ({}%) are the only ones with their combination "
                "of {}. Anyone who knows those facts about them can pick "
                "them out, whether or not a name column is present. Removing "
                "names does not address this; banding or leaving out the "
                "fields above does."
                .format(_C(unique_rows), _C(n), unit, unique_pct,
                        _join(quasi)))
        else:
            verdict = "Moderate"
            explanation = (
                "{} of {} {} ({}%) share their combination of {} with "
                "fewer than {} others, and {} with none. Someone who holds "
                "the same facts can tell who those are."
                .format(_C(below), _C(n), unit, below_pct, _join(quasi),
                        K_ANONYMITY_FLOOR - 1, _C(unique_rows)))
        return ReidentificationRisk(
            quasi_identifiers=list(quasi), k_min=k_min,
            unique_rows=unique_rows, unique_pct=unique_pct,
            below_floor_rows=below, below_floor_pct=below_pct,
            verdict=verdict, explanation=explanation, unit=unit)
    except Exception:
        logger.warning("re-identification assessment failed", exc_info=True)
        return None


def _join(cols) -> str:
    from app.engines import present
    return present.join_and([_L(c) for c in cols], limit=4)


def build_governance(df: pd.DataFrame, meta=None,
                     cleaning_summary=None,
                     target: Optional[str] = None,
                     retention_days: Optional[int] = None,
                     retention: str = "",
                     retention_note: str = "") -> GovernanceRecord:
    """The whole governance record for one dataset.

    How long the data is kept is for the caller to say: in days, and in
    words where a number of days is not the whole of it.
    """
    record = GovernanceRecord(rows=len(df), columns=df.shape[1])

    if meta is not None:
        record.source_file = str(getattr(meta, "filename", "") or "")
        uploaded = getattr(meta, "uploaded_at", None)
        if uploaded:
            try:
                from datetime import datetime, timezone
                record.ingested_at = datetime.fromtimestamp(
                    float(uploaded), tz=timezone.utc).strftime(
                        "%Y-%m-%d %H:%M UTC")
            except Exception:
                logger.debug("ingest timestamp unreadable", exc_info=True)

    record.dictionary = build_dictionary(df, target=target)
    record.direct_identifiers = [c.name for c in record.dictionary
                                 if c.sensitivity == "direct"]
    record.pseudonymous = [c.name for c in record.dictionary
                           if c.sensitivity == "pseudonymous"]
    record.quasi_identifiers = [c.name for c in record.dictionary
                                if c.sensitivity == "quasi-identifier"]
    record.special_category = [c.name for c in record.dictionary
                               if c.sensitivity == "special"]
    record.reidentification = assess_reidentification(
        df, record.quasi_identifiers,
        person=next(iter(record.pseudonymous), None))

    # Lineage: what happened to the data between the file and this report.
    record.lineage.append(
        "Loaded {} rows and {} columns{}.".format(
            _C(len(df)), df.shape[1],
            " from " + record.source_file if record.source_file else ""))
    done = cleaning_summary if isinstance(cleaning_summary, dict) else {}
    removed = int(done.get("duplicates_removed") or 0)
    if removed:
        record.lineage.append("Removed {} repeated {}.".format(
            _C(removed), plural(removed, "row")))
    filled, where = filled_in(done)
    if filled:
        record.lineage.append(
            "Filled {} missing {}, in {}, with a value typical of the "
            "column. Nothing else was estimated: every figure in the report "
            "is computed from these rows.".format(
                _C(filled), plural(filled, "value"), _join(where)))
    else:
        record.lineage.append(
            "No values were estimated: every figure in the report is "
            "computed from these rows.")

    if retention_days:
        record.retention_days = int(retention_days)
        retention = retention or "{} days".format(int(retention_days))
        retention_note = retention_note or (
            "This dataset is deleted automatically {} days after it was "
            "uploaded.".format(int(retention_days)))
    record.retention, record.retention_note = retention, retention_note

    record.obligations = _obligations(record)
    return record


def _obligations(record: GovernanceRecord) -> List[str]:
    """What the classification actually requires of the holder.

    Stated as the specific consequence, not as a citation. "Contains
    special category data" tells a reader nothing they can act on.
    """
    out: List[str] = []
    if record.special_category:
        out.append(
            "{} {} special category data under GDPR Article 9 (and its "
            "equivalents elsewhere). Processing needs a lawful basis beyond "
            "legitimate interest, and these fields must not be used as a "
            "reporting dimension or a model feature without one."
            .format(_join(record.special_category),
                    "is" if len(record.special_category) == 1 else "are"))
    if record.direct_identifiers:
        out.append(
            "{} {} an individual outright. Remove or hash {} before this "
            "file leaves the analysis environment; nothing in the report "
            "requires {}."
            .format(_join(record.direct_identifiers),
                    "identifies" if len(record.direct_identifiers) == 1
                    else "identify",
                    "it" if len(record.direct_identifiers) == 1 else "them",
                    "it" if len(record.direct_identifiers) == 1 else "them"))
    if record.pseudonymous:
        one = len(record.pseudonymous) == 1
        companies = any(w.rstrip("s") in _OR_A_COMPANY
                        for c in record.pseudonymous
                        for w in _normalised(c).split("_"))
        out.append(
            "{} {} for one person each. Nobody is named, but whoever holds "
            "the list behind {} can say who they are, so this is personal "
            "data still. Remove {} or replace {} with codes made for the "
            "purpose before the file is passed on.{}"
            .format(_join(record.pseudonymous), "stands" if one else "stand",
                    *(["it"] * 3 if one else ["them"] * 3),
                    " Where these are companies and not people, that does "
                    "not apply." if companies else ""))
    risk = record.reidentification
    if risk is not None and risk.verdict in ("High", "Moderate"):
        out.append(
            "Removing the name columns would not anonymise this file: "
            + risk.explanation)
    if not out:
        # What was looked for, and not more than that: the client signs
        # for what leaves the building.
        out.append(
            "No column was recognised as naming a person or standing for "
            "one{}. On that test this dataset can be shared as it stands; "
            "whoever owns it should confirm that nothing in it is "
            "confidential for another reason.".format(
                "" if risk is None else ", and every combination of {} is "
                "shared by at least {} {}".format(
                    _join(risk.quasi_identifiers), _C(risk.k_min),
                    risk.unit)))
    return out
