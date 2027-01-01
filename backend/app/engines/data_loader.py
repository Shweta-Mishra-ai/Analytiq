"""
engines/data_loader.py — from an uploaded file to a table.

CSV and its relatives (tabs, semicolons, pipes; UTF-8, UTF-16 and Windows
encodings), Excel with one or several sheets, and JSON, up to MAX_FILE_MB.
Which part of a sheet is its table is decided in sheet_layout.py, what its
dates mean in date_reading.py. Always returns a LoadResult: the table and a
sentence for whatever was left out, turned or read differently, or an error
in words for the person who uploaded the file.
"""
import io
import json
import logging
import re
import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, List

logger = logging.getLogger(__name__)


from app.engines import sheet_layout as layout
from app.engines.date_reading import from_eight_digits, read_dates
from app.config import config
from app.services.dtypes import text_columns
from app.services.text import IN_JSON, cleaned, decode, marked_encoding
from app.services.wording import agree, count


@dataclass
class LoadResult:
    df:             Optional[pd.DataFrame]
    success:        bool
    error:          Optional[str]  = None
    file_size_mb:   float          = 0.0
    sheet_names:    List[str]      = field(default_factory=list)
    row_count:      int            = 0
    col_count:      int            = 0
    filename:       str            = ""
    warnings:       List[str]      = field(default_factory=list)


def load_file(uploaded_file, sheet_name=0) -> LoadResult:
    """
    Load any CSV/Excel/JSON — dirty or clean.
    Never crops data. Returns full dataset with warnings. The caller has
    checked the file's size against the limit it is under.
    """
    warnings_list = []

    try:
        size_mb = uploaded_file.size / (1024 * 1024)
        fname  = uploaded_file.name.lower()
        sheets = []
        df     = None
        texts  = []                       # what the sheet calls itself: its title, its name
        merged = set

        # ── Read by type ───────────────────────────────────
        # Tab-separated and plain-text exports go through the same reader,
        # which finds the separator (comma, semicolon, tab or bar) itself.
        if fname.endswith((".csv", ".tsv", ".txt")):
            df = _load_csv(uploaded_file, warnings_list, texts)

        elif fname.endswith((".xlsx", ".xls")):
            df, sheets = _load_excel(uploaded_file, sheet_name, warnings_list, texts)
            merged = lambda: _merged_labels(uploaded_file, sheet_name)        # noqa: E731

        elif fname.endswith(".json"):
            df = _load_json(uploaded_file, warnings_list)

        else:
            return LoadResult(df=None, success=False,
                error="Unsupported format. Upload CSV, TSV, Excel (.xlsx/.xls), or JSON.")

        if df is None or len(df) == 0:
            return LoadResult(df=None, success=False,
                error="File is empty or could not be parsed.")

        # ── The table in the sheet ─────────────────────────
        a_sheet = not fname.endswith(".json")
        if a_sheet:
            df = layout.without_empty(df, warnings_list)

        # ── Clean column names ─────────────────────────────
        df, col_warnings = _clean_columns(df)
        warnings_list.extend(col_warnings)

        # ── Basic sanitization (keep original data) ────────
        df = _sanitize(df, warnings_list)

        # ── Totals, labels given once, a column a month ────
        as_read = df
        df, totals = layout.without_totals(df, warnings_list)
        if a_sheet:
            df = layout.labels_filled(df, warnings_list, totals, merged)
            stem = re.sub(r"\.\w+$", "", uploaded_file.name)
            df = layout.periods_as_rows(df, warnings_list, texts + [stem], totals, config.max_rows)
        if df is not as_read:
            # A "Total" in the column of dates had left them all as text.
            df = _sanitize(df, [])

        return LoadResult(
            df=df, success=True,
            file_size_mb=round(size_mb, 2),
            sheet_names=[str(s) for s in sheets],
            row_count=len(df),
            col_count=len(df.columns),
            filename=uploaded_file.name,
            warnings=warnings_list,
        )

    except Exception as e:
        return LoadResult(df=None, success=False,
            error="Failed to load file: {}".format(str(e)))


# ══════════════════════════════════════════════════════════
#  CSV LOADER — handles encoding, separators, dirty headers
# ══════════════════════════════════════════════════════════

def _not_utf8(encoding: str) -> str:
    return ("File is not UTF-8; read as {} — check that accented "
            "characters look right.".format(encoding))


def _load_csv(f, warnings: list, texts: Optional[list] = None) -> Optional[pd.DataFrame]:
    """Load CSV — tries multiple encodings and separators.

    Encodings are tried strictly. With `encoding_errors="replace"` UTF-8
    never fails, so the later encodings were never reached and a Windows
    export (cp1252) loaded with every accented character replaced by "�" —
    "café" became "caf�" — and no warning. Strict decoding moves on to the
    next encoding instead; latin-1 is last because it accepts any bytes.

    Lines with the wrong number of fields are skipped by the parser, which
    reports them only as a Python warning on the server's stderr. They are
    counted here and reported to the user, because a row that silently
    vanishes changes every total computed from the file.
    """
    import warnings as _warnings

    encodings  = ["utf-8", "cp1252", "latin-1"]
    separators = [",", ";", "\t", "|"]

    # A fresh buffer per attempt: after a failed read pandas leaves its
    # UTF-8 text wrapper on a reused handle, so every retry decoded as UTF-8
    # whatever encoding it was given.
    f.seek(0)
    raw = f.read()
    if marked_encoding(raw) in ("utf-16", "utf-32"):
        # Excel's "Unicode Text", the usual way to export Hindi from it.
        # Read as anything else it loads as other characters, not as an error.
        raw = decode(raw)[0].encode("utf-8", "replace")

    def _read(**kw):
        with _warnings.catch_warnings(record=True) as caught:
            _warnings.simplefilter("always", pd.errors.ParserWarning)
            df = pd.read_csv(io.BytesIO(raw), **{"low_memory": False, "on_bad_lines": "warn", **kw})
        skipped = sum(str(w.message).count("Skipping line") for w in caught
                      if issubclass(w.category, pd.errors.ParserWarning))
        return df, skipped

    for enc in encodings:
        # Whole lines from the top, to see where the table begins.
        top = raw[:200_000].decode(enc, "replace")
        top = top[:top.rfind("\n") + 1] if len(raw) > 200_000 else top
        for sep in separators:
            start = layout.csv_start(top.lstrip("\ufeff"), sep)
            how = dict(encoding=enc, sep=sep)
            if start:
                how.update(header=None, names=list(range(len(start.names))), skiprows=start.lines)
            try:
                df, skipped = _read(**how)
            except UnicodeDecodeError:
                break      # this encoding is wrong whatever the separator
            except Exception:
                logger.debug("_load_csv: suppressed exception", exc_info=True)
                continue
            if df.shape[1] >= 2:  # at least 2 columns = real CSV
                df = _restore_leading_zeros(df, _read, how, warnings, start and start.names)
                if start:
                    df.columns = [n or "Unnamed: {}".format(i) for i, n in enumerate(start.names)]
                    if start.title and texts is not None:
                        texts.extend(start.title)
                    if start.row > 1:
                        warnings.append(layout.title_note(start.row, start.title))
                if enc != "utf-8":
                    warnings.append(_not_utf8(enc))
                if sep != ",":
                    warnings.append("Separator detected: '{}'".format(sep))
                if skipped:
                    warnings.append(
                        "{} had the wrong number of fields and {} skipped — {} not "
                        "in the dataset.".format(
                            count(skipped, "line"),
                            agree(skipped, "was", "were"),
                            agree(skipped, "that row is", "those rows are")))
                return df

    # Last resort — a single-column file
    for enc in encodings:
        try:
            df, skipped = _read(encoding=enc)
        except UnicodeDecodeError:
            continue
        if skipped:
            warnings.append(
                "{} had the wrong number of fields and {} skipped — {} not "
                "in the dataset.".format(
                    count(skipped, "line"),
                    agree(skipped, "was", "were"),
                    agree(skipped, "that row is", "those rows are")))
        return df
    return None


def _restore_leading_zeros(df: pd.DataFrame, read, how: dict, warnings: list,
                           names: Optional[list] = None) -> pd.DataFrame:
    """Keep codes such as 02134 or 000123 as written.

    The parser reads them as integers, so postcode 02134 became 2134 and
    account 000123 became 123 — a different value, and one that no longer
    joins to the system it came from. Integer columns are read again as
    text, and any column with a zero-padded value keeps its text form.
    """
    int_cols = [c for c in df.columns if pd.api.types.is_integer_dtype(df[c])]
    if not int_cols:
        return df
    try:
        as_text, _skipped = read(**how, dtype=str, usecols=int_cols, keep_default_na=False)
    except Exception:
        logger.debug("_restore_leading_zeros: re-read failed", exc_info=True)
        return df
    if len(as_text) != len(df):
        return df
    kept = []
    for c in int_cols:
        if as_text[c].str.match(r"^\s*[+-]?0\d").any():
            df[c] = as_text[c].str.strip().values
            kept.append(str(names[c] if names else c))
    if kept:
        warnings.append("Kept leading zeros in {} — read as codes, not numbers.".format(
            ", ".join("'{}'".format(c) for c in kept)))
    return df


# ══════════════════════════════════════════════════════════
#  EXCEL LOADER
# ══════════════════════════════════════════════════════════

def _merged_labels(f, sheet_name) -> set:
    """What stands in the cells merged over several rows; nothing for a file
    whose size makes reading it a second time slow."""
    if f.size > 5 * 1024 * 1024 or not f.name.lower().endswith(".xlsx"):
        return set()
    try:
        from openpyxl import load_workbook
        f.seek(0)
        book = load_workbook(f)
        names = book.sheetnames
        ws = book[sheet_name if sheet_name in names else
                  names[sheet_name if isinstance(sheet_name, int) and sheet_name < len(names) else 0]]
        return {str(ws.cell(m.min_row, m.min_col).value).strip()
                for m in ws.merged_cells.ranges if m.max_row > m.min_row}
    except Exception:
        logger.warning("reading the merged cells failed", exc_info=True)
        return set()


def _load_excel(f, sheet_name, warnings: list, texts: Optional[list] = None):
    """Load Excel — returns (df, sheet_names)."""
    try:
        xl     = pd.ExcelFile(f)
        sheets = xl.sheet_names

        # Validate sheet_name
        if isinstance(sheet_name, str) and sheet_name not in sheets:
            sheet_name = 0
        elif isinstance(sheet_name, int) and sheet_name >= len(sheets):
            sheet_name = 0

        df = xl.parse(sheet_name, na_values=["", "NA", "N/A", "null",
                                               "NULL", "None", "none", "#N/A"])
        df, title = layout.excel_table(df, warnings)
        if texts is not None:
            name = str(sheets[sheet_name] if isinstance(sheet_name, int) else sheet_name)
            texts.extend(title + [name])
        return df, sheets
    except Exception as e:
        raise Exception("Excel read error: {}".format(str(e)))


# ══════════════════════════════════════════════════════════
#  JSON LOADER
# ══════════════════════════════════════════════════════════

def _load_json(f, warnings: list) -> Optional[pd.DataFrame]:
    """Load JSON — records, lists, nested objects, columns, or one object
    per line (as logs and exports from databases often are)."""
    f.seek(0)
    raw = f.read()
    text, encoding = decode(raw)
    if encoding not in ("utf-8", "utf-8-sig"):
        warnings.append(_not_utf8(encoding))
    try:
        data = json.loads(text)
    except ValueError as whole:
        try:
            data = [json.loads(line) for line in text.splitlines() if line.strip()]
        except ValueError:
            raise ValueError("it is not valid JSON ({}).".format(whole)) from None
    if IN_JSON.search(raw):
        # Half of an emoji, or a NUL: nothing could be saved or shown.
        data = cleaned(data)

    if isinstance(data, list):
        if data and all(isinstance(r, dict) for r in data):
            # Nested objects become dotted columns (user.name) instead
            # of a column of dicts, which no analysis can use.
            df = pd.json_normalize(data)
        else:
            df = pd.DataFrame(data)
    elif isinstance(data, dict):
        df = _json_object(data, warnings)
    else:
        raise ValueError("it holds a single value, not a table.")
    return _stringify_containers(df, warnings)


def _json_object(data: dict, warnings: list) -> pd.DataFrame:
    """The table in a JSON object, which can be laid out in several ways."""
    lists = {k: v for k, v in data.items()
             if isinstance(v, list) and v and all(isinstance(r, dict) for r in v)}
    if lists:
        # {"status": "ok", "orders": [{…}, {…}]}, as web services answer.
        name = max(lists, key=lambda k: len(lists[k]))
        others = ["'{}'".format(k) for k in lists if k != name]
        warnings.append("Read the list '{}' in this file{}.".format(
            name, "; {} not included".format(", ".join(others)) if others else ""))
        return pd.json_normalize(lists[name])
    if any(isinstance(v, list) for v in data.values()):
        return pd.DataFrame(data)                    # {"region": […], "sales": […]}
    rows = list(data.values())
    if len(rows) > 1 and all(isinstance(r, dict) and r and r.keys() == rows[0].keys()
                             for r in rows):
        if all(k.isdigit() for k in rows[0]):
            # {"region": {"0": …, "1": …}, …}, as pandas writes a table.
            return pd.read_json(io.StringIO(json.dumps(data)))
        # {"INV-1": {"amount": …}, "INV-2": {"amount": …}}: a name for each row.
        return pd.DataFrame.from_dict(data, orient="index").rename_axis("key").reset_index()
    return pd.json_normalize(data)                   # one record


def _stringify_containers(df: pd.DataFrame, warnings: list) -> pd.DataFrame:
    """Turn list/dict cells into JSON text.

    They are unhashable, so value counts, grouping and deduplication all
    raise on a column holding them.
    """
    converted = []
    for col in df.columns:
        s = df[col]
        if not (pd.api.types.is_object_dtype(s)):
            continue
        is_container = s.map(lambda v: isinstance(v, (list, dict)))
        if is_container.any():
            df[col] = s.map(lambda v: json.dumps(v, default=str)
                            if isinstance(v, (list, dict)) else v)
            converted.append(str(col))
    if converted:
        warnings.append(
            "Nested values in {} were kept as JSON text.".format(
                ", ".join("'{}'".format(c) for c in converted[:5])
                + (" and {} more".format(len(converted) - 5) if len(converted) > 5 else "")))
    return df


# ══════════════════════════════════════════════════════════
#  COLUMN CLEANING
# ══════════════════════════════════════════════════════════

def _clean_columns(df: pd.DataFrame):
    """
    Clean column names — strip whitespace, remove blank names.
    Does NOT rename or modify column values.
    """
    warnings = []
    original = list(df.columns)

    # Strip whitespace from column names
    # A date in the head of a column is "2023-01-01", not "… 00:00:00".
    df.columns = [str(c).strip() if isinstance(c, (str, int)) else layout.written(c) or str(c)
                  for c in df.columns]

    # Find blank/unnamed columns
    blank_cols = [c for c in df.columns
                  if not c or c.startswith("Unnamed:") or c.strip() == ""]
    if blank_cols:
        warnings.append(
            "{} {} blank, unnamed, or whitespace-padded {} — {} will be "
            "cleaned.".format(count(len(blank_cols), "column"),
                              agree(len(blank_cols), "has a", "have"),
                              agree(len(blank_cols), "name", "names"),
                              agree(len(blank_cols), "it", "they")))
        # Rename blank columns
        new_cols = list(df.columns)
        counter  = 1
        for i, c in enumerate(new_cols):
            if not c or c.startswith("Unnamed:") or c.strip() == "":
                new_cols[i] = "Column_{}".format(counter)
                counter += 1
        df.columns = new_cols

    # Stripping ("a" and "a ") and the blank-name renames above can both
    # produce two columns with one name; pandas then returns a frame where
    # every caller expects a column, and analysis fails far from the cause.
    names, seen, renamed = list(df.columns), {}, []
    taken = set(names)
    for i, c in enumerate(names):
        if c in seen:
            k = seen[c]
            while "{}_{}".format(c, k) in taken:
                k += 1
            new = "{}_{}".format(c, k)
            seen[c] = k + 1
            taken.add(new)
            renamed.append((c, new))
            names[i] = new
        else:
            seen[c] = 2
    if renamed:
        df.columns = names
        warnings.append(
            "Duplicate column names were made unique: {}.".format(
                ", ".join("'{}' → '{}'".format(a, b) for a, b in renamed[:5])))

    return df, warnings


# ══════════════════════════════════════════════════════════
#  SANITIZATION — keep original data, just make it safe
# ══════════════════════════════════════════════════════════

def _sanitize(df: pd.DataFrame, warnings: list) -> pd.DataFrame:
    """
    Safe sanitization — never drops user data.
    Only: replace inf values, improve dtypes where safe.
    """
    # Replace inf/-inf with NaN in numeric columns
    try:
        num_cols = df.select_dtypes(include="number").columns
        if len(num_cols) > 0:
            inf_count = np.isinf(df[num_cols].values).sum()
            if inf_count > 0:
                df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan)
                warnings.append(
                    "{:,} infinite values replaced with blank.".format(int(inf_count)))
    except Exception:
        logger.warning("_sanitize: suppressed exception", exc_info=True)

    # Try to improve dtypes for object columns (safe — won't break values)
    df = _smart_dtype_inference(df, warnings)
    try:
        _codes_as_labels(df)
    except Exception:
        logger.warning("_codes_as_labels: suppressed exception", exc_info=True)

    return df


def _name_words(col) -> set:
    """The words of a column name: "paidDate" and "paid_date" -> {paid, date}.

    Keyword checks used to be substring tests, so "id" matched paid_date,
    valid_until and holiday, and those columns were never converted at all.
    """
    from app.services.columns import words
    return set(words(col))


_SKIP_WORDS = {"id", "ids", "uuid", "guid", "name", "code", "sku", "url", "link",
               "image", "description", "address", "email", "phone", "zip",
               "postcode", "postal"}
_DATE_WORDS = {"date", "time", "created", "updated", "timestamp", "datetime",
               "day", "month", "period", "dob", "at", "on", "when", "dt"}

# Shapes that are dates and nothing else. A column is recognised as dates
# by content when nearly all its values have one of these shapes, whatever
# the column is called — "day" or "period" holding 2024-01-31 used to stay
# text. Bare numbers ("20240131", "2024") and codes are deliberately not
# here: they are too often something else.
_DATE_SHAPES = re.compile(
    r"^\s*(?:"
    r"\d{4}-\d{1,2}-\d{1,2}(?:[ T]\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?"
    r"|\d{4}/\d{1,2}/\d{1,2}"
    r"|\d{1,2}[/.-]\d{1,2}[/.-]\d{4}(?:\s+\d{1,2}:\d{2}(?::\d{2})?)?"
    r"|\d{1,2}/\d{1,2}/\d{2}(?:\s+\d{1,2}:\d{2}(?::\d{2})?)?"
    r"|\d{1,2}[ -](?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*[ -,]+\d{4}"
    r"|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.? \d{1,2},? \d{4}"
    r")\s*$", re.IGNORECASE)


def _looks_like_dates(s: pd.Series) -> bool:
    values = s.dropna().astype(str)
    values = values[values.str.strip() != ""]
    if len(values) < 3:
        return False
    sample = values.sample(min(len(values), 2000), random_state=0)
    return sample.str.match(_DATE_SHAPES).mean() >= 0.95


def _smart_dtype_inference(df: pd.DataFrame, warnings: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Carefully improve dtypes; `warnings` takes what the user should check.
    Only converts when >80% of values successfully convert — and even
    then, a cell that fails to convert keeps its ORIGINAL value rather
    than being silently destroyed into a blank. A "Revenue" column that's
    90% numbers and one "Pending" stays a column with numbers and the
    word "Pending" in it, not numbers and a hole where "Pending" was.
    NEVER converts columns that look like IDs or product names.
    """
    for col in text_columns(df):
        words = _name_words(col)

        # Skip ID-like columns
        if words & _SKIP_WORDS:
            continue

        # Zero-padded numbers are codes (see _restore_leading_zeros); turning
        # them into numbers changes them. Only all-digit values count — a
        # date like 01/02/2024 also starts with a zero.
        zero_padded = df[col].astype(str).str.match(r"^\s*[+-]?0\d+\s*$").any()

        # Try numeric: plain numbers first, then numbers written with a
        # currency sign, thousands separators or a % sign ("₹1,23,456",
        # "$1,200", "22%"), which to_numeric rejects and which then stayed
        # text — left out of every chart, statistic and model.
        try:
            # Shares of the filled cells: counted over all rows, a money
            # column that was a third empty never reached 80% and stayed
            # text however clean its amounts were.
            filled = df[col].notna() & (df[col].astype(str).str.strip() != "")
            n_filled = max(int(filled.sum()), 1)
            converted = pd.to_numeric(df[col], errors="coerce")
            if converted.notna().sum() / n_filled <= 0.80:
                converted = decorated_numbers(df[col])
            success_rate = converted.notna().sum() / n_filled if n_filled >= 5 else 0.0
            # The values that did not convert say what the column is. When
            # they are codes — a letter prefix and digits, as in "C489449"
            # among invoice numbers 489434, 489435 — the column is an
            # identifier, and converting it left a mix of floats and text
            # ("489434.0" beside "C489449") that matched nothing upstream.
            failed = df[col][converted.isna() & df[col].notna()]
            coded = (len(failed) > 0 and float(failed.astype(str).str.strip()
                     .str.fullmatch(r"[A-Za-z]{1,3}[-/]?\d+").mean()) > 0.9)
            if success_rate > 0.80 and not zero_padded and not coded:
                # Words that are not numbers ("Pending") are kept beside the
                # numbers; with none, the column is numbers. Keeping the
                # blanks as they came left "$1,234" with a few empty cells
                # as text, and its money out of every analysis.
                df[col] = converted if failed.empty else converted.where(converted.notna(), df[col])
                continue
        except Exception:
            logger.warning("_smart_dtype_inference: suppressed exception", exc_info=True)

        # Try datetime: a date-like name, or values that are unmistakably dates.
        named = bool(words & _DATE_WORDS)
        if named or _looks_like_dates(df[col]):
            try:
                converted, order = read_dates(df[col])
                filled = int((df[col].notna()
                              & (df[col].astype(str).str.strip() != "")).sum())
                # By name, 70% of the filled cells; by content, 95% — the
                # shape test already vouched for the rest. Blank cells are
                # not failed dates: counted as such, a date column a third
                # empty stayed text.
                ok = filled >= 3 and (converted.notna().sum() / filled > 0.70 if named
                                      else converted.notna().sum() >= 0.95 * filled)
                if ok:
                    unparsed = df[col][converted.isna() & df[col].notna()]
                    unparsed = unparsed[unparsed.astype(str).str.strip() != ""]
                    if order and warnings is not None:
                        i = converted.first_valid_index()
                        warnings.append(
                            "The dates in '{}' can be read with the day or the month first, and nothing in "
                            "the file says which: '{}' was read as {} {:%b %Y}, with the day first.".format(
                                col, str(df[col][i]).strip(), converted[i].day, converted[i]))
                    df[col] = (converted if unparsed.empty
                               else converted.where(converted.notna(), df[col]))
            except Exception:
                logger.warning("_smart_dtype_inference: suppressed exception", exc_info=True)

    # 20240401, as SAP and many banks write a date.
    for col in df.columns:
        name = _name_words(col)
        if name & {"date", "dt", "dob"} and not name & _SKIP_WORDS and not (
                pd.api.types.is_datetime64_any_dtype(df[col]) or pd.api.types.is_bool_dtype(df[col])):
            try:
                converted = from_eight_digits(df[col])
                if converted is not None:
                    df[col] = converted
            except Exception:
                logger.warning("_smart_dtype_inference: suppressed exception", exc_info=True)

    return df


def _codes_as_labels(df: pd.DataFrame) -> None:
    """Shop 7 and department 3 are names. As numbers they were left out of
    every comparison, or averaged; as text the file can be compared by them."""
    from app.engines.domains.base import is_id_column, names_groups
    from app.services.column_roles import as_labels
    for col in df.columns:
        s = df[col]
        if (pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
                and is_id_column(col, s) and names_groups(s)):
            df[col] = as_labels(s)


def decorated_numbers(s: pd.Series) -> pd.Series:
    """Numbers written for people — "₹1,23,456", "$ 1,200.50", "22%",
    "(500)", "1.234,56" — as numbers; anything else as missing. A % sign
    is dropped and the number kept as written (22% is 22)."""
    from app.services.table_extractor import _uses_comma_decimal
    raw = (s.astype(str).str.strip()
           .str.replace(r"^[\$₹€£¥]\s*|\s*[\$₹€£¥]$", "", regex=True)
           .str.replace(r"^(?:Rs\.?|INR|USD|EUR|GBP)\s*", "", regex=True)
           .str.replace(r"\s*%$", "", regex=True))
    if _uses_comma_decimal(raw):
        raw = raw.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    else:
        raw = raw.str.replace(",", "", regex=False)
    raw = raw.str.replace(r"(?<=\d)\s+(?=\d{3}\b)", "", regex=True)
    neg = raw.str.match(r"^\(.+\)$", na=False)
    raw = raw.where(~neg, "-" + raw.str.strip("()"))
    out = pd.to_numeric(raw, errors="coerce")
    return out.where(s.notna())
