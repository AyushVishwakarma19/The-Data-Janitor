"""Dataset reading, smart ingestion, profiling, sentinel/pattern detection, and quality scoring."""

from __future__ import annotations

import csv
import io
import math
import re
from collections import Counter
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import charset_normalizer
import ftfy
import janitor
import numpy as np
import openpyxl
import pandas as pd
import phonenumbers
import pycountry
from email_validator import EmailNotValidError, validate_email
from word2number import w2n

from .models import ColumnProfile, DatasetProfile, QualityMetrics

SPREADSHEET_ERROR_TOKENS = {
    "#ref!",
    "#div/0!",
    "#value!",
    "#name?",
    "#n/a",
    "#num!",
    "#null!",
    "err:",
}
_PANDAS_SAFE_NA_VALUES: List[str] = [
    "",
    "#N/A",
    "#N/A N/A",
    "#NA",
    "-1.#IND",
    "-1.#QNAN",
    "-NaN",
    "-nan",
    "1.#IND",
    "1.#QNAN",
    "<NA>",
    "N/A",
    "NA",
    "NULL",
    "NaN",
    "n/a",
    "nan",
    "null",
]
CORE_MISSING_TOKENS = {
    "",
    "na",
    "n/a",
    "n.a.",
    "null",
    "none",
    "nil",
    "nan",
    "?",
    "-",
    "--",
    "tbd",
} | SPREADSHEET_ERROR_TOKENS
EXPLICIT_NON_NONE_MISSING_TOKENS = CORE_MISSING_TOKENS - {"none"}
AMBIGUOUS_WORD_MISSING_TOKENS = {"missing", "unknown"}
MISSING_TOKENS = CORE_MISSING_TOKENS | AMBIGUOUS_WORD_MISSING_TOKENS


def is_core_missing_token(val_low: str) -> bool:
    """Return True when a lowercased trimmed token represents a core missing value or spreadsheet formula error."""
    return val_low in CORE_MISSING_TOKENS or val_low.startswith("err:")


def is_missing_token(val_low: str, token_set: set) -> bool:
    """Return True if val_low matches the supplied missing-token set or spreadsheet Err: prefix."""
    return val_low in token_set or val_low.startswith("err:")

NUMERIC_SENTINELS = {-999, -9999, -99999, 999999, 9999999}
STRING_NUMERIC_SENTINELS = {"-999", "-9999", "-99999", "999999", "9999999", "-999.0", "-9999.0", "999999.0"}
DATE_SENTINELS = {"0000-00-00", "00/00/0000", "9999-12-31", "1900-01-00"}


def _is_high_cardinality_text(str_vals: List[str]) -> bool:
    """Return True when non-null values look like free-text titles/names rather than coded categories."""
    if len(str_vals) < 20:
        return False
    uniq = len(set(str_vals))
    return uniq >= 20 and (uniq / len(str_vals)) > 0.35


def should_preserve_semantic_none(
    series: pd.Series,
    inferred_type: Optional[str] = None,
    *,
    require_explicit_missing: bool = True,
) -> bool:
    """Return True when 'None'/'NONE' in a text/category column is a deliberate category rather than null."""
    if len(series) == 0:
        return False
    if (
        pd.api.types.is_numeric_dtype(series)
        or pd.api.types.is_bool_dtype(series)
        or pd.api.types.is_datetime64_any_dtype(series)
    ):
        return False
    if inferred_type is not None and inferred_type not in {"text", "category"}:
        return False

    is_na = series.isna()
    non_na_strs = [str(v).strip() for v in series[~is_na].tolist()]
    if not non_na_strs:
        return False

    if require_explicit_missing:
        has_explicit_missing = bool(is_na.any()) or any(
            (sv.lower() in EXPLICIT_NON_NONE_MISSING_TOKENS) or sv.lower().startswith("err:")
            for sv in non_na_strs
        )
        if not has_explicit_missing:
            return False

    none_vals = [sv for sv in non_na_strs if sv.lower() == "none"]
    if not none_vals or (len(none_vals) / len(series)) < 0.05:
        return False

    unique_none = set(none_vals)
    if len(unique_none) != 1:
        return False
    tok = next(iter(unique_none))
    if tok in {"None", "NONE"}:
        return True

    other_non_missing = [
        sv
        for sv in non_na_strs
        if sv.lower() != "none" and not is_core_missing_token(sv.lower())
    ]
    return bool(other_non_missing) and all(sv == sv.lower() for sv in other_non_missing)


def _missing_tokens_for_column(
    inferred_type: str, str_vals: List[str], *, preserve_none: bool = False
) -> set:
    if inferred_type == "text" and _is_high_cardinality_text(str_vals):
        base = set(CORE_MISSING_TOKENS)
    else:
        base = set(MISSING_TOKENS)
    if preserve_none:
        base.discard("none")
    return base


ID_NAME_PATTERN = re.compile(
    r"(^id$|_id$|^uuid$|^guid$|^sku$|^code$|zip|postal|pin_?code|ssn|iban|account_no|account_number|invoice_no|order_no|tracking|passport|license_no|emp_no|member_no|ref_no|serial_no|barcode|\bean\b|\bupc\b|\basin\b|\bisbn\b)",
    re.IGNORECASE,
)
PHONE_NAME_PATTERN = re.compile(r"(phone|mobile|tel|telephone|cell|contact_no|whatsapp)", re.IGNORECASE)
COUNTRY_NAME_PATTERN = re.compile(r"(country|nation|country_code|iso_country)", re.IGNORECASE)
# Voice mail and VMail fields describe a service, not email addresses.
EMAIL_NAME_PATTERN = re.compile(r"(?<!\bv)(?<!\bvoice)mail", re.IGNORECASE)
ADDRESS_NAME_PATTERN = re.compile(
    r"(?:^|[\s_-])(?:street|address|addr|mailing_addr|home_address|billing_address|shipping_address)(?:$|[\s_-])",
    re.IGNORECASE,
)
PERSON_NAME_PATTERN = re.compile(
    r"^(?:name|first[\s_-]?name|last[\s_-]?name|middle[\s_-]?name|full[\s_-]?name|(?:employee|emp|staff|person|member|candidate|applicant|customer|client|contact)[\s_-]+name)$",
    re.IGNORECASE,
)
DATE_NAME_PATTERN = re.compile(
    r"(?:^|[\s_-])(?:date|dt|dob|joining|joined|hired|birth|created|timestamp)(?:$|[\s_-])|(?:_at|_date)$",
    re.IGNORECASE,
)
FREE_TEXT_NAME_PATTERN = re.compile(
    r"(?:^|[\s_-])(?:note|notes|comment|comments|description|desc|remark|remarks|summary|bio|feedback|review_text|message|details)(?:$|[\s_-])",
    re.IGNORECASE,
)
COMPOSITE_MEASUREMENT_PATTERN = re.compile(
    r"^\s*\d{1,4}(?:\.\d+)?\s*(?:/|x|×)\s*\d{1,4}(?:\.\d+)?(?:\s*[a-zA-Z%°]+)?\s*$"
)

CURRENCY_SYMBOLS = ("$", "€", "£", "¥", "₹")
CURRENCY_CODES = ("USD", "EUR", "GBP", "INR", "JPY", "CAD", "AUD", "CHF")
_CURRENCY_CODE_RE = re.compile(r"(?<![A-Za-z])(?:USD|EUR|GBP|INR|JPY|CAD|AUD|CHF)(?![A-Za-z])", re.IGNORECASE)
_OPTIONAL_CURR_PREFIX = r"(?:[\$\€\£\¥\₹]\s*|(?:USD|EUR|GBP|INR|JPY|CAD|AUD|CHF)\s+)?"
_OPTIONAL_CURR_SUFFIX = r"(?:\s*(?:USD|EUR|GBP|INR|JPY|CAD|AUD|CHF|%))?"
CURRENCY_NUM_PATTERN = re.compile(
    rf"^\s*{_OPTIONAL_CURR_PREFIX}\(?\s*-?\s*{_OPTIONAL_CURR_PREFIX}-?(?:\d{{1,3}}(?:,\d{{3}})*(?:\.\d+)?|\d+(?:\.\d+)?)\s*{_OPTIONAL_CURR_SUFFIX}\s*\)?\s*$",
    re.IGNORECASE,
)
COMPACT_CURRENCY_PATTERN = re.compile(
    rf"^\s*{_OPTIONAL_CURR_PREFIX}-?\s*{_OPTIONAL_CURR_PREFIX}-?\d+(?:,\d{{3}})*(?:\.\d+)?\s*[KMBkmb]\s*(?:USD|EUR|GBP|INR|JPY|CAD|AUD|CHF)?\s*$",
    re.IGNORECASE,
)
UUID_PATTERN = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.IGNORECASE)
YEAR_RANGE_PATTERN = re.compile(
    r"^\s*\(?\s*(?:18|19|20)\d{2}(?:\s*[–\-]\s*(?:(?:18|19|20)\d{2})?)?\s*\)?\s*$"
)
DOMAIN_PLACEHOLDER_PATTERN = re.compile(
    r"^(?:add a plot|no plot|not available|no info|no data|no description|none available|to be announced|tba|coming soon|unrated|see full summary)$",
    re.IGNORECASE,
)
BOOL_TOKENS = {
    "true": True, "yes": True, "y": True, "t": True, "1": True, "1.0": True,
    "false": False, "no": False, "n": False, "f": False, "0": False, "0.0": False,
}


def normalize_boolean_token(value: Any) -> str:
    """Ignore terminal punctuation only when matching a boolean token."""
    return str(value).strip().rstrip(".;,!").rstrip().lower()


DATE_HINT_PATTERN = re.compile(
    r"^(?:"
    r"\d{4}[-/.]\d{1,2}[-/.]\d{1,2}"
    r"|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}"
    r"|[A-Za-z]{3,9}\.?\s+\d{1,2}(?:st|nd|rd|th)?(?:,|\s)+\d{2,4}"
    r"|\d{1,2}(?:st|nd|rd|th)?[\s\-/.]+[A-Za-z]{3,9}\.?[\s,\-/.]+\d{2,4}"
    r")(?:[T\s]\d{1,2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:?\d{2})?)?$"
)
NUMERIC_DATE_PARTS_RE = re.compile(
    r"^\s*(\d{1,2})([-/.])(\d{1,2})\2(\d{2,4})(?:\s+\d{1,2}:\d{2}(?::\d{2})?)?\s*$"
)


def infer_column_date_order(series: pd.Series) -> Optional[str]:
    """Infer 'DMY' vs 'MDY' at the column level from unambiguous XX/YY/YYYY numeric dates."""
    dmy_evidence = 0
    mdy_evidence = 0
    for val in series.dropna().head(2000):
        if isinstance(val, (datetime, date, pd.Timestamp)):
            continue
        m = NUMERIC_DATE_PARTS_RE.match(str(val).strip())
        if not m:
            continue
        p1 = int(m.group(1))
        p2 = int(m.group(3))
        if p1 > 12 and 1 <= p2 <= 12 and p1 <= 31:
            dmy_evidence += 1
        elif 1 <= p1 <= 12 and p2 > 12 and p2 <= 31:
            mdy_evidence += 1

    if dmy_evidence > 0 and mdy_evidence == 0:
        return "DMY"
    if mdy_evidence > 0 and dmy_evidence == 0:
        return "MDY"
    if dmy_evidence > mdy_evidence * 2 and dmy_evidence > 0:
        return "DMY"
    if mdy_evidence > dmy_evidence * 2 and mdy_evidence > 0:
        return "MDY"
    return None

_ENGLISH_UNITS: Dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
}
_ENGLISH_TEENS: Dict[str, int] = {
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}
_ENGLISH_TENS: Dict[str, int] = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
_ENGLISH_MAJOR_SCALES: Dict[str, int] = {
    "thousand": 1_000,
    "million": 1_000_000,
    "billion": 1_000_000_000,
    "trillion": 1_000_000_000_000,
}
_DIGIT_LITERAL_PATTERN = re.compile(r"^(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?$")


def _parse_english_number(raw: Any) -> Optional[float]:
    """Deterministically parse written-out English numbers (e.g. 'thirty', 'SIXTY THOUSAND', '2.5 million')."""
    if raw is None or isinstance(raw, (bool, int, float, np.integer, np.floating)):
        return None
    s = str(raw).strip()
    if not s or is_missing_token(s.lower(), MISSING_TOKENS):
        return None
    # Require at least one alphabetic sequence so pure numeric / date literals take the fast path
    if not re.search(r"[A-Za-z]", s):
        return None

    neg = False
    for sym in CURRENCY_SYMBOLS:
        s = s.replace(sym, "")
    s = _CURRENCY_CODE_RE.sub("", s).strip()
    if s.startswith("(") and s.endswith(")"):
        neg = True
        s = s[1:-1].strip()
    for sym in CURRENCY_SYMBOLS:
        s = s.replace(sym, "")
    s = _CURRENCY_CODE_RE.sub("", s).strip()
    if not s:
        return None
    if s.startswith("-"):
        neg = not neg
        s = s[1:].strip()
    elif s.startswith("+"):
        s = s[1:].strip()

    if is_missing_token(s.lower(), MISSING_TOKENS):
        return None
    # Split compound number words joined by hyphens (letter-letter only, so '2020-05-01' never splits)
    norm_s = re.sub(r"(?<=[a-zA-Z])-(?=[a-zA-Z])", " ", s).lower()
    tokens = [t for t in norm_s.split() if t]
    if not tokens:
        return None

    if tokens[0] in {"negative", "minus"}:
        neg = not neg
        tokens = tokens[1:]
        if not tokens:
            return None

    total = 0.0
    current = 0.0
    last_major_scale = float("inf")
    saw_word = False
    saw_any_num = False

    for idx, tok in enumerate(tokens):
        if tok == "and":
            if not saw_any_num or idx == len(tokens) - 1:
                return None
            continue
        if tok == "a":
            if idx + 1 < len(tokens) and (tokens[idx + 1] == "hundred" or tokens[idx + 1] in _ENGLISH_MAJOR_SCALES) and current == 0:
                current = 1.0
                saw_any_num = True
                continue
            return None
        if tok == "zero":
            if saw_any_num or len(tokens) > 1:
                return None
            saw_word = True
            saw_any_num = True
            continue
        if tok in _ENGLISH_UNITS:
            if current % 10 != 0:
                return None
            current += _ENGLISH_UNITS[tok]
            saw_word = True
            saw_any_num = True
        elif tok in _ENGLISH_TEENS:
            if current % 100 != 0:
                return None
            current += _ENGLISH_TEENS[tok]
            saw_word = True
            saw_any_num = True
        elif tok in _ENGLISH_TENS:
            if current % 100 != 0:
                return None
            current += _ENGLISH_TENS[tok]
            saw_word = True
            saw_any_num = True
        elif tok == "hundred":
            if current <= 0 or current >= 100:
                return None
            current *= 100.0
            saw_word = True
            saw_any_num = True
        elif tok in _ENGLISH_MAJOR_SCALES:
            scale_val = float(_ENGLISH_MAJOR_SCALES[tok])
            if current <= 0 or scale_val >= last_major_scale:
                return None
            total += current * scale_val
            current = 0.0
            last_major_scale = scale_val
            saw_word = True
            saw_any_num = True
        elif _DIGIT_LITERAL_PATTERN.match(tok):
            if current != 0:
                return None
            try:
                current = float(tok.replace(",", ""))
                saw_any_num = True
            except ValueError:
                return None
        else:
            return None

    if not saw_word or not saw_any_num:
        # Try word2number fallback only when all alphabetic words belong to standard English number vocabulary
        alpha_tokens = re.findall(r"[a-z]+", norm_s)
        allowed_w2n = (
            set(_ENGLISH_UNITS)
            | set(_ENGLISH_TEENS)
            | set(_ENGLISH_TENS)
            | set(_ENGLISH_MAJOR_SCALES)
            | {"hundred", "and", "point"}
        )
        if alpha_tokens and all(t in allowed_w2n for t in alpha_tokens):
            try:
                wval = float(w2n.word_to_num(norm_s))
                if math.isfinite(wval):
                    return -abs(wval) if neg else wval
            except Exception:
                pass
        return None
    result = total + current
    if not math.isfinite(result):
        return None
    if result == 0.0:
        return 0.0
    return -abs(result) if neg else result
EMAIL_PATTERN = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")
URL_PATTERN = re.compile(r"^https?://\S+$", re.IGNORECASE)
PHONE_VALUE_PATTERN = re.compile(r"^\+?[\d\s().\-]{7,20}$")
ZIP_VALUE_PATTERN = re.compile(r"^\d{5}(?:-\d{4})?$|^[A-Za-z]\d[A-Za-z]\s?\d[A-Za-z]\d$")
SUMMARY_FOOTER_PATTERN = re.compile(
    r"^(?:grand\s+total|sub\s*-?\s*total|total|totals|summary|overall\s+total|report\s+total)s?[:\s]*$",
    re.IGNORECASE,
)
IGNORED_SHEET_PATTERN = re.compile(
    r"^(?:readme|read_me|notes?|info|instructions|metadata|cover|contents|index|legend|about|guide|glossary|dictionary|changelog|data[_\s-]*issues?(?:[_\s-]*guide)?)$",
    re.IGNORECASE,
)

_RAW_SHEET_NAME_TOKENS = {
    "raw", "source", "src", "input", "original", "orig", "dirty", "ingest", "staging", "uncleaned",
}
_DATA_SHEET_NAME_TOKENS = {"data", "dataset", "records", "transactions", "orders", "employees", "sales"}
_DERIVED_SHEET_NAME_TOKENS = {
    "workbook", "clean", "cleaned", "processed", "derived", "output", "formatted",
    "normalized", "transformed", "summary", "report", "pivot", "working", "dashboard",
}
_GUIDE_SHEET_NAME_TOKENS = {"readme", "notes", "instructions", "metadata", "guide", "glossary", "dictionary", "changelog", "issues"}
_SHEET_CURRENCY_RE = re.compile(r"[\$\€\£\¥\₹]")
_SHEET_DATE_TEXT_RE = re.compile(r"^\d{1,4}[/\-.]\d{1,2}[/\-.]\d{1,4}(?:\s+\d{1,2}:\d{2}(?::\d{2})?)?$")

COUNTRY_ALIASES = {
    "uk": "United Kingdom",
    "u.k.": "United Kingdom",
    "great britain": "United Kingdom",
    "england": "United Kingdom",
    "usa": "United States",
    "u.s.a.": "United States",
    "u.s.": "United States",
    "us": "United States",
    "united states of america": "United States",
    "russia": "Russian Federation",
    "south korea": "Korea, Republic of",
    "vietnam": "Viet Nam",
    "uae": "United Arab Emirates",
}


def to_json_safe(val: Any) -> Any:
    """Convert pandas/numpy scalars, NaNs, and timestamps to JSON-serializable Python values."""
    if val is None:
        return None
    if isinstance(val, (pd.Timestamp, datetime, date)):
        try:
            if pd.isna(val):
                return None
        except Exception:
            pass
        return val.isoformat()
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating, float)):
        if math.isnan(float(val)) or math.isinf(float(val)):
            return None
        return float(val)
    if isinstance(val, (np.bool_, bool)):
        return bool(val)
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass
    return str(val) if not isinstance(val, (str, int, float, bool)) else val


def _detect_csv_encoding(raw_bytes: bytes) -> List[str]:
    """Return prioritized candidate encodings using charset-normalizer with safe fallbacks."""
    candidates: List[str] = []
    if raw_bytes.startswith(b"\xef\xbb\xbf"):
        candidates.append("utf-8-sig")
    try:
        best = charset_normalizer.from_bytes(raw_bytes[:200_000]).best()
        if best is not None and best.encoding:
            enc_name = best.encoding.replace("_", "-").lower()
            if enc_name == "utf-8" and raw_bytes.startswith(b"\xef\xbb\xbf"):
                enc_name = "utf-8-sig"
            if enc_name not in candidates:
                candidates.append(enc_name)
    except Exception:
        pass
    for fallback in ("utf-8-sig", "utf-8", "cp1252", "latin1"):
        if fallback not in candidates:
            candidates.append(fallback)
    return candidates


def _detect_csv_delimiter(sample_text: str) -> str:
    """Auto-detect delimiter among common flat-file separators using csv.Sniffer."""
    lines = [ln for ln in sample_text.splitlines() if ln.strip()][:20]
    if not lines:
        return ","
    snippet = "\n".join(lines)
    detected = ","
    try:
        dialect = csv.Sniffer().sniff(snippet, delimiters=",;\t|")
        if dialect.delimiter in {",", ";", "\t", "|"}:
            detected = dialect.delimiter
    except csv.Error:
        # Guard against single-column or ragged metadata preamble lines:
        # fall back to checking delimiter counts across lines.
        for cand in ("\t", "|", ";", ","):
            if all(cand in ln for ln in lines[min(3, len(lines) - 1) :]):
                detected = cand
                break
    return detected


def _repair_mojibake_text(val: str) -> str:
    if not val or val.isascii():
        return val
    try:
        fixed = ftfy.fix_text(val)
        return fixed
    except Exception:
        return val


def _repair_mojibake_df(df: pd.DataFrame) -> Tuple[pd.DataFrame, int, List[str]]:
    """Repair broken Unicode/mojibake in column names and string cells using ftfy."""
    out = df.copy()
    repaired_cnt = 0
    samples: List[str] = []

    new_cols: List[str] = []
    for c in out.columns:
        cs = str(c)
        fixed_c = _repair_mojibake_text(cs)
        if fixed_c != cs:
            repaired_cnt += 1
            if len(samples) < 5:
                samples.append(f"{cs} -> {fixed_c}")
        new_cols.append(fixed_c)
    out.columns = new_cols

    for col in out.columns:
        s = out[col]
        if s.dtype != object and not pd.api.types.is_string_dtype(s):
            continue
        non_ascii_mask = s.apply(lambda v: isinstance(v, str) and not v.isascii())
        if not non_ascii_mask.any():
            continue
        for idx in out.index[non_ascii_mask]:
            val = out.at[idx, col]
            if isinstance(val, str):
                fixed = _repair_mojibake_text(val)
                if fixed != val:
                    repaired_cnt += 1
                    if len(samples) < 5:
                        samples.append(f"{val[:40]} -> {fixed[:40]}")
                    out.at[idx, col] = fixed

    return out, repaired_cnt, samples


def _make_unique_headers(raw_headers: List[Any]) -> List[str]:
    seen: Dict[str, int] = {}
    out: List[str] = []
    for idx, val in enumerate(raw_headers):
        if val is None or (isinstance(val, float) and math.isnan(val)) or str(val).strip() == "":
            base = f"Unnamed: {idx}"
        else:
            base = str(val).strip()
        if base in seen:
            seen[base] += 1
            out.append(f"{base}_{seen[base]}")
        else:
            seen[base] = 0
            out.append(base)
    return out


def _is_comment_row(vals: List[str]) -> bool:
    """Return True when a pre-header or sparse line starts with '#' (and is not an Excel formula error)."""
    if not vals:
        return False
    first = vals[0].lstrip()
    if not first.startswith("#"):
        return False
    return not is_core_missing_token(vals[0].strip().lower())


def _clean_header_label(raw: Any) -> str:
    """Normalize control characters and whitespace inside header cells while preserving readable punctuation."""
    s = "" if raw is None or (isinstance(raw, float) and math.isnan(raw)) else str(raw)
    s = re.sub(r"[\r\n\t\x00-\x1f\u200b-\u200d\ufeff]+", " ", s)
    return re.sub(r"\s{2,}", " ", s).strip()


def _flatten_and_clean_headers(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten MultiIndex columns via pyjanitor and apply clean header normalization preserving readability."""
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        cleaned_tuples = []
        for tup in out.columns:
            parts = []
            for p in tup:
                cp = _clean_header_label(p)
                if cp and not cp.lower().startswith("unnamed:"):
                    if cp not in parts:
                        parts.append(cp)
            cleaned_tuples.append(tuple(parts) if len(parts) > 1 else (parts[0] if parts else "",))
        max_len = max((len(t) for t in cleaned_tuples), default=1)
        padded = [t + ("",) * (max_len - len(t)) for t in cleaned_tuples]
        out.columns = pd.MultiIndex.from_tuples(padded)
        if hasattr(janitor, "collapse_levels"):
            out = janitor.collapse_levels(out, sep=" ")
        # Run pyjanitor clean_names preserving case/spaces/hyphens when control/multi-level artifacts exist
        safe_cols = [
            _clean_header_label(c).replace(" ", "JXSPCJ").replace("-", "JXHYPJ")
            for c in out.columns
        ]
        temp = pd.DataFrame(columns=safe_cols)
        cleaned_tmp = janitor.clean_names(
            temp,
            case_type="preserve",
            strip_underscores=True,
            strip_accents=False,
        )
        restored = [
            re.sub(r"\s{2,}", " ", str(c).replace("JXSPCJ", " ").replace("JXHYPJ", "-").replace("_", " ")).strip()
            if "JXSPCJ" in str(c) or "JXHYPJ" in str(c)
            else str(c)
            for c in cleaned_tmp.columns
        ]
        out.columns = _make_unique_headers(restored)
    else:
        raw_list = [_clean_header_label(c) for c in out.columns]
        out.columns = _make_unique_headers(raw_list)
    return out


def _detect_header_and_footer(
    df_raw: pd.DataFrame,
    merged_spans: Optional[List[Tuple[int, int, int, int]]] = None,
) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    """Locate true table header row (skipping comment/banner rows), flatten multi-level Excel headers, and strip summary footers."""
    events: List[Dict[str, Any]] = []
    if len(df_raw) == 0:
        return df_raw, events

    def _row_non_null_vals(r_idx: int) -> List[str]:
        vals: List[str] = []
        for v in df_raw.iloc[r_idx].tolist():
            if v is not None and not (isinstance(v, float) and math.isnan(v)):
                sv = str(v).strip()
                if sv != "":
                    vals.append(sv)
        return vals

    def _is_header_like_token(sv: str) -> bool:
        if CURRENCY_NUM_PATTERN.match(sv) or DATE_HINT_PATTERN.match(sv):
            return False
        if _is_comment_row([sv]):
            return False
        return True

    sample_rows = [
        _row_non_null_vals(r) for r in range(min(40, len(df_raw)))
    ]
    non_comment_widths = [
        len(rv) for rv in sample_rows if rv and not _is_comment_row(rv)
    ]
    dense_ge2 = [w for w in non_comment_widths if w >= 2]
    if dense_ge2:
        target_width = Counter(dense_ge2).most_common(1)[0][0]
    elif non_comment_widths:
        target_width = Counter(non_comment_widths).most_common(1)[0][0]
    else:
        target_width = 0

    header_idx = 0
    row0_vals = sample_rows[0] if sample_rows else []
    row0_is_comment_or_banner = (
        len(df_raw) >= 2
        and (
            _is_comment_row(row0_vals)
            or (
                target_width >= 2
                and (
                    len(row0_vals) == 0
                    or (len(row0_vals) == 1 and target_width >= 2)
                    or len(row0_vals) < max(2, int(target_width * 0.6))
                )
            )
        )
    )

    if row0_is_comment_or_banner:
        best_idx = 0
        best_score = -1.0
        max_scan = min(20, len(df_raw) - 1)
        for r in range(0, max_scan):
            r_vals = _row_non_null_vals(r)
            if _is_comment_row(r_vals):
                continue
            min_needed = max(2, int(target_width * 0.6)) if target_width >= 2 else 1
            if len(r_vals) < min_needed:
                continue
            unique_ratio = len(set(v.lower() for v in r_vals)) / max(len(r_vals), 1)
            alpha_ratio = sum(1 for v in r_vals if _is_header_like_token(v)) / max(len(r_vals), 1)
            if unique_ratio >= 0.8 and alpha_ratio >= 0.6:
                # Check if row `r` is actually a horizontal merged super-header directly above a fuller sub-header row `r + 1`
                has_merged_at_r = any(
                    sp[0] <= r <= sp[1] and (sp[3] - sp[2] + 1) < max(target_width, 2)
                    for sp in (merged_spans or [])
                )
                next_is_fuller_subheader = False
                if r + 1 < len(df_raw):
                    nr_vals = _row_non_null_vals(r + 1)
                    nr_uniq = len(set(v.lower() for v in nr_vals)) / max(len(nr_vals), 1)
                    nr_alpha = sum(1 for v in nr_vals if _is_header_like_token(v)) / max(len(nr_vals), 1)
                    if (
                        len(nr_vals) > len(r_vals)
                        and (has_merged_at_r or len(nr_vals) >= target_width)
                        and nr_uniq >= 0.8
                        and nr_alpha >= 0.8
                    ):
                        next_is_fuller_subheader = True
                score = len(r_vals) + unique_ratio * 2.0 + alpha_ratio * 2.0
                if score > best_score:
                    best_score = score
                    best_idx = (r + 1) if next_is_fuller_subheader else r
                    break  # Take earliest clean dense header row after banner/comment rows
        header_idx = best_idx

    # Check if row directly above header_idx is a multi-level / merged Excel super-header row
    multi_level_flattened = False
    raw_super_row: Optional[List[Any]] = None
    if header_idx >= 1:
        cand_row_idx = header_idx - 1
        prev_vals = _row_non_null_vals(cand_row_idx)
        sub_vals = _row_non_null_vals(header_idx)
        row_spans = [
            sp for sp in (merged_spans or [])
            if sp[0] <= cand_row_idx <= sp[1] and (sp[3] - sp[2] + 1) < max(target_width, 2)
        ]
        is_group_super_row = (
            not _is_comment_row(prev_vals)
            and sub_vals
            and (
                bool(row_spans)
                or (
                    2 <= len(prev_vals) < len(df_raw.columns)
                    and len(prev_vals) < len(sub_vals)
                    and all(_is_header_like_token(v) and ":" not in v for v in prev_vals)
                )
            )
        )
        if is_group_super_row:
            raw_prev = df_raw.iloc[cand_row_idx].tolist()
            filled_super: List[str] = ["" for _ in raw_prev]
            if row_spans:
                for col_i, val in enumerate(raw_prev):
                    cv = _clean_header_label(val)
                    if cv:
                        filled_super[col_i] = cv
                for _, _, mc_start, mc_end in row_spans:
                    if 0 <= mc_start < len(filled_super):
                        lbl = _clean_header_label(raw_prev[mc_start])
                        if lbl:
                            for cc in range(mc_start, min(mc_end + 1, len(filled_super))):
                                filled_super[cc] = lbl
            else:
                active_lbl = ""
                for col_i, val in enumerate(raw_prev):
                    cv = _clean_header_label(val)
                    if cv:
                        active_lbl = cv
                        filled_super[col_i] = cv
                    elif active_lbl and col_i < len(df_raw.iloc[header_idx]):
                        sub_c = _clean_header_label(df_raw.iloc[header_idx, col_i])
                        if sub_c:
                            filled_super[col_i] = active_lbl
            raw_super_row = filled_super
            multi_level_flattened = True

    raw_headers = df_raw.iloc[header_idx].tolist()
    body = df_raw.iloc[header_idx + 1 :].copy().reset_index(drop=True)

    if multi_level_flattened and raw_super_row is not None:
        tuples = [
            (str(top or ""), _clean_header_label(sub))
            for top, sub in zip(raw_super_row, raw_headers)
        ]
        body.columns = pd.MultiIndex.from_tuples(tuples)
        body = _flatten_and_clean_headers(body)
    else:
        body.columns = _make_unique_headers([_clean_header_label(h) for h in raw_headers])

    # Drop completely empty Unnamed padding columns caused by ragged banners or wide footers
    unnamed_empty_cols = [
        col for col in body.columns
        if str(col).startswith("Unnamed:") and (body[col].isna() | (body[col].astype(str).str.strip() == "")).all()
    ]
    if unnamed_empty_cols and len(unnamed_empty_cols) < len(body.columns):
        body = body.drop(columns=unnamed_empty_cols)

    # Strip any remaining mid-table single-cell '#' comment lines safely
    comment_indices = []
    for r_pos in range(len(body)):
        row_vals = [
            str(v).strip()
            for v in body.iloc[r_pos].tolist()
            if v is not None and not (isinstance(v, float) and math.isnan(v)) and str(v).strip() != ""
        ]
        if len(row_vals) == 1 and _is_comment_row(row_vals):
            comment_indices.append(body.index[r_pos])
    if comment_indices and len(comment_indices) < len(body):
        body = body.drop(index=comment_indices).reset_index(drop=True)

    skipped_count = (header_idx - 1) if multi_level_flattened else header_idx
    if skipped_count > 0:
        events.append(
            {
                "type": "header_offset_detected",
                "offset": skipped_count,
                "count": skipped_count,
                "headers": list(body.columns)[:8],
                "before_samples": [" | ".join(_row_non_null_vals(r)) for r in range(min(3, skipped_count))],
                "after_samples": [f"Promoted row {header_idx + 1} as header: {', '.join(list(body.columns)[:5])}"],
            }
        )
    if multi_level_flattened:
        events.append(
            {
                "type": "multi_level_header_flattened",
                "count": len(body.columns),
                "before_samples": [v for v in (raw_super_row or []) if v][:5],
                "after_samples": list(body.columns)[:5],
            }
        )

    # Drop completely empty all-NaN columns created by ragged leading metadata lines ONLY if unnamed AND 100% empty
    stripped_footers: List[str] = []
    max_footer_scan = 3
    while len(body) >= 3 and len(stripped_footers) < max_footer_scan:
        last_row = body.iloc[-1]
        non_empty_pairs = [
            (col, str(val).strip())
            for col, val in last_row.items()
            if val is not None and not (isinstance(val, float) and math.isnan(val)) and str(val).strip() != ""
        ]
        if not non_empty_pairs:
            break
        first_col, first_txt = non_empty_pairs[0]
        if SUMMARY_FOOTER_PATTERN.match(first_txt):
            other_vals = [txt for _, txt in non_empty_pairs[1:]]
            has_sparse_text = len(non_empty_pairs) < len(body.columns)
            other_nums_or_empty = all(
                CURRENCY_NUM_PATTERN.match(v) or COMPACT_CURRENCY_PATTERN.match(v) or v == ""
                for v in other_vals
            )
            if has_sparse_text or other_nums_or_empty:
                stripped_footers.append(f"{first_col}={first_txt}")
                body = body.iloc[:-1].copy()
                continue
        break

    if stripped_footers:
        events.append(
            {
                "type": "summary_footer_removed",
                "count": len(stripped_footers),
                "before_samples": stripped_footers,
                "after_samples": ["Stripped trailing summary/total row(s) on ingestion"],
            }
        )

    return body, events


def _score_xlsx_sheet_candidate(name: str, ws: Any, collect_preview: bool = False) -> Dict[str, Any]:
    """Compute structural size, raw/derived name affinity, and sampled messiness for a worksheet."""
    non_empty_rows = 0
    max_cols = 0
    sampled_cells = 0
    messy_signals = 0
    col_variants: Dict[int, Dict[str, set]] = {}
    uniform_case_cols: Dict[int, Tuple[int, int, int]] = {}  # col -> (lower_cnt, upper_cnt, total_alpha)
    header_candidates: List[Tuple[int, List[str]]] = []

    for r_i, row in enumerate(ws.iter_rows(values_only=True)):
        if r_i >= 1000:
            break
        row_non_empty = 0
        row_texts: List[str] = []
        for c_i, cell in enumerate(row):
            if cell is None:
                continue
            if isinstance(cell, str):
                s_raw = cell
                s_strip = cell.strip()
                if s_strip == "":
                    continue
            else:
                s_raw = str(cell)
                s_strip = s_raw.strip()
                if s_strip == "":
                    continue
            row_non_empty += 1
            if collect_preview and r_i < 20:
                row_texts.append(s_strip)

            # Sample data quality signals on first 60 rows (skip header row 0)
            if 1 <= r_i < 60:
                sampled_cells += 1
                if isinstance(cell, str):
                    if s_raw != s_strip or "  " in s_strip or "\n" in s_raw or "\r" in s_raw:
                        messy_signals += 2
                    low = s_strip.lower()
                    if low in MISSING_TOKENS or is_core_missing_token(low):
                        messy_signals += 2
                    if _SHEET_CURRENCY_RE.search(s_strip):
                        messy_signals += 2
                    if _SHEET_DATE_TEXT_RE.match(s_strip) and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", s_strip):
                        messy_signals += 2
                    if any(ch.isalpha() for ch in s_strip) and len(s_strip) <= 60:
                        col_variants.setdefault(c_i, {}).setdefault(low, set()).add(s_strip)
                        lo_c, up_c, tot_a = uniform_case_cols.get(c_i, (0, 0, 0))
                        is_lo = int(s_strip == s_strip.lower())
                        is_up = int(s_strip == s_strip.upper() and len(s_strip) >= 5)
                        uniform_case_cols[c_i] = (lo_c + is_lo, up_c + is_up, tot_a + 1)

        if row_non_empty > 0:
            non_empty_rows += 1
            max_cols = max(max_cols, row_non_empty)
            if collect_preview and r_i < 20 and row_texts:
                header_candidates.append((r_i, row_texts))

    preview_columns: List[str] = []
    if collect_preview and header_candidates:
        best_hdr = max(header_candidates, key=lambda item: (len(item[1]), -item[0]))
        preview_columns = [col[:40] for col in best_hdr[1][:8]]
        # Estimate data row count subtracting banner + header rows cleanly
        est_data_rows = max(0, non_empty_rows - header_candidates.index(best_hdr) - 1)
        ws_max_row = getattr(ws, "max_row", None)
        if non_empty_rows >= 990 and isinstance(ws_max_row, int) and ws_max_row > non_empty_rows:
            est_data_rows = max(est_data_rows, ws_max_row - best_hdr[0] - 1)
    else:
        est_data_rows = max(0, non_empty_rows - 1)

    case_inconsistent_cols = sum(
        1 for key_map in col_variants.values()
        if any(len(variants) > 1 for variants in key_map.values())
    )
    uniform_noisy_cols = sum(
        1 for lo_c, up_c, tot_a in uniform_case_cols.values()
        if tot_a >= 3 and ((lo_c / tot_a) >= 0.25 or (up_c / tot_a) >= 0.25)
    )
    messiness = (messy_signals / max(sampled_cells, 1)) * 2.0 + 0.15 * case_inconsistent_cols + 0.12 * uniform_noisy_cols

    camel_split = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name.strip())
    name_tokens = {t.lower() for t in re.split(r"[^a-zA-Z0-9]+", camel_split) if t}
    is_ignored = bool(IGNORED_SHEET_PATTERN.match(name.strip())) or bool(name_tokens & _GUIDE_SHEET_NAME_TOKENS)

    name_factor = 1.0
    if not is_ignored:
        if name_tokens & _RAW_SHEET_NAME_TOKENS:
            name_factor += 0.65
        if name_tokens & _DATA_SHEET_NAME_TOKENS:
            name_factor += 0.20
        if name_tokens & _DERIVED_SHEET_NAME_TOKENS:
            name_factor = max(0.45, name_factor - 0.50)

    return {
        "name": name,
        "non_empty_rows": non_empty_rows,
        "est_data_rows": est_data_rows,
        "max_cols": max_cols,
        "preview_columns": preview_columns,
        "is_ignored": is_ignored,
        "name_factor": name_factor,
        "messiness": messiness,
    }


def _pick_recommended_sheet(candidates: List[Dict[str, Any]]) -> str:
    best_sheet = candidates[0]["name"] if candidates else "Sheet1"
    best_score = -1.0
    for item in candidates:
        rows = item["non_empty_rows"]
        cols = item["max_cols"]
        if rows == 0 or cols == 0:
            score = 0.0
        else:
            width_factor = 1.0 + min(cols, 30) * 0.005
            messiness_factor = 1.0 + min(item["messiness"], 2.0)
            score = float(rows) * width_factor * item["name_factor"] * messiness_factor
            if item["is_ignored"]:
                score *= 0.05
            elif cols <= 1 and rows >= 1:
                score *= 0.25
        if score > best_score:
            best_score = score
            best_sheet = item["name"]
    return str(best_sheet)


def _select_primary_xlsx_sheet(file_path: Path, sheet_names: List[str]) -> str:
    """Select the primary uncleaned tabular worksheet from a multi-sheet XLSX workbook."""
    if len(sheet_names) == 1:
        return sheet_names[0]

    wb = openpyxl.load_workbook(file_path, read_only=True, data_only=True)
    candidates: List[Dict[str, Any]] = []
    try:
        for name in sheet_names:
            candidates.append(_score_xlsx_sheet_candidate(name, wb[name]))
    finally:
        wb.close()

    return _pick_recommended_sheet(candidates)


def inspect_xlsx_workbook(file_path: Path) -> List[Dict[str, Any]]:
    """Inspect all non-guide worksheets in an XLSX workbook with row/column counts and preview headers."""
    wb = openpyxl.load_workbook(file_path, read_only=True, data_only=True)
    candidates: List[Dict[str, Any]] = []
    try:
        sheet_names = list(wb.sheetnames)
        if not sheet_names:
            return []
        for name in sheet_names:
            candidates.append(_score_xlsx_sheet_candidate(name, wb[name], collect_preview=True))
    finally:
        wb.close()

    recommended = _pick_recommended_sheet(candidates)
    out: List[Dict[str, Any]] = []
    for cand in candidates:
        if cand["is_ignored"] or cand["non_empty_rows"] <= 0 or cand["max_cols"] <= 0:
            continue
        out.append(
            {
                "sheet_name": cand["name"],
                "row_count": int(cand["est_data_rows"]),
                "col_count": int(cand["max_cols"]),
                "preview_columns": cand["preview_columns"],
                "is_recommended": cand["name"] == recommended,
            }
        )
    if not out and candidates:
        first_valid = next((c for c in candidates if c["non_empty_rows"] > 0 and c["max_cols"] > 0), candidates[0])
        out.append(
            {
                "sheet_name": first_valid["name"],
                "row_count": int(first_valid["est_data_rows"]),
                "col_count": int(first_valid["max_cols"]),
                "preview_columns": first_valid["preview_columns"],
                "is_recommended": True,
            }
        )
    return out


def read_dataset_file(
    file_path: Path,
    original_format: str,
    max_rows: int,
    sheet_name: Optional[str] = None,
) -> Tuple[pd.DataFrame, Optional[str]]:
    """Read CSV or XLSX into a DataFrame with encoding, delimiter, mojibake, header, footer & sheet handling."""
    fmt = original_format.lower().lstrip(".")
    if fmt == "csv":
        raw_bytes = file_path.read_bytes()
        if not raw_bytes.strip():
            raise ValueError("The uploaded CSV file is empty or contains no data rows.")
        encodings = _detect_csv_encoding(raw_bytes)
        df_raw = None
        last_err: Optional[Exception] = None
        for enc in encodings:
            try:
                decoded_text = raw_bytes.decode(enc, errors="strict")
                delim = _detect_csv_delimiter(decoded_text[:65_536])
                max_csv_cols = 1
                try:
                    reader = csv.reader(io.StringIO(decoded_text), delimiter=delim)
                    for idx_r, row_r in enumerate(reader):
                        if len(row_r) > max_csv_cols:
                            max_csv_cols = len(row_r)
                        if idx_r >= 500:
                            break
                except csv.Error:
                    max_csv_cols = 1
                read_kwargs: Dict[str, Any] = {
                    "sep": delim,
                    "header": None,
                    "keep_default_na": False,
                    "na_values": _PANDAS_SAFE_NA_VALUES,
                    "dtype": object,
                    "nrows": max_rows + 25,
                }
                if max_csv_cols > 1:
                    read_kwargs["names"] = list(range(max_csv_cols))
                df_raw = pd.read_csv(io.StringIO(decoded_text), **read_kwargs)
                break
            except Exception as exc:
                last_err = exc
        if df_raw is None:
            raise ValueError(f"Unable to parse CSV file: {last_err}")

        df, ingestion_events = _detect_header_and_footer(df_raw)
        if len(df) > max_rows:
            raise ValueError(
                f"Dataset exceeds the supported MVP limit of {max_rows:,} rows. Please upload a smaller slice."
            )
        if len(df.columns) == 0 or len(df) == 0:
            raise ValueError("The uploaded CSV file is empty or contains no data rows.")
        df.columns = [str(c) for c in df.columns]
        norm_df = _normalize_initial_dataframe(df)
        norm_df, moji_cnt, moji_samples = _repair_mojibake_df(norm_df)
        if moji_cnt > 0:
            ingestion_events.append(
                {
                    "type": "mojibake_repaired",
                    "count": moji_cnt,
                    "before_samples": moji_samples[:3],
                    "after_samples": ["Repaired broken Unicode/mojibake via ftfy"],
                }
            )
        norm_df.attrs["ingestion_events"] = ingestion_events
        return norm_df, None

    if fmt == "xlsx":
        try:
            wb = openpyxl.load_workbook(file_path, read_only=True, data_only=True)
            sheet_names = wb.sheetnames
            wb.close()
        except Exception as exc:
            raise ValueError(f"Unable to parse XLSX workbook: {exc}") from exc
        if not sheet_names:
            raise ValueError("The uploaded Excel workbook contains no sheets.")

        if sheet_name is not None:
            if sheet_name not in sheet_names:
                raise ValueError(f"Worksheet '{sheet_name}' was not found in the workbook.")
            active_sheet = sheet_name
        else:
            active_sheet = _select_primary_xlsx_sheet(file_path, sheet_names)
        merged_spans: List[Tuple[int, int, int, int]] = []
        try:
            wb_m = openpyxl.load_workbook(file_path, read_only=False, data_only=True)
            ws_m = wb_m[active_sheet]
            merged_spans = [
                (r.min_row - 1, r.max_row - 1, r.min_col - 1, r.max_col - 1)
                for r in ws_m.merged_cells.ranges
                if r.min_row <= 20 and r.max_col > r.min_col
            ]
            wb_m.close()
        except Exception:
            merged_spans = []
        try:
            df_raw = pd.read_excel(
                file_path,
                sheet_name=active_sheet,
                engine="openpyxl",
                header=None,
                keep_default_na=False,
                na_values=_PANDAS_SAFE_NA_VALUES,
                dtype=object,
                nrows=max_rows + 25,
            )
        except Exception as exc:
            raise ValueError(f"Unable to read worksheet '{active_sheet}': {exc}") from exc

        df, ingestion_events = _detect_header_and_footer(df_raw, merged_spans=merged_spans)
        if len(df) > max_rows:
            raise ValueError(
                f"Dataset exceeds the supported MVP limit of {max_rows:,} rows. Please upload a smaller slice."
            )
        if len(df.columns) == 0 or len(df) == 0:
            raise ValueError(f"Worksheet '{active_sheet}' is empty and contains no data rows.")
        df.columns = [str(c) for c in df.columns]
        norm_df = _normalize_initial_dataframe(df)
        norm_df, moji_cnt, moji_samples = _repair_mojibake_df(norm_df)
        if moji_cnt > 0:
            ingestion_events.append(
                {
                    "type": "mojibake_repaired",
                    "count": moji_cnt,
                    "before_samples": moji_samples[:3],
                    "after_samples": ["Repaired broken Unicode/mojibake via ftfy"],
                }
            )
        norm_df.attrs["ingestion_events"] = ingestion_events
        return norm_df, active_sheet

    raise ValueError(f"Unsupported file format '{original_format}'. Only CSV and XLSX are supported.")


def _normalize_initial_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize explicit missing NaNs while keeping raw strings/types intact for inspection."""
    out = df.copy()
    for col in out.columns:
        out[col] = out[col].apply(
            lambda x: np.nan if x is None or (isinstance(x, float) and math.isnan(x)) else x
        )
    return out


def _looks_like_country_value(val: str) -> bool:
    low = val.strip().lower()
    if not low or low in MISSING_TOKENS or len(low) < 2 or any(ch.isdigit() for ch in low):
        return False
    if low in COUNTRY_ALIASES:
        return True
    try:
        pycountry.countries.lookup(val.strip())
        return True
    except LookupError:
        return False


def _detect_sentinel_candidates(series: pd.Series, inferred_type: str) -> List[str]:
    """Detect domain sentinel codes (-999, -9999, 999999, 0000-00-00) co-occurring with real values."""
    non_null = series.dropna()
    if len(non_null) < 4:
        return []
    str_vals = [str(v).strip() for v in non_null if str(v).strip().lower() not in CORE_MISSING_TOKENS]
    if not str_vals:
        return []

    found: List[str] = []
    if inferred_type == "date" or any(ds in str_vals for ds in DATE_SENTINELS):
        for ds in sorted(DATE_SENTINELS):
            cnt = sum(1 for v in str_vals if v == ds)
            if cnt > 0 and cnt < len(str_vals):
                found.append(ds)

    if inferred_type == "number":
        nums = _try_numeric_series(series).dropna()
        if len(nums) >= 4:
            present = {s for s in NUMERIC_SENTINELS if (nums == s).any()}
            non_sent = nums[~nums.isin(present)]
            if len(non_sent) >= 3 and present:
                q1, q3 = float(non_sent.quantile(0.25)), float(non_sent.quantile(0.75))
                bmin, bmax = float(non_sent.min()), float(non_sent.max())
                span = max(q3 - q1, abs(bmax - bmin), 1.0)
                for sv in sorted(present):
                    if sv < 0 and (bmin >= 0 or sv < bmin - 2.0 * span):
                        found.append(str(sv))
                    elif sv > 0 and sv > max(bmax * 3.0, bmax + 2.0 * span):
                        found.append(str(sv))
    return found


def _detect_pattern_signatures(
    str_vals: List[str], col_name: str, inferred_type: str
) -> Tuple[List[str], Optional[str]]:
    """Detect regex/domain signatures and semantic domain overrides from non-null column values."""
    sigs: List[str] = []
    semantic_override: Optional[str] = None
    sample = str_vals[:200]
    if not sample:
        return sigs, semantic_override
    n = len(sample)

    email_hits = 0
    for v in sample:
        if "@" in v:
            try:
                validate_email(v, check_deliverability=False)
                email_hits += 1
            except EmailNotValidError:
                if EMAIL_PATTERN.match(v):
                    email_hits += 1
    if email_hits / n >= 0.6 or (EMAIL_NAME_PATTERN.search(col_name) and ("@" in " ".join(sample[:20]) or email_hits >= 1)):
        sigs.append("email")
        semantic_override = "email"

    url_hits = sum(1 for v in sample if URL_PATTERN.match(v))
    if url_hits / n >= 0.6:
        sigs.append("url")
        semantic_override = semantic_override or "url"

    if ADDRESS_NAME_PATTERN.search(col_name) and inferred_type in {"text", "category"}:
        sigs.append("address")
        semantic_override = semantic_override or "address"

    if sum(1 for v in sample[:50] if UUID_PATTERN.match(v)) / min(n, 50) >= 0.7:
        sigs.append("uuid")

    phone_name = bool(PHONE_NAME_PATTERN.search(col_name))
    phone_hits = 0
    for v in sample[:100]:
        if PHONE_VALUE_PATTERN.match(v):
            if phone_name or ("+" in v or "-" in v or "(" in v):
                try:
                    parsed_p = phonenumbers.parse(v, "US" if not v.startswith("+") else None)
                    if phonenumbers.is_possible_number(parsed_p):
                        phone_hits += 1
                except Exception:
                    pass
    if (phone_name and phone_hits / min(n, 100) >= 0.5) or (not phone_name and phone_hits / min(n, 100) >= 0.75):
        sigs.append("phone")
        semantic_override = semantic_override or "phone"

    country_name = bool(COUNTRY_NAME_PATTERN.search(col_name))
    if inferred_type in {"category", "text"} and semantic_override is None:
        c_sample = sample[:80]
        country_hits = sum(1 for v in c_sample if _looks_like_country_value(v))
        if (country_name and country_hits / len(c_sample) >= 0.5) or (
            country_hits / len(c_sample) >= 0.8 and len(set(v.lower() for v in c_sample)) >= 2
        ):
            sigs.append("country_code")
            semantic_override = "country"

    zip_hits = sum(1 for v in sample if ZIP_VALUE_PATTERN.match(v))
    if zip_hits / n >= 0.7 and (ID_NAME_PATTERN.search(col_name) or any(len(v) > 1 and v.startswith("0") for v in sample)):
        sigs.append("zip_postal")

    if any(YEAR_RANGE_PATTERN.match(v) for v in sample[:50]):
        sigs.append("year_range")
    if any(COMPACT_CURRENCY_PATTERN.match(v) for v in sample[:100]):
        sigs.append("compact_currency")
    if any(DATE_HINT_PATTERN.match(v) for v in sample[:50]):
        sigs.append("date_string")

    if inferred_type in {"text", "category"} and not DATE_NAME_PATTERN.search(col_name):
        comp_hits = sum(1 for v in sample[:100] if COMPOSITE_MEASUREMENT_PATTERN.match(v))
        if comp_hits / min(n, 100) >= 0.6:
            sigs.append("composite_measurement")
            semantic_override = semantic_override or "composite_measurement"

    if inferred_type in {"category", "text"} and PERSON_NAME_PATTERN.match(col_name.strip()):
        sigs.append("person_name")
        semantic_override = semantic_override or "person_name"

    return sigs, semantic_override


def _is_non_fabricable_column(col: ColumnProfile) -> bool:
    """Return True when guessing missing values would fabricate PII, IDs, dates, free-text, or sparse (>30%) fields."""
    if col.is_protected_id or col.dtype in {"id", "date", "empty"}:
        return True
    if col.semantic_hint in {"identifier", "phone", "email", "url", "address", "date", "person_name", "year_range"}:
        return True
    if any(
        p.search(col.name)
        for p in (
            ID_NAME_PATTERN,
            PHONE_NAME_PATTERN,
            EMAIL_NAME_PATTERN,
            ADDRESS_NAME_PATTERN,
            PERSON_NAME_PATTERN,
            DATE_NAME_PATTERN,
            FREE_TEXT_NAME_PATTERN,
        )
    ):
        return True
    if set(col.pattern_signatures) & {
        "email",
        "phone",
        "url",
        "address",
        "uuid",
        "zip_postal",
        "year_range",
        "date_string",
    }:
        return True
    if col.has_mixed_currencies or col.has_year_range_pattern:
        return True
    if col.missing_pct > 30.0:
        return True
    if col.dtype not in {"number", "boolean"}:
        is_composite = (
            col.semantic_hint == "composite_measurement"
            or "composite_measurement" in col.pattern_signatures
        )
        if is_composite:
            return col.missing_pct > 25.0
        if col.missing_pct > 25.0 or col.unique_count > 25:
            return True
        if col.dtype == "text" and col.non_null_count >= 5 and col.cardinality_ratio > 0.85:
            avg_words = sum(len(str(v).split()) for v in col.sample_values) / max(len(col.sample_values), 1)
            if avg_words >= 3.0 or col.unique_count >= 15:
                return True
    return False


def is_structured_categorical_imputable(col: ColumnProfile) -> bool:
    """Allow structured categories up to 25% missing and boolean flags up to 30%."""
    limit = 30.0 if col.dtype == "boolean" else 25.0
    if col.dtype == "number" or not 0.0 < col.missing_pct <= limit:
        return False
    if col.non_null_count < 3 or _is_non_fabricable_column(col):
        return False
    is_composite = (
        col.semantic_hint == "composite_measurement"
        or "composite_measurement" in col.pattern_signatures
    )
    return is_composite or col.dtype in {"category", "boolean"} or (col.dtype == "text" and col.unique_count <= 25)


def infer_column_type(series: pd.Series, col_name: str) -> Tuple[str, bool, List[str]]:
    """Infer logical data type, whether column is a protected identifier, and anomaly hints."""
    hints: List[str] = []
    non_null = series.dropna()
    core_vals = [str(v).strip() for v in non_null if not is_core_missing_token(str(v).strip().lower())]
    str_vals = [v for v in core_vals if v.lower() not in AMBIGUOUS_WORD_MISSING_TOKENS]

    is_protected_id = bool(ID_NAME_PATTERN.search(col_name))
    if not is_protected_id and str_vals:
        uuid_sample = str_vals[:50]
        if sum(1 for v in uuid_sample if UUID_PATTERN.match(v)) / len(uuid_sample) >= 0.7:
            is_protected_id = True
    is_phone_col = bool(PHONE_NAME_PATTERN.search(col_name))
    if not core_vals:
        return "empty", is_protected_id, ["Column is completely empty"]

    # Check whitespace / newlines / missing tokens early
    ws_count = sum(1 for v in non_null if isinstance(v, str) and v != v.strip())
    if ws_count > 0:
        hints.append(f"{ws_count} values have leading/trailing whitespace")

    newline_count = sum(1 for v in non_null[:500] if isinstance(v, str) and ("\n" in v or "\r" in v))
    if newline_count > 0:
        hints.append(f"Contains internal newline characters ({newline_count}+ sampled cells)")

    core_missing_count = sum(1 for v in non_null if is_core_missing_token(str(v).strip().lower()))
    ambig_missing_count = sum(1 for v in non_null if str(v).strip().lower() in AMBIGUOUS_WORD_MISSING_TOKENS)
    str_missing_count = core_missing_count + ambig_missing_count

    def _finalize_missing_hint(inferred: str) -> None:
        preserve_none = should_preserve_semantic_none(series, inferred, require_explicit_missing=True)
        tok_set = _missing_tokens_for_column(inferred, core_vals, preserve_none=preserve_none)
        cnt = sum(
            1
            for v in non_null
            if is_missing_token(str(v).strip().lower(), tok_set)
        )
        if cnt > 0:
            hints.append(f"{cnt} string missing-value tokens (e.g. N/A, null, -)")

    # Phone columns must stay text/entity strings (never numeric integers!)
    if is_phone_col:
        _finalize_missing_hint("text")
        return "text", False, hints

    num_hits = 0
    currency_or_comma_hits = 0
    compact_currency_hits = 0
    word_num_hits = 0
    year_range_hits = 0
    seen_currencies: set = set()
    for v in str_vals[:300]:
        for sym in CURRENCY_SYMBOLS:
            if sym in v:
                seen_currencies.add(sym)
        for cm in _CURRENCY_CODE_RE.findall(v):
            seen_currencies.add(cm.upper())
        if CURRENCY_NUM_PATTERN.match(v):
            num_hits += 1
            if any(ch in v for ch in (*CURRENCY_SYMBOLS, ",", "%")) or bool(_CURRENCY_CODE_RE.search(v)):
                currency_or_comma_hits += 1
        elif COMPACT_CURRENCY_PATTERN.match(v):
            compact_currency_hits += 1
        elif _parse_english_number(v) is not None:
            num_hits += 1
            word_num_hits += 1
        if YEAR_RANGE_PATTERN.match(v):
            year_range_hits += 1

    date_hits = sum(
        1
        for v in non_null[:200]
        if isinstance(v, (datetime, date, pd.Timestamp))
        or DATE_HINT_PATTERN.match(str(v).strip())
    )
    bool_sample = [normalize_boolean_token(v) for v in str_vals[:200]]
    bool_hits = sum(v in BOOL_TOKENS for v in bool_sample)

    total = max(min(len(str_vals), 300), 1)
    total_200 = max(min(len(str_vals), 200), 1)

    if len(seen_currencies) > 1:
        hints.append(
            f"Mixed currency symbols detected ({', '.join(sorted(seen_currencies))}) — do not mix without exchange rate"
        )

    if compact_currency_hits / total >= 0.5:
        hints.append("Compact currency/magnitude strings detected (e.g. $75.47M, 45K)")

    if year_range_hits / total >= 0.5 and any("(" in v or "–" in v or "-" in v for v in str_vals[:100]):
        hints.append("Release year / range notation detected (not a standard calendar date)")
        _finalize_missing_hint("text")
        return "text", is_protected_id, hints
    if year_range_hits / total >= 0.5:
        hints.append("Release year / range notation detected (not a standard calendar date)")

    has_leading_zeros = any(
        isinstance(v, str) and (len(v) > 1 and v.startswith("0") and (v.isdigit() or bool(ZIP_VALUE_PATTERN.match(v))))
        for v in str_vals[:100]
    )
    if has_leading_zeros:
        is_protected_id = True
        hints.append("Contains leading zeros (preserve as text/identifier)")

    # Keep plain numeric 0/1 measurements numeric unless there is a boolean signal.
    has_bool_signal = any(v in BOOL_TOKENS and v.isalpha() for v in bool_sample) or any(
        token in BOOL_TOKENS and raw.endswith((".", ";", ",", "!"))
        for raw, token in zip(str_vals, bool_sample)
    )
    if pd.api.types.is_bool_dtype(series) or (
        bool_hits / total_200 >= 0.85
        and len(set(bool_sample)) <= 10
        and has_bool_signal
    ):
        if not pd.api.types.is_bool_dtype(series):
            hints.append("Inconsistent boolean representations")
        _finalize_missing_hint("boolean")
        return "boolean", is_protected_id, hints

    date_threshold = 0.5 if DATE_NAME_PATTERN.search(col_name) else 0.7
    if pd.api.types.is_datetime64_any_dtype(series) or (date_hits / total_200 >= date_threshold):
        all_iso_dates = bool(str_vals) and all(
            bool(re.match(r"^\d{4}-\d{2}-\d{2}$", v)) for v in str_vals
        )
        has_midnight_only = False
        if pd.api.types.is_datetime64_any_dtype(series):
            non_na_dt = series.dropna()
            has_midnight_only = len(non_na_dt) > 0 and bool(
                (
                    (non_na_dt.dt.hour == 0)
                    & (non_na_dt.dt.minute == 0)
                    & (non_na_dt.dt.second == 0)
                    & (non_na_dt.dt.microsecond == 0)
                ).all()
            )
        if has_midnight_only or (not pd.api.types.is_datetime64_any_dtype(series) and not all_iso_dates):
            hints.append("Dates stored as text / mixed formats")
        _finalize_missing_hint("date")
        return "date", is_protected_id, hints

    if pd.api.types.is_numeric_dtype(series):
        inferred_num = "id" if is_protected_id else "number"
        _finalize_missing_hint(inferred_num)
        return inferred_num, is_protected_id, hints

    if (num_hits + compact_currency_hits) / total >= 0.75 and len(seen_currencies) <= 1:
        if is_protected_id or has_leading_zeros:
            _finalize_missing_hint("id")
            return "id", True, hints
        if compact_currency_hits > 0:
            if word_num_hits > 0:
                hints.append("Numeric values stored as text (English number words) mixed with compact magnitudes")
            if currency_or_comma_hits > 0:
                hints.append("Numeric values formatted with currency symbols, commas, or %")
            elif compact_currency_hits / total < 0.5:
                hints.append("Numeric values stored as text or compact magnitudes")
        elif currency_or_comma_hits > 0:
            if word_num_hits > 0:
                hints.append("Numeric values formatted with currency symbols, commas, % or English number words (stored as text)")
            else:
                hints.append("Numeric values formatted with currency symbols, commas, or %")
        else:
            hints.append("Numeric values stored as text or mixed with invalid entries")
        _finalize_missing_hint("number")
        return "number", is_protected_id, hints

    if is_protected_id:
        _finalize_missing_hint("id")
        return "id", True, hints

    if PERSON_NAME_PATTERN.match(col_name.strip()):
        alpha_vals = [v for v in str_vals if any(ch.isalpha() for ch in v)]
        if alpha_vals:
            uniform_cnt = sum(1 for v in alpha_vals if v == v.lower() or v == v.upper())
            if uniform_cnt / len(alpha_vals) >= 0.50:
                hints.append("Person name column has uniform lowercase/uppercase casing")

    unique_ratio = len(set(str_vals)) / max(len(str_vals), 1)
    if unique_ratio <= 0.35 and len(set(str_vals)) <= 50:
        lower_groups: Dict[str, set] = {}
        for v in str_vals:
            lower_groups.setdefault(v.lower().strip(), set()).add(v)
        inconsistent_cats = sum(1 for variants in lower_groups.values() if len(variants) > 1)
        if inconsistent_cats > 0:
            hints.append(f"{inconsistent_cats} category groups have case/formatting variations")
        _finalize_missing_hint("category")
        return "category", False, hints

    _finalize_missing_hint("text")
    return "text", False, hints


def detect_currencies(series: pd.Series) -> List[str]:
    """Return sorted list of distinct currency symbols and ISO currency codes found in a series."""
    found: set = set()
    for val in series.dropna().head(1000):
        s = str(val)
        for sym in CURRENCY_SYMBOLS:
            if sym in s:
                found.add(sym)
        for cm in _CURRENCY_CODE_RE.findall(s):
            found.add(cm.upper())
    return sorted(found)


def parse_numeric_series(series: pd.Series, allow_compact_suffix: bool = True) -> pd.Series:
    """Parse numeric, formatted currency, codes, percentages, English number words, accounting parens, and K/M/B strings."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")

    mult_map = {"k": 1_000.0, "m": 1_000_000.0, "b": 1_000_000_000.0}

    def _parse_one(val: Any) -> float:
        if val is None or (isinstance(val, float) and math.isnan(val)):
            return math.nan
        if isinstance(val, (int, float, np.integer, np.floating)):
            return float(val)
        s = str(val).strip()
        if not s or is_missing_token(s.lower(), MISSING_TOKENS):
            return math.nan
        word_val = _parse_english_number(s)
        if word_val is not None:
            return word_val
        neg = False
        # Handle accounting negatives even when currency symbol or ISO code wraps parens: e.g. $(1,250.50), USD (1,250.00)
        s = _CURRENCY_CODE_RE.sub("", s).strip()
        for sym in CURRENCY_SYMBOLS:
            s = s.replace(sym, "")
        s = s.strip()
        if s.startswith("(") and s.endswith(")"):
            neg = True
            s = s[1:-1].strip()
        s = _CURRENCY_CODE_RE.sub("", s)
        s = re.sub(r"[\$\€\£\¥\₹,% ]", "", s)
        if not s:
            return math.nan
        scale = 1.0
        if allow_compact_suffix and s[-1].lower() in mult_map:
            scale = mult_map[s[-1].lower()]
            s = s[:-1].strip()
        try:
            num = float(s) * scale
            return -abs(num) if neg else num
        except ValueError:
            return math.nan

    return series.apply(_parse_one)


def _try_numeric_series(series: pd.Series) -> pd.Series:
    return parse_numeric_series(series, allow_compact_suffix=True)


def profile_dataframe(
    df: pd.DataFrame,
    max_sample_rows: int = 8,
    imputed_cells: int = 0,
    imputed_map: Optional[Dict[str, Set[Any]]] = None,
) -> DatasetProfile:
    """Build a compact statistical, pattern & semantic profile of a DataFrame."""
    row_count = int(len(df))
    col_count = int(len(df.columns))
    total_cells = max(row_count * col_count, 1)

    col_profiles: List[ColumnProfile] = []
    type_dist: Dict[str, int] = {}

    total_missing_cells = 0
    whitespace_issues = 0
    string_missing_total = 0
    type_mismatch_cols = 0
    outlier_cells = 0
    empty_cols = 0

    for col in df.columns:
        s = df[col]
        inferred_type, is_protected_id, hints = infer_column_type(s, str(col))
        type_dist[inferred_type] = type_dist.get(inferred_type, 0) + 1
        if inferred_type == "empty":
            empty_cols += 1

        is_na_mask = s.isna()
        str_series = s.astype(object).fillna("").astype(str)
        core_non_null = [v for v in str_series[~is_na_mask].str.strip().tolist() if not is_core_missing_token(v.lower())]
        preserved_none_cols = set(df.attrs.get("preserved_semantic_none_cols") or set())
        req_explicit = not (
            str(col) in preserved_none_cols or bool((imputed_map or {}).get(str(col)))
        )
        preserve_none = should_preserve_semantic_none(
            s, inferred_type, require_explicit_missing=req_explicit
        )
        col_missing_tokens = set(
            _missing_tokens_for_column(inferred_type, core_non_null, preserve_none=preserve_none)
        )

        sentinel_cands = _detect_sentinel_candidates(s, inferred_type)
        if sentinel_cands:
            col_missing_tokens |= {sc.lower() for sc in sentinel_cands}
            hints.append(f"Domain sentinel placeholders detected: {', '.join(sentinel_cands)}")

        stripped_lower = str_series.str.strip().str.lower()
        is_str_missing = (~is_na_mask) & (
            stripped_lower.isin(col_missing_tokens) | stripped_lower.str.startswith("err:")
        )
        str_missing_cnt = int(is_str_missing.sum())
        real_missing_cnt = int(is_na_mask.sum()) + str_missing_cnt

        total_missing_cells += real_missing_cnt
        string_missing_total += str_missing_cnt

        ws_cnt = int(s.dropna().apply(lambda x: isinstance(x, str) and (x != x.strip() or "  " in x)).sum())
        whitespace_issues += ws_cnt

        if any("stored as text" in h or "currency" in h or "mixed formats" in h or "Inconsistent boolean" in h for h in hints):
            type_mismatch_cols += 1

        non_null = s[~is_na_mask & ~is_str_missing]
        non_null_cnt = int(len(non_null))
        non_null_strs = non_null.astype(str).str.strip().tolist()
        unique_cnt = int(non_null.astype(str).nunique())
        cardinality_ratio = round(unique_cnt / max(non_null_cnt, 1), 4)
        samples = [to_json_safe(v) for v in non_null.head(5).tolist()]

        has_compact_currency = any("Compact currency" in h for h in hints)
        has_mixed_currencies = any("Mixed currency" in h for h in hints)
        has_internal_newlines = any("internal newline" in h for h in hints)
        has_year_range_pattern = any("year / range notation" in h for h in hints)

        placeholder_candidates: List[str] = []
        if inferred_type in {"text", "category"} and non_null_cnt > 0:
            vc_all = non_null.astype(str).str.strip().value_counts().head(15)
            for val_str, cnt in vc_all.items():
                if DOMAIN_PLACEHOLDER_PATTERN.match(val_str):
                    placeholder_candidates.append(f"{val_str} ({int(cnt)}x)")
            if placeholder_candidates:
                hints.append(f"Potential domain placeholder values: {', '.join(placeholder_candidates[:3])}")

        pattern_sigs, semantic_override = _detect_pattern_signatures(non_null_strs, str(col), inferred_type)
        semantic_hint = (
            "identifier"
            if is_protected_id
            else (semantic_override or ("year_range" if has_year_range_pattern else inferred_type))
        )

        min_val = max_val = mean_val = median_val = mode_val = std_val = skewness_val = dist_shape = None
        if non_null_cnt > 0:
            modes = non_null.mode()
            if len(modes) > 0:
                mode_val = to_json_safe(modes.iloc[0])

        if inferred_type == "number":
            num_s = _try_numeric_series(s).dropna()
            if sentinel_cands:
                sent_floats = {float(sc) for sc in sentinel_cands}
                num_s = num_s[~num_s.isin(sent_floats)]
            if len(num_s) > 0:
                min_val = to_json_safe(num_s.min())
                max_val = to_json_safe(num_s.max())
                mean_val = round(float(num_s.mean()), 4)
                median_val = round(float(num_s.median()), 4)
                std_val = round(float(num_s.std(ddof=0)), 4) if len(num_s) > 1 else 0.0
                if len(num_s) >= 3 and std_val > 0:
                    skew_raw = float(num_s.skew())
                    if not math.isnan(skew_raw) and not math.isinf(skew_raw):
                        skewness_val = round(skew_raw, 3)
                        if abs(skew_raw) < 0.5:
                            dist_shape = "symmetric"
                        elif abs(skew_raw) < 1.0:
                            dist_shape = "right-skewed" if skew_raw > 0 else "left-skewed"
                        else:
                            dist_shape = "highly-right-skewed" if skew_raw > 0 else "highly-left-skewed"

                if len(num_s) >= 8:
                    obs_num_s = num_s
                    imp_labels = (imputed_map or {}).get(str(col))
                    if imp_labels:
                        obs_idx = [idx for idx in num_s.index if str(idx) not in imp_labels]
                        if len(obs_idx) >= 8:
                            obs_num_s = num_s.loc[obs_idx]
                    q1 = float(obs_num_s.quantile(0.25))
                    q3 = float(obs_num_s.quantile(0.75))
                    iqr = q3 - q1
                    if iqr > 0:
                        outliers = int(((obs_num_s < q1 - 1.5 * iqr) | (obs_num_s > q3 + 1.5 * iqr)).sum())
                        if outliers > 0:
                            outlier_cells += outliers
                            hints.append(f"{outliers} potential IQR outliers detected")

        vc = non_null.astype(str).value_counts().head(5)
        top_vals = [{"value": to_json_safe(k), "count": int(v)} for k, v in vc.items()]

        col_profiles.append(
            ColumnProfile(
                name=str(col),
                dtype=inferred_type,
                semantic_hint=semantic_hint,
                is_protected_id=is_protected_id,
                non_null_count=row_count - real_missing_cnt,
                missing_count=real_missing_cnt,
                missing_pct=round((real_missing_cnt / max(row_count, 1)) * 100, 2),
                string_missing_tokens=str_missing_cnt,
                unique_count=unique_cnt,
                cardinality_ratio=cardinality_ratio,
                sample_values=samples,
                min_value=min_val,
                max_value=max_val,
                mean_value=mean_val,
                median_value=median_val,
                mode_value=mode_val,
                std_value=std_val,
                skewness=skewness_val,
                distribution_shape=dist_shape,
                has_compact_currency=has_compact_currency,
                has_mixed_currencies=has_mixed_currencies,
                has_internal_newlines=has_internal_newlines,
                has_year_range_pattern=has_year_range_pattern,
                domain_placeholder_candidates=placeholder_candidates,
                sentinel_placeholders=sentinel_cands,
                pattern_signatures=pattern_sigs,
                top_values=top_vals,
                anomaly_hints=hints,
            )
        )

    dup_rows = int(df.duplicated().sum()) if row_count > 0 else 0
    empty_rows = int(df.isna().all(axis=1).sum()) if row_count > 0 else 0

    missing_pct = round((total_missing_cells / total_cells) * 100, 2)
    effective_missing_pct = ((total_missing_cells + 0.35 * max(0, imputed_cells)) / total_cells) * 100

    penalty = 0.0
    penalty += min(35.0, effective_missing_pct * 1.1)
    penalty += min(20.0, (dup_rows / max(row_count, 1)) * 100 * 0.8)
    penalty += min(12.0, (whitespace_issues / total_cells) * 100 * 1.5)
    penalty += min(12.0, (string_missing_total / total_cells) * 100 * 2.0)
    penalty += min(15.0, (type_mismatch_cols / max(col_count, 1)) * 25.0)
    penalty += min(6.0, empty_cols * 3.0 + (empty_rows / max(row_count, 1)) * 20.0)
    penalty += min(8.0, (outlier_cells / total_cells) * 100 * 0.6)
    score = round(max(0.0, min(100.0, 100.0 - penalty)), 1)

    sample_rows = [
        {str(k): to_json_safe(v) for k, v in row.items()}
        for row in df.head(max_sample_rows).to_dict(orient="records")
    ]

    metrics = QualityMetrics(
        row_count=row_count,
        column_count=col_count,
        total_cells=row_count * col_count,
        missing_cells=total_missing_cells,
        missing_pct=missing_pct,
        duplicate_rows=dup_rows,
        empty_rows=empty_rows,
        empty_columns=empty_cols,
        whitespace_issues=whitespace_issues,
        inconsistent_missing_tokens=string_missing_total,
        type_mismatch_columns=type_mismatch_cols,
        outlier_cells=outlier_cells,
        data_quality_score=score,
        type_distribution=type_dist,
    )

    correlation_hints: List[Dict[str, Any]] = []
    num_cols_for_corr = [cp.name for cp in col_profiles if cp.dtype == "number" and not cp.is_protected_id]
    if len(num_cols_for_corr) >= 2 and row_count >= 5:
        num_df = pd.DataFrame({c: _try_numeric_series(df[c]) for c in num_cols_for_corr[:12]})
        corr_mat = num_df.corr()
        cols_c = list(corr_mat.columns)
        for i in range(len(cols_c)):
            for j in range(i + 1, len(cols_c)):
                r_val = corr_mat.iloc[i, j]
                if pd.notna(r_val) and abs(float(r_val)) >= 0.25:
                    correlation_hints.append(
                        {"col_a": cols_c[i], "col_b": cols_c[j], "pearson_r": round(float(r_val), 3)}
                    )
        correlation_hints.sort(key=lambda x: abs(x["pearson_r"]), reverse=True)
        correlation_hints = correlation_hints[:8]

    missingness_patterns: List[str] = []
    high_miss = [cp for cp in col_profiles if cp.missing_pct >= 50.0]
    for cp in high_miss:
        missingness_patterns.append(
            f"Column '{cp.name}' has {cp.missing_pct}% missing values (excessive missingness — preserve null unless reliable domain inference exists)"
        )
    mod_miss = [cp.name for cp in col_profiles if 1.0 <= cp.missing_pct < 95.0]
    if len(mod_miss) >= 2 and row_count > 0:
        for i in range(len(mod_miss)):
            for j in range(i + 1, len(mod_miss)):
                ca, cb = mod_miss[i], mod_miss[j]
                ma, mb = df[ca].isna(), df[cb].isna()
                both = int((ma & mb).sum())
                either = int((ma | mb).sum())
                if both >= 5 and either > 0 and (both / either) >= 0.8:
                    missingness_patterns.append(
                        f"Columns '{ca}' and '{cb}' co-occur as missing on {both:,} rows ({round(both / either * 100, 1)}% overlap)"
                    )

    return DatasetProfile(
        row_count=row_count,
        column_count=col_count,
        columns=col_profiles,
        quality=metrics,
        correlation_hints=correlation_hints,
        missingness_patterns=missingness_patterns[:8],
        sample_rows=sample_rows,
    )


def _is_ordered_subsequence(short_s: str, long_s: str) -> bool:
    """Return True if every char of short_s appears in order inside long_s."""
    it = iter(long_s)
    return all(ch in it for ch in short_s)


def _is_abbreviation_pair(short_val: str, canonical_val: str) -> bool:
    """Identify high-confidence abbreviation/shorthand -> full label pairs within a column."""
    s_raw = short_val.strip()
    c_raw = canonical_val.strip()
    if not s_raw or not c_raw or len(s_raw) >= len(c_raw):
        return False

    s_lower = s_raw.lower()
    c_lower = c_raw.lower()
    if s_lower == c_lower:
        return False

    non_abbrev = {"yes", "no", "true", "false", "null", "none", "n/a", "na", "ok", "id", "all", "other"}
    if s_lower in non_abbrev:
        return False

    s_norm = re.sub(r"[\s._&-]+", "", s_lower)
    c_norm = re.sub(r"[\s._&-]+", "", c_lower)
    if len(s_norm) < 2 or len(s_norm) > 6 or sum(ch.isalpha() for ch in s_norm) < 2:
        return False
    if len(c_raw) < 6 or len(c_raw) < len(s_raw) + 2:
        return False

    # Do not treat a standalone prefix word of a multi-word category as an abbreviation (e.g. "Sales" -> "Sales Ops")
    if re.match(rf"^{re.escape(s_lower)}[\s/&_-]+", c_lower):
        return False

    c_words = [re.sub(r"[^a-z]", "", w) for w in re.split(r"[\s/\-]+", c_lower) if re.sub(r"[^a-z]", "", w)]
    s_words = [re.sub(r"[^a-z]", "", w) for w in re.split(r"[\s/\-]+", s_lower) if re.sub(r"[^a-z]", "", w)]

    # 1. Single-word prefix or consonant-skeleton expansion (e.g., eng->Engineering, mktg->Marketing, ops->Operations)
    if len(s_words) == 1 and len(c_words) == 1 and len(s_norm) >= 3:
        sw = s_words[0]
        cw = c_words[0]
        if cw.startswith(sw) and len(cw) >= len(sw) + 3:
            return True
        if (
            len(cw) >= len(sw) + 3
            and sw[0] == cw[0]
            and _is_ordered_subsequence(sw, cw)
            and (sw[-1] == cw[-1] or sw[:3] == cw[:3])
        ):
            return True

    # 2. Multi-word initials expansion (e.g., HR->Human Resources, R&D->Research & Development, QA->Quality Assurance)
    if len(c_words) >= 2:
        significant_words = [w for w in c_words if w not in {"of", "the", "for", "and", "in", "on"}]
        initials_full = "".join(w[0] for w in c_words if w)
        initials_sig = "".join(w[0] for w in significant_words if w)
        raw_amp_tokens = [t for t in re.split(r"\s+", c_lower) if t]
        initials_with_amp = "".join("&" if t == "&" else (re.sub(r"[^a-z]", "", t)[:1]) for t in raw_amp_tokens)
        if s_norm in {initials_full, initials_sig} or (
            "&" in s_lower and s_lower.replace(" ", "") == initials_with_amp
        ):
            return True

    # 3. Parallel multi-token abbreviations (e.g., "Cust Svc" -> "Customer Service")
    if len(s_words) >= 2 and len(s_words) == len(c_words):
        if all(
            (cw == sw or (cw.startswith(sw) and len(cw) >= len(sw) + 1) or (len(sw) >= 3 and _is_ordered_subsequence(sw, cw) and sw[0] == cw[0]))
            for sw, cw in zip(s_words, c_words)
        ) and any(len(cw) > len(sw) + 1 for sw, cw in zip(s_words, c_words)):
            return True

    return False


def detect_abbreviation_suggestions(
    df: pd.DataFrame,
    profile: Optional[DatasetProfile] = None,
    protected_columns: Optional[Set[str]] = None,
    dismissed_ids: Optional[Set[str]] = None,
) -> List[Dict[str, Any]]:
    """Detect high-confidence short abbreviation -> full label pairs within categorical columns without mutating df."""
    if df.empty:
        return []
    prof = profile or profile_dataframe(df, max_sample_rows=0)
    protected = protected_columns or set()
    dismissed = dismissed_ids or set()

    skip_semantics = {
        "identifier",
        "phone",
        "email",
        "url",
        "address",
        "date",
        "year_range",
        "person_name",
        "country",
        "composite_measurement",
    }
    suggestions: List[Dict[str, Any]] = []

    for cp in prof.columns:
        col = cp.name
        if col not in df.columns:
            continue
        if (
            cp.is_protected_id
            or col in protected
            or cp.dtype not in {"category", "text"}
            or cp.has_mixed_currencies
            or cp.has_compact_currency
            or cp.semantic_hint in skip_semantics
            or cp.unique_count < 2
            or cp.unique_count > 200
            or (cp.unique_count >= 15 and cp.cardinality_ratio > 0.65)
        ):
            continue

        # Aggregate values case-insensitively to avoid duplicate suggestions per casing variant,
        # while tracking exact most common display spelling & 1-based row numbers.
        series = df[col]
        groups: Dict[str, Dict[str, Any]] = {}
        for pos_idx, raw_val in enumerate(series.tolist()):
            if pd.isna(raw_val):
                continue
            s_val = str(raw_val).strip()
            if not s_val or s_val.lower() in MISSING_TOKENS:
                continue
            key = s_val.lower()
            entry = groups.get(key)
            if entry is None:
                entry = {"variants": Counter(), "rows": [], "count": 0}
                groups[key] = entry
            entry["variants"][s_val] += 1
            entry["count"] += 1
            if len(entry["rows"]) < 5:
                entry["rows"].append(pos_idx + 1)

        if len(groups) < 2:
            continue

        canonical_rep = {k: v["variants"].most_common(1)[0][0] for k, v in groups.items()}
        for short_key, short_info in groups.items():
            short_rep = canonical_rep[short_key]
            if len(short_rep) > 6:
                continue
            matches = [
                (canon_key, canonical_rep[canon_key], groups[canon_key]["count"])
                for canon_key in groups
                if canon_key != short_key and _is_abbreviation_pair(short_rep, canonical_rep[canon_key])
            ]
            if len(matches) != 1:
                continue
            _, canon_rep, canon_count = matches[0]
            # Prefer suggesting expansion toward an established longer value
            if canon_count < 1:
                continue
            sug_id = f"{col}::{short_rep}::{canon_rep}"
            if sug_id in dismissed:
                continue
            suggestions.append(
                {
                    "id": sug_id,
                    "column": col,
                    "short_value": short_rep,
                    "canonical_value": canon_rep,
                    "affected_rows": int(short_info["count"]),
                    "sample_rows": list(short_info["rows"]),
                }
            )

    suggestions.sort(key=lambda item: (-int(item["affected_rows"]), str(item["column"]), str(item["short_value"])))
    return suggestions[:20]
