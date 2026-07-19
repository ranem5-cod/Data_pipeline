"""Cleaning functions for the messy ml_papers dataset."""

from __future__ import annotations

import logging
import re
from difflib import get_close_matches
from typing import Optional

import pandas as pd

log = logging.getLogger(__name__)

NULL_TOKENS = {"", "n/a", "not disclosed", "nan", "none", "null", "unknown"}

# Magnitude suffixes for citation counts (e.g. "1.2k", "3M").
MAGNITUDE = {
    "k": 1_000,
    "thousand": 1_000,
    "m": 1_000_000,
    "million": 1_000_000,
}


def _parse_single_count(part: str) -> int:
    """Parse one side of a (possibly range) citation string into an int."""
    s = part.strip().lower()

    # Strip common prefixes/decorations: "~", "approx", "approximately", "about",
    # "cited", "times".
    s = re.sub(r"^(approx(imately)?|about|around)\s+", "", s)
    s = re.sub(r"^cited\s+", "", s)
    s = re.sub(r"\s+times$", "", s)
    s = s.replace("~", "").strip()

    # Remove commas in numbers
    s = s.replace(",", "").strip()

    m = re.match(r"^([0-9]*\.?[0-9]+)\s*([a-zA-Z]+)?$", s)
    if not m:
        raise ValueError(f"unparseable citation chunk: {part!r}")

    value = float(m.group(1))
    suffix = (m.group(2) or "").lower()
    if suffix:
        if suffix in MAGNITUDE:
            value *= MAGNITUDE[suffix]
        else:
            raise ValueError(f"unknown magnitude suffix {suffix!r} in {part!r}")

    return int(round(value))


def clean_citations(raw) -> int:
    """Parse a messy citation cell into an integer count.

    Returns 0 for nulls / "N/A" / "Not disclosed" / "unknown". Handles:
      - Plain ints with commas: "5,674"
      - Approximations: "~500", "approximately 1200", "about 800"
      - k/m suffixes: "1.2k", "3M"
      - Ranges with hyphen: "800-1200" → midpoint 1000
      - "cited X times" phrasing
    """
    if raw is None:
        return 0
    if isinstance(raw, float) and pd.isna(raw):
        return 0
    s = str(raw).strip()
    if s.lower() in NULL_TOKENS:
        return 0

    # Range: a hyphen with no leading prefix and not part of an ISO date.
    # We accept both "800-1200" and "800 - 1200".
    range_match = re.match(
        r"^\s*([0-9][0-9,]*\.?[0-9]*[a-zA-Z]?)\s*-\s*([0-9][0-9,]*\.?[0-9]*[a-zA-Z]?)\s*$",
        s,
    )
    if range_match:
        try:
            lv = _parse_single_count(range_match.group(1))
            rv = _parse_single_count(range_match.group(2))
        except ValueError as exc:
            log.warning("clean_citations: failed range %r (%s); returning 0", raw, exc)
            return 0
        return int(round((lv + rv) / 2))

    try:
        return _parse_single_count(s)
    except ValueError as exc:
        log.warning("clean_citations: failed %r (%s); returning 0", raw, exc)
        return 0


# ---------------------------------------------------------------------------
# Date normalization
# ---------------------------------------------------------------------------

# Tried in order. The first that parses wins.
_DATE_FORMATS = [
    "%Y-%m-%dT%H:%M:%SZ",
    "%Y-%m-%d",
    "%d %b %Y",        # 21 Feb 2020
    "%B %d, %Y",       # October 19, 2022
    "%b %Y",           # May 2023
    "%Y %B",           # 2023 May
    "%Y/%m",           # 2023/05
]


def clean_date(raw) -> Optional[pd.Timestamp]:
    """Parse a messy date string into a pandas Timestamp.

    Returns None for empties or unparseable values. Disambiguates:
      - slash-separated MM/DD/YYYY → US convention
      - dash-separated DD-MM-YYYY → EU convention
      - Month-only formats (e.g. "May 2023") snap to day=1
    """
    if raw is None:
        return None
    if isinstance(raw, float) and pd.isna(raw):
        return None
    s = str(raw).strip()
    if not s or s.lower() in NULL_TOKENS:
        return None

    for fmt in _DATE_FORMATS:
        try:
            return pd.Timestamp(pd.to_datetime(s, format=fmt))
        except (ValueError, TypeError):
            continue

    # Slash-separated → US convention (MM/DD/YYYY)
    if "/" in s and "-" not in s and re.match(r"^\d{1,2}/\d{1,2}/\d{4}$", s):
        try:
            return pd.Timestamp(pd.to_datetime(s, format="%m/%d/%Y"))
        except (ValueError, TypeError):
            pass

    # Dash-separated DD-MM-YYYY (we already tried ISO YYYY-MM-DD above)
    if re.match(r"^\d{1,2}-\d{1,2}-\d{4}$", s):
        try:
            return pd.Timestamp(pd.to_datetime(s, format="%d-%m-%Y"))
        except (ValueError, TypeError):
            pass

    # Last resort: pandas' permissive parser
    parsed = pd.to_datetime(s, errors="coerce")
    if pd.isna(parsed):
        log.warning("clean_date: failed %r; returning None", raw)
        return None
    return pd.Timestamp(parsed)


def add_date_parts(df: pd.DataFrame, col: str = "published_date") -> pd.DataFrame:
    """Add year, quarter, month columns derived from `col`."""
    df = df.copy()
    df["year"] = df[col].dt.year
    df["quarter"] = df[col].dt.quarter
    df["month"] = df[col].dt.month
    return df


# ---------------------------------------------------------------------------
# Track normalization
# ---------------------------------------------------------------------------

TRACK_TAXONOMY: dict[str, set[str]] = {
    "CORE_ML": {"machine learning", "ml", "core ml", "deep learning"},
    "NLP": {"nlp", "natural language processing", "computational linguistics"},
    "CV": {"cv", "computer vision", "vision"},
    "RL": {"rl", "reinforcement learning"},
    "THEORY": {"theory", "learning theory", "theoretical ml", "statistical learning"},
    "IR": {"ir", "information retrieval", "search"},
    "DATA_MINING": {"data mining", "kdd"},
}

# Reverse map built once at import.
_TRACK_LOOKUP: dict[str, str] = {
    variant: canonical
    for canonical, variants in TRACK_TAXONOMY.items()
    for variant in variants
}


def normalize_track(raw) -> str:
    """Map a free-text track to one of the canonical taxonomy keys.

    Returns 'OTHER' for unknown tracks and 'UNKNOWN' for nulls.
    """
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return "UNKNOWN"
    key = str(raw).strip().lower()
    if not key:
        return "UNKNOWN"
    return _TRACK_LOOKUP.get(key, "OTHER")


# ---------------------------------------------------------------------------
# Venue name validation
# ---------------------------------------------------------------------------

# Hand-curated aliases for shorthand that fuzzy matching wouldn't catch.
VENUE_ALIASES: dict[str, str] = {
    "nips": "NeurIPS",
    "neural information processing systems": "NeurIPS",
    "international conference on machine learning": "ICML",
    "international conference on learning representations": "ICLR",
    "computer vision and pattern recognition": "CVPR",
    "european conference on computer vision": "ECCV",
    "intl conference on computer vision": "ICCV",
    "assoc. for computational linguistics": "ACL",
    "empirical methods in nlp": "EMNLP",
    "naacl-hlt": "NAACL",
    "aaai conference": "AAAI",
    "intl joint conf on ai": "IJCAI",
    "sigkdd": "KDD",
    "knowledge discovery and data mining": "KDD",
    "thewebconf": "WWW",
    "world wide web conference": "WWW",
    "uncertainty in ai": "UAI",
    "conference on learning theory": "COLT",
    "transactions on machine learning research": "TMLR",
    "journal of machine learning research": "JMLR",
    "acm recsys": "RecSys",
    "recommender systems": "RecSys",
}

# Strip trailing year markers like "'23", " 2023", "-2023" before resolving.
_YEAR_SUFFIX = re.compile(r"\s*['\- ]\s*(\d{2}|\d{4})$")


def _strip_year_suffix(name: str) -> str:
    return _YEAR_SUFFIX.sub("", name).strip()


def validate_venue(
    name,
    metadata: dict,
    threshold: float = 0.85,
) -> tuple[Optional[str], bool]:
    """Resolve a venue name to its canonical form in the metadata.

    Returns (canonical_name_or_None, was_fuzzy_matched). Tries:
      1. Exact match against metadata keys (after stripping year suffixes)
      2. Alias dictionary (case-insensitive)
      3. Fuzzy match (difflib) above `threshold`
    """
    if name is None or (isinstance(name, float) and pd.isna(name)):
        return None, False
    raw = str(name).strip()
    if not raw:
        return None, False

    stripped = _strip_year_suffix(raw)

    if stripped in metadata:
        return stripped, False

    # Case-insensitive exact match against metadata keys
    lower_to_key = {k.lower(): k for k in metadata.keys()}
    if stripped.lower() in lower_to_key:
        return lower_to_key[stripped.lower()], False

    alias = VENUE_ALIASES.get(stripped.lower())
    if alias and alias in metadata:
        return alias, False

    # Fuzzy fallback. Compare lowercased forms but return original metadata casing.
    matches = get_close_matches(
        stripped.lower(), list(lower_to_key.keys()), n=1, cutoff=threshold
    )
    if matches:
        canonical = lower_to_key[matches[0]]
        log.info("validate_venue: fuzzy matched %r → %r", raw, canonical)
        return canonical, True

    log.warning("validate_venue: no match for %r", raw)
    return None, False
