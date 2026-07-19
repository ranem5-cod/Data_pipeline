"""Unit tests for the cleaning functions."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.clean import (
    clean_citations,
    clean_date,
    normalize_track,
    validate_venue,
)


# --- citations --------------------------------------------------------------

@pytest.mark.parametrize("raw, expected", [
    ("", 0),
    (None, 0),
    (np.nan, 0),
    ("N/A", 0),
    ("Not disclosed", 0),
    ("unknown", 0),
    ("none", 0),
    # plain ints
    ("0", 0),
    ("123", 123),
    ("5,674", 5_674),
    ("3100", 3100),
    # approximations
    ("~500", 500),
    ("about 1200", 1200),
    ("approximately 800", 800),
    ("approx 250", 250),
    # k/M suffixes
    ("1.2k", 1_200),
    ("3.5K", 3_500),
    ("2M", 2_000_000),
    # ranges → midpoint
    ("800-1200", 1000),
    ("100-300", 200),
    # "cited X times"
    ("cited 3,436 times", 3_436),
    ("cited 100 times", 100),
])
def test_clean_citations(raw, expected):
    assert clean_citations(raw) == expected


# --- dates ------------------------------------------------------------------

@pytest.mark.parametrize("raw, expected", [
    ("2022-02-17", pd.Timestamp("2022-02-17")),
    ("2021-09-11T00:00:00Z", pd.Timestamp("2021-09-11")),
    ("02/23/2023", pd.Timestamp("2023-02-23")),     # MM/DD/YYYY
    ("12/28/2021", pd.Timestamp("2021-12-28")),
    ("23-08-2023", pd.Timestamp("2023-08-23")),     # DD-MM-YYYY
    ("29-06-2020", pd.Timestamp("2020-06-29")),
    ("21 Feb 2020", pd.Timestamp("2020-02-21")),
    ("May 2023", pd.Timestamp("2023-05-01")),       # month-year
    ("2023 May", pd.Timestamp("2023-05-01")),
    ("2023/05", pd.Timestamp("2023-05-01")),
])
def test_clean_date_valid(raw, expected):
    assert clean_date(raw) == expected


@pytest.mark.parametrize("raw", ["", None, "not a date", np.nan, "unknown"])
def test_clean_date_invalid(raw):
    assert clean_date(raw) is None


# --- tracks -----------------------------------------------------------------

@pytest.mark.parametrize("raw, expected", [
    ("Machine Learning", "CORE_ML"),
    ("ML", "CORE_ML"),
    ("Deep Learning", "CORE_ML"),
    ("NLP", "NLP"),
    ("Natural Language Processing", "NLP"),
    ("Computer Vision", "CV"),
    ("CV", "CV"),
    ("Reinforcement Learning", "RL"),
    ("RL", "RL"),
    ("Learning Theory", "THEORY"),
    ("Theoretical ML", "THEORY"),
    ("Information Retrieval", "IR"),
    ("Data Mining", "DATA_MINING"),
    ("Quantum Computing", "OTHER"),
    ("Robotics", "OTHER"),
    (None, "UNKNOWN"),
    ("", "UNKNOWN"),
])
def test_normalize_track(raw, expected):
    assert normalize_track(raw) == expected


# --- venue validation -------------------------------------------------------

@pytest.fixture(scope="module")
def metadata():
    path = Path(__file__).resolve().parent.parent / "data" / "venue_metadata.json"
    with open(path) as f:
        return json.load(f)


def test_validate_venue_exact(metadata):
    name, fuzzy = validate_venue("NeurIPS", metadata)
    assert name == "NeurIPS"
    assert fuzzy is False


def test_validate_venue_alias(metadata):
    name, fuzzy = validate_venue("NIPS", metadata)
    assert name == "NeurIPS"
    assert fuzzy is False


def test_validate_venue_long_name_alias(metadata):
    name, fuzzy = validate_venue("Neural Information Processing Systems", metadata)
    assert name == "NeurIPS"


def test_validate_venue_year_suffix(metadata):
    # "ICLR'22" should strip to ICLR
    name, _ = validate_venue("ICLR'22", metadata)
    assert name == "ICLR"
    # "CVPR 2023" should strip to CVPR
    name, _ = validate_venue("CVPR 2023", metadata)
    assert name == "CVPR"


def test_validate_venue_case_insensitive(metadata):
    name, _ = validate_venue("icml", metadata)
    assert name == "ICML"
    name, _ = validate_venue("cvpr", metadata)
    assert name == "CVPR"


def test_validate_venue_fuzzy(metadata):
    # Slight misspelling
    name, fuzzy = validate_venue("NeurIps", metadata)
    assert name == "NeurIPS"


def test_validate_venue_unknown(metadata):
    name, fuzzy = validate_venue("WorkshopX", metadata)
    assert name is None
    assert fuzzy is False
