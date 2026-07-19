"""End-to-end pipeline: clean → enrich → embed → load → filter → export."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from .clean import (
    add_date_parts,
    clean_citations,
    clean_date,
    normalize_track,
    validate_venue,
)
from .db import load_to_duckdb, run_query
from .embed import generate_embeddings
from .enrich import enrich_with_metadata
from .search import top_k_similar_per_row

log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "output"

# Venues considered "top-tier" for the final export filter.
TOP_TIER_VENUES = {"NeurIPS", "ICML", "ICLR", "CVPR", "ACL", "EMNLP", "AAAI", "IJCAI", "JMLR"}

OUTPUT_COLUMNS = [
    "paper_id", "title", "venue_name", "published_date", "track",
    "citations", "abstract", "pdf_url", "host_country", "founded_year",
    "acceptance_rate_pct", "track_focus", "is_open_access", "proceedings_id",
    "venue_age", "venue_tier_label", "embedding", "top_similar_papers",
]


def load_inputs(data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, dict]:
    """Read the CSV (UTF-8) and the venue metadata JSON."""
    df = pd.read_csv(data_dir / "ml_papers.csv", encoding="utf-8")
    with open(data_dir / "venue_metadata.json") as f:
        metadata = json.load(f)
    log.info("loaded %d papers, %d venues", len(df), len(metadata))
    return df, metadata


def clean_papers(df: pd.DataFrame, metadata: dict) -> pd.DataFrame:
    """Apply all column-level cleaning. Drops rows with unmatched venues."""
    df = df.copy()
    df["citations"] = df["citations"].apply(clean_citations)
    df["published_date"] = df["published_date"].apply(clean_date)
    df["track"] = df["track"].apply(normalize_track)

    resolved = df["venue_name"].apply(lambda n: validate_venue(n, metadata))
    df["venue_name"] = [r[0] for r in resolved]
    df["venue_was_fuzzy_matched"] = [r[1] for r in resolved]

    unmatched = df["venue_name"].isna().sum()
    if unmatched:
        log.warning("dropping %d rows with unresolved venue names", unmatched)
    df = df[df["venue_name"].notna()].copy()

    invalid_dates = df["published_date"].isna().sum()
    if invalid_dates:
        log.warning("dropping %d rows with unparseable dates", invalid_dates)
    df = df[df["published_date"].notna()].copy()

    return add_date_parts(df)


def build_enriched_dataset(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Run cleaning + enrichment + embeddings + per-row top-3 similar."""
    df, metadata = load_inputs(data_dir)
    df = clean_papers(df, metadata)
    df = enrich_with_metadata(df, metadata)

    df["abstract"] = df["abstract"].fillna("")
    df["title"] = df["title"].fillna("")
    texts = (df["title"] + " " + df["abstract"]).tolist()
    embeddings = generate_embeddings(texts)
    df["embedding"] = list(embeddings)

    df["top_similar_papers"] = top_k_similar_per_row(
        embeddings, df["paper_id"].tolist(), k=3
    )
    return df


def export_top_papers(
    df: pd.DataFrame,
    out_path: Path,
    min_citations: int = 100,
    year_range: tuple[int, int] = (2022, 2024),
) -> pd.DataFrame:
    """Filter via DuckDB to top-tier-venue papers in the citation+year window.

    Filter logic:
      - venue_name IN TOP_TIER_VENUES
      - year BETWEEN year_range[0] AND year_range[1]
      - citations >= min_citations
    """
    conn = load_to_duckdb(df)
    venue_list = ", ".join(f"'{v}'" for v in sorted(TOP_TIER_VENUES))
    sql = f"""
        SELECT *
        FROM papers
        WHERE venue_name IN ({venue_list})
          AND year BETWEEN {year_range[0]} AND {year_range[1]}
          AND citations >= {min_citations}
        ORDER BY citations DESC, published_date DESC
    """
    filtered = run_query(conn, sql)
    log.info("filtered to %d top-tier papers", len(filtered))

    out_df = filtered[OUTPUT_COLUMNS].copy()
    # DuckDB returns list/array columns as numpy arrays; coerce to plain Python
    # lists so the CSV renders with commas rather than numpy's no-comma repr.
    out_df["top_similar_papers"] = out_df["top_similar_papers"].apply(list)
    out_df["embedding"] = out_df["embedding"].apply(list)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    log.info("wrote %s", out_path)
    return out_df


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    df = build_enriched_dataset()
    export_top_papers(df, OUTPUT_DIR / "top_papers_enriched.csv")


if __name__ == "__main__":
    main()
