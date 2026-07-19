"""Join venue metadata onto papers and add derived fields."""

from __future__ import annotations

import pandas as pd

METADATA_FIELDS = [
    "founded_year",
    "host_country",
    "acceptance_rate_pct",
    "track_focus",
    "is_open_access",
    "proceedings_id",
]


def _tier_label(acceptance_rate_pct) -> str:
    """Bucket acceptance rate into a venue-tier label.

    Low acceptance rate → more selective → higher tier.
    """
    if pd.isna(acceptance_rate_pct):
        return "Unknown"
    rate = float(acceptance_rate_pct)
    if rate < 20.0:
        return "Top-Tier"
    if rate <= 30.0:
        return "Strong"
    return "Open"


def enrich_with_metadata(df: pd.DataFrame, metadata: dict) -> pd.DataFrame:
    """Left-join venue metadata onto the paper dataframe and add derived fields.

    Derived fields:
      - venue_age: published_date.year - founded_year (None if either missing)
      - venue_tier_label: 'Top-Tier'/'Strong'/'Open' based on acceptance_rate_pct
    """
    meta_df = pd.DataFrame.from_dict(metadata, orient="index").reset_index()
    meta_df = meta_df.rename(columns={"index": "venue_name"})

    out = df.merge(meta_df, on="venue_name", how="left")

    out["venue_age"] = (
        out["published_date"].dt.year - out["founded_year"]
    ).astype("Int64")

    out["venue_tier_label"] = out["acceptance_rate_pct"].apply(_tier_label)

    return out
