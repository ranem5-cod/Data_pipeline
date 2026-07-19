# Papers Pipeline — ML Research ETL

Cleans 500 messy ML-paper records, enriches them with venue metadata, generates
sentence-transformer embeddings, loads everything into DuckDB, and exports a
filtered CSV of top-tier-venue papers from 2022–2024 with citations ≥ 100.

## Requirements

- Python 3.9+
- ~500MB free disk for the venv (torch + sentence-transformers)
- Internet on first run (downloads `all-MiniLM-L6-v2`, ~90MB, cached to `~/.cache/huggingface/`)

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run the pipeline

```bash
python -m src.pipeline
```

This produces `output/top_papers_enriched.csv`.

## Run the tests

```bash
pytest tests/
```

Tests cover citation parsing, date normalization, track mapping, and
fuzzy venue resolution (aliases, year suffixes, case, near-misses).

## Example: semantic search

```python
from src.pipeline import build_enriched_dataset
from src.search import find_similar_papers
import numpy as np

df = build_enriched_dataset()
embs = np.array(df["embedding"].tolist())
ids = df["paper_id"].tolist()

for pid, score in find_similar_papers("scaling laws for transformers", embs, ids, top_k=5):
    print(pid, round(score, 3))
```

## Example: DuckDB hybrid search (SQL filter + vector ranking)

```python
from src.db import load_to_duckdb, hybrid_search

conn = load_to_duckdb(df)
results = hybrid_search(
    conn,
    query_text="retrieval augmented generation",
    sql_filter="track='NLP' AND year BETWEEN 2022 AND 2024 AND citations > 500",
    top_k=5,
)
print(results[["paper_id", "title", "similarity"]])
```

## Project layout

```
src/clean.py     citation / date / track / venue-name cleaning
src/enrich.py    metadata join + derived fields (venue_age, venue_tier_label)
src/embed.py     sentence-transformers wrapper (all-MiniLM-L6-v2)
src/search.py    cosine similarity + per-row top-k
src/db.py        DuckDB load + hybrid SQL+vector query
src/pipeline.py  end-to-end orchestrator (entry point)
tests/           pytest unit tests for cleaning functions
data/            input CSV + JSON
output/          generated top_papers_enriched.csv
```
