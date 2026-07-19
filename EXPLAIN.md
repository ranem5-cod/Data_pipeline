# EXPLAIN: design decisions and trade-offs

## Approach

Five small modules, one orchestrator: `clean → enrich → embed → load → filter → export`.
Each cleaning function is a pure transform on a single value, which makes them
trivial to unit-test and easy to reuse if the schema changes.

## Citation cleaning

`clean_citations` handles every observed format with one parser:

- Strips approximation prefixes: `~`, `about`, `around`, `approx`, `approximately`.
- Strips the `cited` prefix and `times` suffix (so `"cited 3,436 times" → 3436`).
- Removes commas, then matches `<number><optional suffix>` where the suffix
  may be `k`/`thousand` or `m`/`million`. (Citations rarely hit billions; we
  omit `b` deliberately to keep the parser tight.)
- Splits on `-` for ranges (`"800-1200" → 1000` midpoint).
- Null tokens (`""`, `nan`, `N/A`, `unknown`, `Not disclosed`) → `0`.
- Anything that fails to parse logs a warning and returns `0` — losing one
  noisy row is better than crashing a 500-row pipeline.

I picked `0` (rather than `NaN`) so the downstream SQL filter
(`citations >= 100`) is well-typed and excludes failed rows automatically.

## Date normalization

The trickiest call was disambiguating `02/23/2023` vs `23-08-2023`. The
convention used here:

- **slash-separated → US (MM/DD/YYYY)**
- **dash-separated DD-MM-YYYY → EU (dayfirst)**

I also added three month-precision formats (`"May 2023"`, `"2023 May"`,
`"2023/05"`) that the yipit project didn't need. These snap to day 1 of the
month, which is the right call for paper publication dates where the exact
day is often unrecorded (preprint date vs camera-ready vs conference date).

The parser tries explicit `strptime` formats in order, then the slash and
dash rules, then a permissive fallback. Unparseable rows return `None` and
are dropped from the pipeline.

## Track taxonomy

Seven canonical buckets: `CORE_ML`, `NLP`, `CV`, `RL`, `THEORY`, `IR`,
`DATA_MINING`. The mapping is in `TRACK_TAXONOMY` in `clean.py`; unknown
tracks collapse to `OTHER`, nulls to `UNKNOWN`. I kept the bucket count
small because the final export filter doesn't currently use track — it
filters on venue + year + citations — so over-splitting would add code with
no payoff. The track column is still useful for ad-hoc hybrid-search
filters (`track='NLP' AND citations > 500`).

## Venue name validation

Four-layer resolution: strip year suffix → exact lookup → alias dict →
case-insensitive `difflib.get_close_matches` at 0.85 threshold.

The year-suffix strip is the one piece that yipit doesn't have. Venue names
in the wild often carry the conference year — `"ICLR'22"`, `"CVPR 2023"`,
`"ICML-2024"` — and stripping that before resolution lets the alias dict
and exact lookup do their job without 50 redundant entries per venue.

Aliases cover the long-form names (`"Neural Information Processing Systems" → NeurIPS`)
and the one historical rename (`NIPS → NeurIPS`). Fuzzy matching catches
typos like `NeurIps`.

## Embedding model

`all-MiniLM-L6-v2` — 90MB, 384-d, fast on CPU/MPS. Standard "good enough"
baseline for short English text. For 500 short abstracts the entire encode
runs in <2s on Apple Silicon.

I concatenate `title + " " + abstract` because the title carries the
highest-density signal but abstracts add disambiguating context (a paper
titled "Scaling Laws" could be about LMs, GNNs, or RL — the abstract
disambiguates).

## DuckDB integration

Embeddings are stored as `DOUBLE[]` (DuckDB's variable-length list type).
SQL-side similarity is possible via `array_cosine_similarity` in DuckDB ≥
0.10, but I deliberately compute cosine in Python after the SQL filter —
single code path that works across DuckDB versions and avoids serializing
the query embedding into SQL string form. Hybrid search uses SQL to narrow
candidates (cheap) then vector ranking on the survivors (small).

## Top-tier venue list

The export filter uses a hand-picked `TOP_TIER_VENUES` set in `pipeline.py`
rather than thresholding on `acceptance_rate_pct`. Reasoning: acceptance
rate is one signal of tier, but a venue can have a low acceptance rate
without being a top ML venue (e.g. a small specialized workshop). For a
"top ML papers" export, naming the venues explicitly is the right call.
The `venue_tier_label` derived field still uses acceptance rate, so
downstream consumers who want the rate-based bucket can use that.

## Trade-offs

- **Pairwise top-3** is `O(n² · d)` — fine at n=500 (~75M float ops, <1s).
  Above ~10K rows I'd switch to FAISS/HNSW or DuckDB's vector functions
  with HNSW indexing.
- **Embedding cache**: the pipeline re-encodes every run. For a real
  recurring job I'd hash `(paper_id, title+abstract)` and cache embeddings
  to a parquet file keyed by hash.
- **Failed citation rows → 0**: this silently understates true citations.
  Acceptable for the citation-threshold filter because anything that fails
  to parse is excluded from the "≥ 100 citations" filter anyway. If a
  downstream analytic needs to distinguish "0 citations" from "unparseable",
  switch the return type to `Optional[int]`.
- **Year-only dates snap to day 1**: `clean_date("May 2023") → 2023-05-01`.
  This is fine for year-window filters but slightly misleading for any
  same-month sort.

## What I'd do with more time

- **Schema validation** with Pydantic on inputs and outputs.
- **Persist the DuckDB file** instead of `:memory:` so downstream tools can
  query without re-running the pipeline.
- **Incremental loads**: track an `ingested_at` timestamp per paper and
  skip re-embedding rows that haven't changed.
- **Real citation source**: replace the synthetic citation field with a
  Semantic Scholar API lookup keyed by title + first author.
