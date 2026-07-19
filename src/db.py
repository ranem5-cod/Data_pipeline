"""DuckDB integration: load papers + embeddings, run hybrid SQL+vector queries."""

from __future__ import annotations

import numpy as np
import pandas as pd
import duckdb

from .embed import generate_embeddings


def load_to_duckdb(
    df: pd.DataFrame,
    db_path: str = ":memory:",
    table: str = "papers",
) -> duckdb.DuckDBPyConnection:
    """Create a DuckDB connection and load `df` into `table`.

    Embeddings are passed through as a list column; DuckDB infers them as
    DOUBLE[] (variable-length list of doubles).
    """
    conn = duckdb.connect(db_path)
    df = df.copy()
    if "embedding" in df.columns:
        df["embedding"] = df["embedding"].apply(
            lambda x: x.tolist() if isinstance(x, np.ndarray) else x
        )
    conn.register("df_in", df)
    conn.execute(f"CREATE OR REPLACE TABLE {table} AS SELECT * FROM df_in")
    conn.unregister("df_in")
    return conn


def run_query(conn: duckdb.DuckDBPyConnection, sql: str) -> pd.DataFrame:
    """Execute an arbitrary SQL query and return a DataFrame."""
    return conn.execute(sql).fetchdf()


def hybrid_search(
    conn: duckdb.DuckDBPyConnection,
    query_text: str,
    sql_filter: str = "TRUE",
    top_k: int = 5,
    table: str = "papers",
) -> pd.DataFrame:
    """SQL-filter then rank by cosine similarity to `query_text`.

    Example:
        hybrid_search(
            conn,
            "transformer scaling laws",
            sql_filter="year BETWEEN 2022 AND 2024 AND citations >= 100",
            top_k=10,
        )
    """
    candidates = run_query(
        conn,
        f"SELECT paper_id, title, abstract, embedding FROM {table} WHERE {sql_filter}",
    )
    if candidates.empty:
        return candidates

    embs = np.array(candidates["embedding"].tolist(), dtype=np.float32)
    query_emb = generate_embeddings([query_text], show_progress_bar=False)[0]

    a = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-12)
    b = query_emb / (np.linalg.norm(query_emb) + 1e-12)
    scores = a @ b

    candidates = candidates.assign(similarity=scores).drop(columns=["embedding"])
    return candidates.sort_values("similarity", ascending=False).head(top_k).reset_index(drop=True)
