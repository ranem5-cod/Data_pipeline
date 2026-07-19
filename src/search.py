"""Cosine-similarity search over the paper embeddings."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from .embed import generate_embeddings


def find_similar_papers(
    query_text: str,
    embeddings: np.ndarray,
    paper_ids: Sequence[str],
    top_k: int = 5,
) -> list[tuple[str, float]]:
    """Return the top-k paper IDs most similar to `query_text`.

    Each result is (paper_id, similarity_score) sorted descending.
    """
    query_emb = generate_embeddings([query_text], show_progress_bar=False)
    scores = cosine_similarity(query_emb, embeddings)[0]
    top_idx = np.argsort(-scores)[:top_k]
    return [(paper_ids[i], float(scores[i])) for i in top_idx]


def top_k_similar_per_row(
    embeddings: np.ndarray,
    paper_ids: Sequence[str],
    k: int = 3,
) -> list[list[str]]:
    """For each row, return the top-k most similar OTHER paper IDs.

    Computes the full pairwise similarity matrix once. Fine for n=500;
    swap for FAISS/HNSW above ~10K rows.
    """
    sim = cosine_similarity(embeddings)
    np.fill_diagonal(sim, -np.inf)  # exclude self
    top_idx = np.argsort(-sim, axis=1)[:, :k]
    ids = list(paper_ids)
    return [[ids[j] for j in row] for row in top_idx]
