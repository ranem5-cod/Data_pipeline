"""Sentence-transformer embedding generation."""

from __future__ import annotations

from functools import lru_cache
from typing import Iterable

import numpy as np

DEFAULT_MODEL = "all-MiniLM-L6-v2"


@lru_cache(maxsize=4)
def get_model(model_name: str = DEFAULT_MODEL):
    """Lazy-load and cache the sentence-transformer model.

    Imported lazily so importing this module is cheap; the model itself
    is ~90MB and downloads on first use.
    """
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def generate_embeddings(
    texts: Iterable[str],
    model_name: str = DEFAULT_MODEL,
    batch_size: int = 64,
    show_progress_bar: bool = True,
) -> np.ndarray:
    """Encode a list of texts into a (n, dim) float32 array.

    Empty/None entries are encoded as a zero vector to keep array indexing
    aligned with the source dataframe. Cosine similarity against a zero
    vector is undefined; we filter those rows out at search time if needed.
    """
    model = get_model(model_name)
    cleaned = [t if isinstance(t, str) and t.strip() else "" for t in texts]
    embeddings = model.encode(
        cleaned,
        batch_size=batch_size,
        show_progress_bar=show_progress_bar,
        convert_to_numpy=True,
        normalize_embeddings=False,
    ).astype(np.float32)
    return embeddings
