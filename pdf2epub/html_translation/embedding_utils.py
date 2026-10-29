"""
Embedding-based translation alignment utilities.

Uses gemini-embedding-001 for cross-lingual (JP→CN) cosine similarity.
Primary method for verifier alignment coverage.
The caller may fall back to an LLM when embeddings are unavailable.
"""

import logging
import numpy as np
from typing import List, Optional

logger = logging.getLogger(__name__)

# Provider/model-specific similarity threshold; callers supply the calibrated
# value from novel configuration.
HALLUCINATION_THRESHOLD = 0.75


def cosine_similarity(a: List[float], b: List[float]) -> float:
    va, vb = np.array(a), np.array(b)
    norm_a, norm_b = np.linalg.norm(va), np.linalg.norm(vb)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(va, vb) / (norm_a * norm_b))


def compute_similarity_matrix(
    src_embeddings: List[List[float]],
    tl_embeddings: List[List[float]],
) -> np.ndarray:
    """Compute NxM cosine similarity matrix (rows=translated, cols=source)."""
    n_tl = len(tl_embeddings)
    n_src = len(src_embeddings)
    if n_tl == 0 or n_src == 0:
        return np.zeros((n_tl, n_src))
    matrix = np.zeros((n_tl, n_src))
    for i in range(n_tl):
        for j in range(n_src):
            matrix[i][j] = cosine_similarity(tl_embeddings[i], src_embeddings[j])
    return matrix


def count_ordered_matches(matrix: np.ndarray, threshold: float) -> int:
    """Longest increasing sequence of above-threshold line pairs.

    Rows are translated lines, columns are source candidates. Skipping either
    side is allowed, but matching consumes both positions exactly once.
    """
    previous = [0] * (matrix.shape[1] + 1)
    for row in matrix:
        current = [0]
        for column, similarity in enumerate(row, start=1):
            best = max(previous[column], current[column - 1])
            if similarity >= threshold:
                best = max(best, previous[column - 1] + 1)
            current.append(best)
        previous = current
    return previous[-1]


def check_alignment_embedding(
    source_window: List[str],
    translated_window: List[str],
    llm_client,
    embedding_provider: str = "gemini",
    embedding_model: str = "gemini-embedding-001",
    hallucination_threshold: float = HALLUCINATION_THRESHOLD,
) -> Optional[str]:
    """Check alignment between source and translated windows using embedding.

    At least 60% of translated rows must have distinct, ordered source
    matches. Unmatched rows may be skipped, but do not contribute coverage.
    Returns ``None`` if embedding is unavailable.
    """
    if not source_window or not translated_window:
        return None  # Can't check empty windows, let caller handle

    embeddings_src = llm_client.embed_texts(
        source_window, provider=embedding_provider, model=embedding_model
    )
    if not embeddings_src:
        return None

    embeddings_tl = llm_client.embed_texts(
        translated_window, provider=embedding_provider, model=embedding_model
    )
    if not embeddings_tl:
        return None

    matrix = compute_similarity_matrix(embeddings_src, embeddings_tl)
    if matrix.size == 0:
        return None

    covered = count_ordered_matches(matrix, hallucination_threshold)
    required = max(1, int(np.ceil(len(translated_window) * 0.6)))
    logger.debug(
        "  Ordered embedding alignment coverage: %s/%s (required=%s, threshold=%.3f)",
        covered,
        len(translated_window),
        required,
        hallucination_threshold,
    )
    return "A" if covered >= required else "D"
