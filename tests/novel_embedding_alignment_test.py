"""Ordered embedding matching regressions; no network or generation calls."""
import numpy as np
import pytest

from pdf2epub.html_translation.embedding_utils import check_alignment_embedding


def classify(monkeypatch, matrix):
    monkeypatch.setattr(
        "pdf2epub.html_translation.embedding_utils.compute_similarity_matrix",
        lambda *_: np.asarray(matrix),
    )

    class Client:
        def embed_texts(self, texts, **kwargs):
            return [[1.0] for _ in texts]

    return check_alignment_embedding(
        ["source"] * len(matrix[0]), ["translation"] * len(matrix),
        Client(), hallucination_threshold=0.88,
    )


def test_source_row_cannot_be_reused(monkeypatch):
    matrix = np.zeros((5, 5))
    matrix[:, 2] = 0.95
    assert classify(monkeypatch, matrix) == "D"


def test_matching_cannot_reverse_order(monkeypatch):
    assert classify(monkeypatch, np.fliplr(np.eye(5)) * 0.95) == "D"


@pytest.mark.parametrize("offset", range(9))
def test_ordered_matches_allow_source_skips(monkeypatch, offset):
    matrix = np.zeros((5, 13))
    for i in range(5):
        matrix[i, i + offset] = 0.95
    assert classify(monkeypatch, matrix) == "A"


def test_translation_skips_do_not_count_as_matches(monkeypatch):
    matrix = np.zeros((5, 5))
    matrix[0, 0] = matrix[2, 2] = 0.95
    assert classify(monkeypatch, matrix) == "D"
    matrix[4, 4] = 0.88
    assert classify(monkeypatch, matrix) == "A"


def test_verifier_expands_only_source_candidates_for_offset():
    from pdf2epub.html_translation.novel_verifier import verify_translation
    calls = []
    vectors = np.eye(30).tolist()

    class Client:
        def embed_texts(self, texts, **kwargs):
            calls.append(list(texts))
            return [vectors[int(text[1:])] for text in texts]

        def generate(self, **kwargs):
            raise AssertionError("embedding check should not need generation")

    # Four source lines have no corresponding output: remaining lines retain
    # order, but a same-position window cannot find three pairs.
    fixed, action = verify_translation(
        source_text="\n".join(f"s{i}" for i in range(30)),
        translated_text="\n".join(f"t{i}" for i in range(4, 24)),
        llm_client=Client(), model_configs=[], is_first_chunk=False,
        embedding_provider="local", hallucination_threshold=0.88,
    )
    assert action == "continue"  # Alignment is not a completeness verdict.
    assert len(fixed.splitlines()) == 20
    assert calls == [
        [f"s{i}" for i in range(11, 24)],
        [f"t{i}" for i in range(19, 24)],
    ]


def test_complete_tail_source_candidates_are_bounded():
    from pdf2epub.html_translation.novel_verifier import verify_translation
    calls = []
    vectors = np.eye(30).tolist()

    class Client:
        def embed_texts(self, texts, **kwargs):
            calls.append(list(texts))
            return [vectors[int(text[1:])] for text in texts]

    _, action = verify_translation(
        source_text="\n".join(f"s{i}" for i in range(30)),
        translated_text="\n".join(f"t{i}" for i in range(30)),
        llm_client=Client(), model_configs=[], is_first_chunk=False,
        embedding_provider="local", hallucination_threshold=0.88,
    )
    assert action == "complete"
    assert calls == [
        [f"s{i}" for i in range(21, 30)],
        [f"t{i}" for i in range(25, 30)],
    ]


def test_unavailable_embeddings_leave_llm_window_unchanged():
    from pdf2epub.html_translation.novel_verifier import _check_alignment

    class Client:
        def embed_texts(self, texts, **kwargs):
            return None

        def generate(self, **kwargs):
            assert "original source" in kwargs["prompt"]
            assert "extra context" not in kwargs["prompt"]
            return "A"

    assert _check_alignment(
        ["original source"], ["translation"], Client(), [],
        embedding_provider="local",
        source_candidates=["extra context", "original source"],
    ) == "A"


def test_ordered_match_count_agrees_with_exhaustive_small_matrices():
    from itertools import combinations
    from pdf2epub.html_translation.embedding_utils import count_ordered_matches
    rng = np.random.default_rng(7)
    for _ in range(60):
        matrix = rng.random((4, 6))
        expected = 0
        for length in range(1, 5):
            if any(
                all(matrix[i, j] >= 0.6 for i, j in zip(rows, columns))
                for rows in combinations(range(4), length)
                for columns in combinations(range(6), length)
            ):
                expected = length
        assert count_ordered_matches(matrix, 0.6) == expected
