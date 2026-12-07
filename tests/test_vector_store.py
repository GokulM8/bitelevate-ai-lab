"""Unit tests for InMemoryVectorStore using 100 sample support articles."""
import numpy as np
import pytest

from app.services.vector_search import cosine_similarity, mock_text_embedding
from app.services.vector_store import InMemoryVectorStore

DIM = 32
CATEGORIES = ["BILLING", "AUTH", "TECHNICAL", "HARDWARE"]


def build_store(n=100):
    """n support articles with deterministic random embeddings."""
    embeddings = np.random.default_rng(42).normal(size=(n, DIM))
    store = InMemoryVectorStore()
    for i, emb in enumerate(embeddings):
        store.add_document(
            f"kb-{i:03d}",
            f"Support article {i}",
            emb.tolist(),
            {"category": CATEGORIES[i % 4], "index": i},
        )
    return store, embeddings


# --- insertion ------------------------------------------------------------------------
def test_insert_100_articles():
    store, _ = build_store()
    assert len(store) == 100
    assert store.dim == DIM
    assert "kb-000" in store and "kb-099" in store
    assert store.matrix.shape == (100, DIM)


def test_adding_same_id_replaces_document():
    store, emb = build_store()
    store.add_document("kb-005", "Replaced article", emb[20].tolist(), {"category": "NEW"})
    assert len(store) == 100
    assert store.get_document("kb-005")["text"] == "Replaced article"
    assert {r.doc_id for r in store.search(emb[20], top_k=2)} == {"kb-005", "kb-020"}


def test_metadata_is_copied():
    store = InMemoryVectorStore()
    meta = {"k": 1}
    store.add_document("a", "text", [1.0, 0.0], meta)
    meta["k"] = 2
    assert store.get_document("a")["metadata"]["k"] == 1


def test_remove_document():
    store, emb = build_store()
    assert store.remove_document("kb-010") is True
    assert len(store) == 99
    assert "kb-010" not in store and store.get_document("kb-010") is None
    assert store.remove_document("kb-010") is False
    assert store.search(emb[50], top_k=1)[0].doc_id == "kb-050"  # indexes stayed consistent
    assert store.search(emb[10], top_k=1)[0].doc_id != "kb-010"


# --- retrieval ------------------------------------------------------------------------
def test_every_article_retrieves_itself():
    store, emb = build_store()
    for i in range(100):
        top = store.search(emb[i], top_k=1)[0]
        assert top.doc_id == f"kb-{i:03d}"
        assert top.score == pytest.approx(1.0)
        assert top.text == f"Support article {i}"
        assert top.metadata == {"category": CATEGORIES[i % 4], "index": i}


def test_scores_match_cosine_similarity():
    store, emb = build_store()
    query = emb[7]
    expected = [cosine_similarity(query.tolist(), e.tolist()) for e in emb]
    np.testing.assert_allclose(store.similarity_scores(query), expected, atol=1e-3)


def test_results_sorted_and_top_k():
    store, emb = build_store()
    results = store.search(emb[0] + 0.1 * emb[1], top_k=5)
    assert len(results) == 5
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)


def test_top_k_larger_than_store():
    store, emb = build_store(10)
    assert len(store.search(emb[0], top_k=50)) == 10


def test_min_score_filters_results():
    store, emb = build_store()
    results = store.search(emb[3], top_k=100, min_score=0.99)
    assert [r.doc_id for r in results] == ["kb-003"]


def test_search_batch_matches_single_searches():
    store, emb = build_store()
    batch = store.search_batch(emb[:5], top_k=3)
    assert len(batch) == 5
    for i, results in enumerate(batch):
        single = store.search(emb[i], top_k=3)
        assert [r.doc_id for r in results] == [r.doc_id for r in single]
        assert [r.score for r in results] == pytest.approx([r.score for r in single])


def test_empty_store_returns_no_results():
    store = InMemoryVectorStore()
    assert store.search([1.0, 2.0]) == []
    assert store.search_batch([[1.0, 2.0], [3.0, 4.0]]) == [[], []]


def test_ties_keep_insertion_order():
    store = InMemoryVectorStore()
    store.add_document("a", "first", [1.0, 0.0, 0.0])
    store.add_document("b", "second", [1.0, 0.0, 0.0])
    assert [r.doc_id for r in store.search([1.0, 0.0, 0.0], top_k=2)] == ["a", "b"]


# --- robustness ----------------------------------------------------------------------------
def test_dimension_mismatch_rejected():
    store, _ = build_store(3)
    with pytest.raises(ValueError, match="Expected 32 dimensions"):
        store.add_document("x", "x", [0.1] * 10)
    with pytest.raises(ValueError, match="Expected 32 dimensions"):
        store.search([0.1] * 10)


@pytest.mark.parametrize("bad", [[float("nan"), 1.0], [], [[1.0, 2.0]]], ids=["nan", "empty", "2d"])
def test_invalid_embeddings_rejected(bad):
    with pytest.raises(ValueError):
        InMemoryVectorStore().add_document("a", "text", bad)


def test_empty_doc_id_rejected():
    with pytest.raises(ValueError):
        InMemoryVectorStore().add_document("  ", "text", [1.0, 0.0])


def test_invalid_top_k_rejected():
    store, emb = build_store(3)
    with pytest.raises(ValueError):
        store.search(emb[0], top_k=0)


def test_zero_vectors_do_not_crash():
    store = InMemoryVectorStore()
    store.add_document("zero", "zero doc", [0.0, 0.0, 0.0, 0.0])
    store.add_document("real", "real doc", [1.0, 0.0, 0.0, 0.0])
    scores = {r.doc_id: r.score for r in store.search([1.0, 0.0, 0.0, 0.0], top_k=2)}
    assert scores == {"real": pytest.approx(1.0), "zero": 0.0}
    assert all(r.score == 0.0 for r in store.search([0.0, 0.0, 0.0, 0.0], top_k=2))


def test_scores_ignore_vector_scale():
    store, emb = build_store()
    np.testing.assert_allclose(
        store.similarity_scores(emb[4] * 10), store.similarity_scores(emb[4])
    )


def test_works_with_mock_text_embeddings():
    store = InMemoryVectorStore()
    topics = ["billing invoice", "password reset", "app crash", "printer jam"]
    texts = [f"article {i} {topics[i % 4]}" for i in range(100)]
    for i, text in enumerate(texts):
        store.add_document(f"kb-{i}", text, mock_text_embedding(text), {"topic": topics[i % 4]})
    assert len(store) == 100 and store.dim == 16
    for text in texts[::10]:
        assert store.search(mock_text_embedding(text), top_k=1)[0].score == pytest.approx(1.0)