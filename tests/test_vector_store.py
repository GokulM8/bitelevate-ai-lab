"""Unit tests for InMemoryVectorStore using 100 sample support articles."""
import numpy as np
import pytest
import inspect
import re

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


# ===== Day 12: ranked top-k retrieval ==============================================
def angle_store():
    """Five docs whose cosine scores against the query [1, 0] are exactly known."""
    store = InMemoryVectorStore()
    for doc_id, vec in [
        ("exact", [1, 0]),        # 1.0
        ("close", [4, 3]),        # 0.8
        ("mid", [3, 4]),          # 0.6
        ("orthogonal", [0, 1]),   # 0.0
        ("opposite", [-1, 0]),    # -1.0
    ]:
        store.add_document(doc_id, doc_id, vec, {"label": doc_id})
    return store


def test_top_k_default_arguments():
    params = inspect.signature(InMemoryVectorStore.similarity_search).parameters
    assert params["top_k"].default == 3
    assert params["min_score"].default == 0.65


def test_top_k_default_threshold_drops_weak_matches():
    results = angle_store().similarity_search([1.0, 0.0])
    assert [r.doc_id for r in results] == ["exact", "close"]  # 0.6 is below 0.65


def test_top_k_threshold_boundary_is_inclusive():
    results = angle_store().similarity_search([1.0, 0.0], min_score=0.6)
    assert [r.doc_id for r in results] == ["exact", "close", "mid"]


def test_top_k_ranked_descending_without_threshold():
    results = angle_store().similarity_search([1.0, 0.0], top_k=10, min_score=None)
    assert [r.doc_id for r in results] == ["exact", "close", "mid", "orthogonal", "opposite"]
    assert [r.score for r in results] == pytest.approx([1.0, 0.8, 0.6, 0.0, -1.0])


def test_top_k_limits_number_of_results():
    store = angle_store()
    assert [r.doc_id for r in store.similarity_search([1.0, 0.0], top_k=1, min_score=None)] == ["exact"]
    assert len(store.similarity_search([1.0, 0.0], top_k=2, min_score=None)) == 2


def test_top_k_ties_keep_insertion_order_at_the_cutoff():
    store = InMemoryVectorStore()
    for name in "abcde":
        store.add_document(name, name, [1.0, 0.0])
    store.add_document("z", "z", [0.0, 1.0])
    results = store.similarity_search([1.0, 0.0], top_k=3, min_score=0.5)
    assert [r.doc_id for r in results] == ["a", "b", "c"]


def test_top_k_nothing_above_threshold_returns_empty():
    store = InMemoryVectorStore()
    store.add_document("mid", "mid", [3, 4])
    store.add_document("orthogonal", "orthogonal", [0, 1])
    assert store.similarity_search([-1.0, 0.0], min_score=0.9) == []


def test_top_k_empty_store_returns_empty():
    assert InMemoryVectorStore().similarity_search([1.0, 0.0]) == []


def test_top_k_rejects_invalid_arguments():
    store = angle_store()
    with pytest.raises(ValueError):
        store.similarity_search([1.0, 0.0], top_k=0)
    with pytest.raises(ValueError):
        store.similarity_search([1.0, 0.0], min_score=1.5)
    with pytest.raises(ValueError):
        store.similarity_search([1.0, 0.0], min_score=-1.5)
    with pytest.raises(ValueError):
        store.similarity_search()
    with pytest.raises(ValueError):
        store.similarity_search([1.0, 0.0], query_embedding=[1.0, 0.0])
    with pytest.raises(ValueError, match="Expected 2 dimensions"):
        store.similarity_search([1.0, 0.0, 0.0])


def test_top_k_accepts_query_embedding_keyword():
    store = angle_store()
    assert store.similarity_search(query_embedding=[1.0, 0.0]) == store.similarity_search([1.0, 0.0])


def test_top_k_returns_text_and_metadata():
    top = angle_store().similarity_search([1.0, 0.0], top_k=1)[0]
    assert (top.doc_id, top.text, top.metadata, top.score) == ("exact", "exact", {"label": "exact"}, 1.0)


def test_top_k_matches_bruteforce_ranking_on_100_articles():
    store, emb = build_store()
    for qi in (0, 17, 63):
        query = emb[qi] + 0.3 * emb[(qi + 1) % 100]
        scores = np.round(store.similarity_scores(query), 12)
        for k in (1, 3, 10, 100):
            expected = np.lexsort((np.arange(100), -scores))[:k]
            got = store.similarity_search(query, top_k=k, min_score=-1.0)
            assert [r.doc_id for r in got] == [f"kb-{i:03d}" for i in expected]
            assert [r.score for r in got] == pytest.approx(scores[expected].tolist())


# --- realistic queries on a small knowledge base (bag-of-words embeddings) ---------------
STOPWORDS = {"how", "to", "the", "a", "an", "my", "i", "do", "can", "for", "of", "and",
             "in", "on", "with", "is", "are", "what", "why", "when"}

KB_ARTICLES = {
    "kb-identity": "Identity Management guide: configure SSO with SAML and Okta, set up single sign-on for your team",
    "kb-billing": "Billing guide: download invoices, update your credit card and manage your subscription",
    "kb-password": "Password reset guide: reset a forgotten password and unlock your account",
    "kb-api": "API guide: create API keys and handle rate limits for webhook integrations",
    "kb-printer": "Hardware guide: fix a printer paper jam and replace the toner cartridge",
    "kb-2fa": "Two-factor authentication guide: enable 2FA codes and recovery options",
}


def kb_tokenize(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


def make_embedder(texts):
    vocab = {}
    for text in texts:
        for word in kb_tokenize(text):
            vocab.setdefault(word, len(vocab))

    def embed(text):
        vec = [0.0] * len(vocab)
        for word in kb_tokenize(text):
            if word in vocab:
                vec[vocab[word]] += 1.0
        return vec

    return embed


def kb_store():
    embed = make_embedder(KB_ARTICLES.values())
    store = InMemoryVectorStore()
    for doc_id, text in KB_ARTICLES.items():
        store.add_document(doc_id, text, embed(text), {"title": text.split(":")[0]})
    return store, embed


def test_top_k_sso_query_returns_identity_management_first():
    store, embed = kb_store()
    results = store.similarity_search(embed("How to configure SSO"), top_k=3, min_score=0.3)
    assert results[0].doc_id == "kb-identity"
    assert results[0].metadata["title"] == "Identity Management guide"
    assert results[0].score == pytest.approx(0.392, abs=0.01)
    assert [r.doc_id for r in results] == ["kb-identity"]  # unrelated articles score 0 and are dropped


def test_top_k_default_threshold_filters_weak_bag_of_words_match():
    # The SSO match scores about 0.39, below the default 0.65, so nothing is returned.
    store, embed = kb_store()
    assert store.similarity_search(embed("How to configure SSO")) == []


def test_top_k_password_query_passes_default_threshold():
    store, embed = kb_store()
    results = store.similarity_search(embed("reset my password"))
    assert [r.doc_id for r in results] == ["kb-password"]
    assert results[0].score == pytest.approx(0.784, abs=0.01)


def metadata_store():
    """Knowledge base containing different product tiers."""

    store = InMemoryVectorStore()

    store.add_document(
        "enterprise-sso",
        "Advanced enterprise SSO configuration",
        [1.0, 0.0],
        {
            "tier": "enterprise",
            "status": "published",
            "product": "enterprise_cloud",
        },
    )

    store.add_document(
        "free-login",
        "Basic login configuration",
        [4.0, 3.0],
        {
            "tier": "free",
            "status": "published",
            "product": "basic_cloud",
        },
    )

    store.add_document(
        "enterprise-draft",
        "Unpublished enterprise configuration",
        [1.0, 0.0],
        {
            "tier": "enterprise",
            "status": "draft",
            "product": "enterprise_cloud",
        },
    )

    store.add_document(
        "free-billing",
        "Basic billing guide",
        [3.0, 4.0],
        {
            "tier": "free",
            "status": "published",
            "product": "basic_cloud",
        },
    )

    store.add_document(
        "free-draft",
        "Unpublished free-tier guide",
        [0.0, 1.0],
        {
            "tier": "free",
            "status": "draft",
            "product": "basic_cloud",
        },
    )

    return store


def test_metadata_filter_free_tier_excludes_enterprise():
    store = metadata_store()

    results = store.similarity_search(
        [1.0, 0.0],
        top_k=1,
        metadata_filter={"tier": "free"},
    )

    assert len(results) == 1
    assert results[0].doc_id == "free-login"
    assert results[0].metadata["tier"] == "free"
    assert results[0].score == pytest.approx(0.8)


def test_metadata_filter_multiple_conditions():
    store = metadata_store()

    results = store.similarity_search(
        [1.0, 0.0],
        top_k=10,
        min_score=None,
        metadata_filter={
            "tier": "free",
            "status": "published",
        },
    )

    assert [r.doc_id for r in results] == [
        "free-login",
        "free-billing",
    ]


def test_metadata_filter_product_scope():
    store = metadata_store()

    results = store.similarity_search(
        [1.0, 0.0],
        metadata_filter={
            "product": "enterprise_cloud",
            "status": "published",
        },
    )

    assert [r.doc_id for r in results] == [
        "enterprise-sso"
    ]


def test_metadata_filter_keyword_alias():
    store = metadata_store()

    expected = store.similarity_search(
        [1.0, 0.0],
        metadata_filter={"tier": "free"},
    )

    actual = store.similarity_search(
        [1.0, 0.0],
        filter={"tier": "free"},
    )

    assert actual == expected


def test_metadata_filter_no_matches():
    store = metadata_store()

    results = store.similarity_search(
        [1.0, 0.0],
        metadata_filter={"tier": "nonexistent"},
    )

    assert results == []


def test_metadata_filter_missing_keys():
    store = InMemoryVectorStore()

    store.add_document(
        "missing", "Missing metadata", [1.0, 0.0]
    )

    store.add_document(
        "explicit-null",
        "Explicit null metadata",
        [1.0, 0.0],
        {"tier": None},
    )

    assert store.similarity_search(
        [1.0, 0.0],
        metadata_filter={"tier": "free"},
    ) == []

    results = store.similarity_search(
        [1.0, 0.0],
        metadata_filter={"tier": None},
    )

    assert [r.doc_id for r in results] == ["explicit-null"]


def test_metadata_filter_empty_filter():
    store = metadata_store()

    original = store.similarity_search([1.0, 0.0])

    assert store.similarity_search(
        [1.0, 0.0],
        metadata_filter={},
    ) == original

    assert store.similarity_search(
        [1.0, 0.0],
        metadata_filter=None,
    ) == original


def test_metadata_filter_respects_min_score():
    store = metadata_store()

    results = store.similarity_search(
        [1.0, 0.0],
        top_k=10,
        min_score=0.7,
        metadata_filter={"tier": "free"},
    )

    assert [r.doc_id for r in results] == ["free-login"]


def test_metadata_filter_preserves_insertion_order():
    store = InMemoryVectorStore()

    for i in range(6):
        store.add_document(
            f"doc-{i}",
            f"Document {i}",
            [1.0, 0.0],
            {
                "tier": "free" if i % 2 else "enterprise"
            },
        )

    results = store.similarity_search(
        [1.0, 0.0],
        top_k=2,
        metadata_filter={"tier": "free"},
    )

    assert [r.doc_id for r in results] == [
        "doc-1",
        "doc-3",
    ]


def test_metadata_filter_invalid_arguments():
    store = metadata_store()

    with pytest.raises(ValueError):
        store.similarity_search(
            [1.0, 0.0],
            metadata_filter=["free"],
        )

    with pytest.raises(ValueError):
        store.similarity_search(
            [1.0, 0.0],
            metadata_filter={"tier": "free"},
            filter={"tier": "enterprise"},
        )


def test_metadata_filter_query_validation():
    store = metadata_store()

    with pytest.raises(ValueError):
        store.similarity_search(
            [1.0, 0.0, 0.0],
            metadata_filter={"tier": "nonexistent"},
        )

def test_metadata_filter_scores_only_matching_vectors(monkeypatch):
    store = metadata_store()

    scored_shapes = []

    class TrackingMatrix(np.ndarray):
        def __matmul__(self, other):
            scored_shapes.append(self.shape)
            return super().__matmul__(other)

    tracked_matrix = store.matrix.view(TrackingMatrix)

    monkeypatch.setattr(
        InMemoryVectorStore,
        "matrix",
        property(lambda self: tracked_matrix),
    )

    results = store.similarity_search(
        [1.0, 0.0],
        top_k=10,
        min_score=None,
        metadata_filter={
            "tier": "free",
            "status": "published",
        },
    )

    # Only two matching vectors should be scored,
    # not all five stored vectors.
    assert scored_shapes == [(2, 2)]

    assert [r.doc_id for r in results] == [
        "free-login",
        "free-billing",
    ]