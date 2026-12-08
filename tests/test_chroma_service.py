
"""Tests for persistent ChromaDB vector storage."""

import subprocess
import sys

import pytest

from app.services.chroma_service import ChromaService


@pytest.fixture
def service(tmp_path):
    return ChromaService(
        db_path=tmp_path / "vector_db"
    )


def seed_documents(service):
    service.upsert_documents(
        ids=["doc-1", "doc-2", "doc-3"],
        documents=[
            "PostgreSQL database indexing",
            "Vector similarity search",
            "Retrieval augmented generation",
        ],
        metadatas=[
            {"source": "postgresql.md"},
            {"source": "vector_search.md"},
            {"source": "rag.md"},
        ],
        embeddings=[
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
    )


def test_collection_initialization(service):
    assert service.collection.name == "knowledge_base"
    assert service.count() == 0


def test_insert_documents(service):
    seed_documents(service)

    assert service.count() == 3


def test_get_document(service):
    seed_documents(service)

    result = service.get_document("doc-1")

    assert result["ids"] == ["doc-1"]
    assert result["documents"] == [
        "PostgreSQL database indexing"
    ]


def test_similarity_search(service):
    seed_documents(service)

    results = service.search(
        [1.0, 0.0, 0.0],
        top_k=1,
    )

    assert len(results) == 1
    assert results[0]["id"] == "doc-1"
    assert results[0]["score"] == pytest.approx(1.0)


def test_cosine_distance(service):
    service.upsert_documents(
        ids=["doc-1"],
        documents=["Test document"],
        embeddings=[[2.0, 0.0, 0.0]],
    )

    results = service.search(
        [1.0, 0.0, 0.0],
        top_k=1,
    )

    assert results[0]["distance"] == pytest.approx(
        0.0, abs=1e-6
    )


def test_upsert_prevents_duplicates(service):
    seed_documents(service)
    seed_documents(service)

    assert service.count() == 3


def test_upsert_updates_existing_document(service):
    seed_documents(service)

    service.upsert_documents(
        ids=["doc-1"],
        documents=["Updated PostgreSQL document"],
        embeddings=[[1.0, 0.0, 0.0]],
    )

    result = service.get_document("doc-1")

    assert service.count() == 3
    assert result["documents"] == [
        "Updated PostgreSQL document"
    ]


def test_delete_document(service):
    seed_documents(service)

    service.delete_document("doc-1")

    assert service.count() == 2
    assert service.get_document("doc-1")["ids"] == []


def test_empty_collection_search(service):
    assert service.search([1.0, 0.0, 0.0]) == []


def test_top_k_exceeds_document_count(service):
    seed_documents(service)

    results = service.search(
        [1.0, 0.0, 0.0],
        top_k=100,
    )

    assert len(results) == 3


def test_invalid_top_k(service):
    with pytest.raises(ValueError):
        service.search("database", top_k=0)


def test_empty_query(service):
    with pytest.raises(ValueError):
        service.search("   ")


def test_empty_document(service):
    with pytest.raises(ValueError):
        service.upsert_documents(
            ids=["doc-1"],
            documents=["   "],
        )


def test_mismatched_ids_and_documents(service):
    with pytest.raises(ValueError):
        service.upsert_documents(
            ids=["doc-1", "doc-2"],
            documents=["Only one document"],
        )


def test_duplicate_ids_in_batch(service):
    with pytest.raises(ValueError):
        service.upsert_documents(
            ids=["doc-1", "doc-1"],
            documents=["First", "Second"],
        )


def test_empty_batch(service):
    service.upsert_documents(
        ids=[],
        documents=[],
    )

    assert service.count() == 0


def test_persistence_across_processes(tmp_path):
    db_path = str(tmp_path / "persistent_db")

    writer_code = """
import sys
from app.services.chroma_service import ChromaService

service = ChromaService(db_path=sys.argv[1])

service.upsert_documents(
    ids=["persistent-doc"],
    documents=["Persistent vector storage"],
    embeddings=[[1.0, 0.0, 0.0]],
)
"""

    reader_code = """
import sys
from app.services.chroma_service import ChromaService

service = ChromaService(db_path=sys.argv[1])

assert service.count() == 1

result = service.get_document("persistent-doc")

assert result["documents"] == [
    "Persistent vector storage"
]

results = service.search(
    [1.0, 0.0, 0.0],
    top_k=1,
)

assert results[0]["id"] == "persistent-doc"
"""

    subprocess.run(
        [sys.executable, "-c", writer_code, db_path],
        check=True,
        timeout=60,
    )

    subprocess.run(
        [sys.executable, "-c", reader_code, db_path],
        check=True,
        timeout=60,
    )
