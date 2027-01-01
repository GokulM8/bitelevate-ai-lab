import pytest

from fastapi.testclient import TestClient

from app.main import app
from app.services.rag_engine import rag_engine


client = TestClient(app)


def test_citations():
    # Insert a document with a source URL.
    kb_res = client.post(
        "/api/v1/knowledge-base",
        json={
            "title": "Resetting Two-Factor Authentication",
            "content": (
                "To reset two-factor authentication, open account settings, "
                "select security, and follow the reset instructions."
            ),
            "category": "AUTHENTICATION",
            "url": "https://docs.example.com/reset-2fa",
        },
    )

    assert kb_res.status_code == 200
    document = kb_res.json()

    # Ask a question that should retrieve the inserted document.
    response = client.post(
        "/api/v1/knowledge-base/ask",
        json={
            "query": "How can I reset two-factor authentication?"
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["answer"]
    assert isinstance(data["citations"], list)
    assert 0.0 <= data["confidence_score"] <= 1.0
    assert len(data["citations"]) > 0

    # Verify the citation belongs to the inserted document.
    citation_ids = [
        citation["document_id"]
        for citation in data["citations"]
    ]

    assert document["id"] in citation_ids

    matching_citation = next(
        citation
        for citation in data["citations"]
        if citation["document_id"] == document["id"]
    )

    assert matching_citation["document_title"] == document["title"]
    assert matching_citation["url"] == "https://docs.example.com/reset-2fa"
    assert matching_citation["snippet"]
    assert -1.0 <= matching_citation["similarity_score"] <= 1.0


def test_rag_response_without_documents():
    # Use an isolated in-memory database session in your project
    # if you want to test the empty-database case independently.
    from unittest.mock import Mock

    db = Mock()
    db.query.return_value.all.return_value = []

    result = rag_engine.answer_query(
        "How do I configure an unknown feature?",
        db,
    )

    assert result.citations == []
    assert result.confidence_score == 0.0
    assert "couldn't find" in result.answer.lower()