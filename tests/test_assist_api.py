
import pytest

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.main import app
from app.core.database import Base, get_db
from app.models.domain import KnowledgeDoc
from app.services.llm_provider import llm_service


@pytest.fixture
def client():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    TestingSessionLocal = sessionmaker(
        autocommit=False,
        autoflush=False,
        bind=engine,
    )

    Base.metadata.create_all(bind=engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=engine)
    engine.dispose()


CONVERSATIONS = [
    {
        "query": "How do I reset my password?",
        "title": "Password Reset Guide",
        "content": "Open account settings, select security, and choose reset password.",
        "answer": "Open account settings, select security, and choose reset password.",
    },
    {
        "query": "How can I reset two factor authentication?",
        "title": "Two Factor Authentication",
        "content": "Navigate to security settings and follow the two-factor reset instructions.",
        "answer": "Navigate to security settings and follow the two-factor reset instructions.",
    },
    {
        "query": "Where can I download my invoices?",
        "title": "Invoice Downloads",
        "content": "Open Portal Settings, navigate to Billing, and download your invoices.",
        "answer": "Open Portal Settings, navigate to Billing, and download your invoices.",
    },
    {
        "query": "How do I resolve an API error?",
        "title": "API Troubleshooting",
        "content": "Check the API request logs, verify authentication tokens, and inspect server error responses.",
        "answer": "Check the API request logs, verify authentication tokens, and inspect server error responses.",
    },
    {
        "query": "How can I cancel my subscription?",
        "title": "Subscription Cancellation",
        "content": "Open account settings, select subscription management, and choose cancel subscription.",
        "answer": "Open account settings, select subscription management, and choose cancel subscription.",
    },
]


@pytest.mark.parametrize("conversation", CONVERSATIONS)
def test_five_customer_conversations(
    client,
    monkeypatch,
    conversation,
):
    def mock_generation(query, context):
        return conversation["answer"]

    monkeypatch.setattr(
        llm_service,
        "generate_rag_response",
        mock_generation,
    )

    kb_response = client.post(
        "/api/v1/knowledge-base",
        json={
            "title": conversation["title"],
            "content": conversation["content"],
            "category": "SUPPORT",
            "url": "https://docs.example.com/support",
        },
    )

    assert kb_response.status_code == 200

    response = client.post(
        "/api/v1/support/assist",
        json={"query": conversation["query"]},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["answer"] == conversation["answer"]
    assert len(data["citations"]) > 0
    assert data["citations"][0]["document_title"] == conversation["title"]
    assert 0.0 <= data["confidence_score"] <= 1.0


def test_empty_query(client):
    response = client.post(
        "/api/v1/support/assist",
        json={"query": ""},
    )

    assert response.status_code == 422


def test_whitespace_query(client):
    response = client.post(
        "/api/v1/support/assist",
        json={"query": "   "},
    )

    assert response.status_code == 422


def test_no_documents_found(client):
    response = client.post(
        "/api/v1/support/assist",
        json={
            "query": "How do I configure an unknown product feature?"
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["citations"] == []
    assert data["confidence_score"] == 0.0
    assert "couldn't find" in data["answer"].lower()


def test_llm_timeout(client, monkeypatch):
    def mock_timeout(query, context):
        raise TimeoutError("LLM request timed out")

    monkeypatch.setattr(
        llm_service,
        "generate_rag_response",
        mock_timeout,
    )

    client.post(
        "/api/v1/knowledge-base",
        json={
            "title": "Login Guide",
            "content": "Open the login page and enter your credentials.",
            "category": "AUTHENTICATION",
            "url": "https://docs.example.com/login",
        },
    )

    response = client.post(
        "/api/v1/support/assist",
        json={"query": "How do I log in?"},
    )

    assert response.status_code == 504
    assert "timed out" in response.json()["detail"].lower()
