"""Regression tests for AI-BUG-02: token budget clamping and the 5 MB payload limit."""
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.middleware import PayloadGuardMiddleware
from app.main import app
from app.services.preprocessor import clamp_text_token_budget, estimate_tokens

BUDGET_CHARS = 2048 * 4


def make_echo_client():
    echo = FastAPI()
    echo.add_middleware(PayloadGuardMiddleware)

    @echo.post("/api/v1/ai/echo")
    async def ai_echo(payload: dict):
        return {"length": len(payload["text"])}

    @echo.post("/api/v1/other/echo")
    async def other_echo(payload: dict):
        return {"length": len(payload["text"])}

    return TestClient(echo)


# --- clamp_text_token_budget -------------------------------------------------------
def test_short_text_is_unchanged():
    assert clamp_text_token_budget("Cannot log in") == "Cannot log in"


def test_empty_and_none_return_empty_string():
    assert clamp_text_token_budget("") == ""
    assert clamp_text_token_budget(None) == ""


def test_long_text_fits_budget_and_keeps_heading_and_ending():
    text = "Cannot log in after upgrade\n" + "details " * 50_000 + "\nFatal: ERR_503"
    result = clamp_text_token_budget(text)
    assert len(result) <= BUDGET_CHARS
    assert estimate_tokens(result) <= 2048
    assert result.startswith("Cannot log in after upgrade")
    assert result.endswith("ERR_503")
    assert "characters truncated" in result


def test_error_code_from_removed_middle_is_named_in_marker():
    text = ("Payment page broken\n" + "filler words here " * 3000
            + "ERR_500 raised\n" + "filler words here " * 3000)
    result = clamp_text_token_budget(text)
    assert "last error code: ERR_500" in result


def test_tiny_budget_still_respected():
    assert len(clamp_text_token_budget("x" * 1000, max_tokens=10)) <= 40


def test_custom_budget():
    result = clamp_text_token_budget("word " * 10_000, max_tokens=500)
    assert len(result) <= 500 * 4


# --- middleware (isolated echo app) --------------------------------------------------
def test_middleware_clamps_ai_payload_and_adds_warning_headers():
    response = make_echo_client().post("/api/v1/ai/echo", json={"text": "word " * 200_000})
    assert response.status_code == 200
    assert response.json()["length"] <= BUDGET_CHARS
    assert response.headers["x-content-truncated"] == "true"
    assert "warning" in response.headers


def test_middleware_leaves_normal_payload_alone():
    response = make_echo_client().post("/api/v1/ai/echo", json={"text": "short ticket"})
    assert response.status_code == 200
    assert response.json()["length"] == len("short ticket")
    assert "x-content-truncated" not in response.headers


def test_middleware_does_not_clamp_non_ai_paths():
    response = make_echo_client().post("/api/v1/other/echo", json={"text": "word " * 200_000})
    assert response.json()["length"] == 1_000_000


def test_middleware_rejects_payload_over_5mb_with_413():
    response = make_echo_client().post("/api/v1/ai/echo", json={"text": "a" * (6 * 1024 * 1024)})
    assert response.status_code == 413
    assert "too large" in response.json()["detail"].lower()


# --- the real app -----------------------------------------------------------------------
def test_real_categorize_endpoint_handles_oversized_ticket():
    client = TestClient(app, raise_server_exceptions=False)
    response = client.post("/api/v1/ai/categorize", json={"text": "ERROR db timeout " * 30_000})
    assert response.status_code == 200
    assert response.headers.get("x-content-truncated") == "true"


def test_real_categorize_endpoint_rejects_payload_over_5mb():
    client = TestClient(app, raise_server_exceptions=False)
    response = client.post("/api/v1/ai/categorize", json={"text": "a" * (6 * 1024 * 1024)})
    assert response.status_code == 413


def test_real_categorize_endpoint_normal_ticket_not_flagged():
    client = TestClient(app, raise_server_exceptions=False)
    response = client.post("/api/v1/ai/categorize", json={"text": "Cannot log into my account"})
    assert response.status_code == 200
    assert "x-content-truncated" not in response.headers