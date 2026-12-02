import time
import tracemalloc

from fastapi.testclient import TestClient

from app.main import app

CATEGORIZE_URL = "/api/v1/ai/categorize"
CONTEXT_WINDOW_TOKENS = 16_000  # typical window of gpt-3.5-turbo class models (MODEL_NAME default)


def estimate_tokens(text: str) -> int:
    """Rough rule of thumb: about 4 characters per token."""
    return len(text) // 4


def test_reproduce_oversized_ticket_payload():
    # AI-BUG-02: a customer pastes a huge server log into the ticket.
    line = "2026-11-30T02:14:02Z ERROR db connection timeout"  # 5 words
    payload = " ".join([line] * 10_000)
    assert len(payload.split()) == 50_000

    tokens = estimate_tokens(payload)
    client = TestClient(app, raise_server_exceptions=False)  # a crash shows up as a 500

    tracemalloc.start()
    start = time.perf_counter()
    response = client.post(CATEGORIZE_URL, json={"text": payload})
    elapsed = time.perf_counter() - start
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    print("\n--- AI-BUG-02 reproduction log ---")
    print(f"payload: {len(payload):,} chars, 50,000 words, ~{tokens:,} tokens")
    print(f"context window: ~{CONTEXT_WINDOW_TOKENS:,} tokens -> payload is {tokens / CONTEXT_WINDOW_TOKENS:.1f}x too large")
    print(f"response: HTTP {response.status_code}, {elapsed:.2f}s, peak Python memory {peak_bytes / 1_048_576:.1f} MiB")
    print(f"body (first 200 chars): {response.text[:200]}")

        # AI-BUG-02 fixed: the oversized text is clamped and flagged, not crashed or rejected
    assert tokens > CONTEXT_WINDOW_TOKENS
    assert response.status_code == 200
    assert response.headers.get("x-content-truncated") == "true"
    assert "warning" in response.headers