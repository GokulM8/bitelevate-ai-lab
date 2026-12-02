"""Request guard: reject payloads over 5 MB (413) and clamp oversized LLM input."""
import json

from app.services.preprocessor import DEFAULT_MAX_TOKENS, clamp_text_token_budget

MAX_BODY_BYTES = 5 * 1024 * 1024
CLAMPED_PATH_PREFIX = "/api/v1/ai/"
TEXT_FIELDS = ("text", "content", "description")


class PayloadGuardMiddleware:
    def __init__(self, app, max_body_bytes: int = MAX_BODY_BYTES, max_tokens: int = DEFAULT_MAX_TOKENS):
        self.app = app
        self.max_body_bytes = max_body_bytes
        self.max_tokens = max_tokens

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] not in ("POST", "PUT", "PATCH"):
            await self.app(scope, receive, send)
            return

        headers = dict(scope["headers"])
        declared = headers.get(b"content-length", b"")
        if declared.isdigit() and int(declared) > self.max_body_bytes:
            await self._reject(send)
            return

        chunks, total = [], 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            total += len(chunk)
            if total > self.max_body_bytes:
                await self._reject(send)
                return
            chunks.append(chunk)
            if not message.get("more_body", False):
                break
        body = b"".join(chunks)

        truncated = False
        if scope["path"].startswith(CLAMPED_PATH_PREFIX) and b"json" in headers.get(b"content-type", b""):
            body, truncated = self._clamp_json(body)

        new_headers = [(k, v) for k, v in scope["headers"] if k != b"content-length"]
        new_headers.append((b"content-length", str(len(body)).encode()))
        scope = {**scope, "headers": new_headers}

        replayed = False

        async def replay():
            nonlocal replayed
            if not replayed:
                replayed = True
                return {"type": "http.request", "body": body, "more_body": False}
            return await receive()

        async def send_with_warning(message):
            if truncated and message["type"] == "http.response.start":
                extra = [
                    (b"x-content-truncated", b"true"),
                    (b"warning", b'199 SupportPulse "Input truncated to fit the model token budget"'),
                ]
                message = {**message, "headers": list(message.get("headers", [])) + extra}
            await send(message)

        await self.app(scope, replay, send_with_warning)

    def _clamp_json(self, body: bytes):
        try:
            data = json.loads(body)
        except ValueError:
            return body, False
        if not isinstance(data, dict):
            return body, False
        changed = False
        for field in TEXT_FIELDS:
            value = data.get(field)
            if isinstance(value, str):
                clamped = clamp_text_token_budget(value, self.max_tokens)
                if clamped != value:
                    data[field] = clamped
                    changed = True
        return (json.dumps(data).encode(), True) if changed else (body, False)

    async def _reject(self, send):
        body = json.dumps({"detail": "Payload too large: the limit is 5 MB"}).encode()
        await send({
            "type": "http.response.start",
            "status": 413,
            "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())],
        })
        await send({"type": "http.response.body", "body": body})