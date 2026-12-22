
from app.core.config import settings

try:
    import litellm
except ImportError:
    litellm = None


class LLMService:
    def __init__(self):
        self.provider = settings.LLM_PROVIDER.lower()

    def _has_api_key(self) -> bool:
        """Check whether an API key is configured."""
        return bool(
            getattr(settings, "OPENAI_API_KEY", None)
            or getattr(settings, "ANTHROPIC_API_KEY", None)
        )

    def _use_mock(self) -> bool:
        """Determine whether to use mock response generation."""
        return (
            self.provider == "mock"
            or litellm is None
            or not self._has_api_key()
        )

    def categorize_ticket(self, subject: str, content: str) -> str:
        """Classify ticket into BILLING, TECHNICAL, AUTHENTICATION or GENERAL."""
        text = f"{subject} {content}".lower()

        if any(
            word in text
            for word in [
                "invoice", "charge", "payment",
                "subscription", "card", "billing"
            ]
        ):
            return "BILLING"

        elif any(
            word in text
            for word in [
                "login", "sso", "password",
                "token", "auth", "oauth"
            ]
        ):
            return "AUTHENTICATION"

        elif any(
            word in text
            for word in [
                "error", "500", "crash", "bug",
                "database", "slow", "api"
            ]
        ):
            return "TECHNICAL"

        return "GENERAL"

    def generate_response(self, subject: str, content: str) -> str:
        """Generate a customer support response."""

        if self._use_mock():
            category = self.categorize_ticket(subject, content)

            if category == "BILLING":
                return (
                    "Hello,\n\n"
                    "Thank you for reaching out regarding your billing query. "
                    "Our finance team has received your request and will "
                    "review payment records shortly. You can also download "
                    "your invoices under Portal Settings > Billing.\n\n"
                    "Best regards,\nSupportPulse AI"
                )

            elif category == "AUTHENTICATION":
                return (
                    "Hello,\n\n"
                    "We noticed you are experiencing login or authentication "
                    "issues. Please try resetting your password via the "
                    "self-service portal, or ensure SAML 2.0 assertions "
                    "are signed correctly.\n\n"
                    "Best regards,\nSupportPulse AI"
                )

            elif category == "TECHNICAL":
                return (
                    "Hello,\n\n"
                    "Thank you for bringing this technical issue to our "
                    "attention. Our engineering team has been notified and "
                    "is investigating the issue.\n\n"
                    "Best regards,\nSupportPulse AI"
                )

            return (
                "Hello,\n\n"
                "Thank you for contacting support. We have received your "
                "inquiry and our team will get back to you within 24 hours.\n\n"
                "Best regards,\nSupportPulse AI"
            )

        try:
            response = litellm.completion(
                model=settings.MODEL_NAME,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a professional customer support "
                            "AI assistant for PulseServe."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Subject: {subject}\n\nIssue: {content}"
                        ),
                    },
                ],
            )

            choices = getattr(response, "choices", None)

            if not choices:
                raise ValueError("LLM provider returned no choices.")

            message = getattr(choices[0], "message", None)
            answer = getattr(message, "content", None) if message else None

            if not answer or not answer.strip():
                raise ValueError("LLM provider returned an empty response.")

            return answer.strip()

        except Exception as exc:
            print(f"Support response generation error: {exc}")
            return (
                f"Thank you for your inquiry regarding '{subject}'. "
                "Our team is investigating your request."
            )

    
    def generate_rag_response(self, query: str, context: str) -> str:
        """Generate an answer grounded in retrieved knowledge-base sources."""

        if not context or not context.strip():
            return (
                "I couldn't find relevant information "
                "in the knowledge base."
            )

        if self._use_mock():
            return (
                "Based on the available knowledge-base documentation:\n\n"
                f"{context}\n\n"
                "Please refer to the cited documentation for further details."
            )

        try:
            response = litellm.completion(
                model=settings.MODEL_NAME,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a professional customer support assistant. "
                            "Answer using only the provided knowledge-base "
                            "context. Do not invent information. If the "
                            "context does not contain the answer, clearly "
                            "state that the information is unavailable."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Question:\n{query}\n\n"
                            f"Knowledge-base context:\n{context}"
                        ),
                    },
                ],
                timeout=20,
            )

            choices = getattr(response, "choices", None)

            if not choices:
                raise ValueError("LLM provider returned no choices.")

            message = getattr(choices[0], "message", None)
            answer = getattr(message, "content", None) if message else None

            if not isinstance(answer, str) or not answer.strip():
                raise ValueError("LLM provider returned an empty response.")

            return answer.strip()

        except Exception as exc:
            error_name = type(exc).__name__.lower()

            if (
                isinstance(exc, TimeoutError)
                or "timeout" in error_name
                or "timeout" in str(exc).lower()
            ):
                raise TimeoutError(
                    "LLM response generation timed out."
                ) from exc

            print(f"RAG generation error: {exc}")

            return (
                "The AI answer service is temporarily unavailable. "
                "Please consult the retrieved knowledge-base citations."
            )



# Shared LLM service instance
llm_service = LLMService()
