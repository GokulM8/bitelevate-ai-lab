
import pytest

from app.services.pii_masker import mask_pii_entities


class TestPIIMasker:

    def test_email_redaction(self):
        text = "Contact customer@example.com for assistance."
        result = mask_pii_entities(text)

        assert "[EMAIL_REDACTED]" in result
        assert "customer@example.com" not in result

    def test_indian_phone_redaction(self):
        text = "Customer phone: +91 98765 43210"
        result = mask_pii_entities(text)

        assert "[PHONE_REDACTED]" in result
        assert "98765 43210" not in result

    def test_credit_card_redaction(self):
        text = "Card number: 4111 1111 1111 1111"
        result = mask_pii_entities(text)

        assert "[CREDIT_CARD_REDACTED]" in result
        assert "4111 1111 1111 1111" not in result

    def test_invalid_credit_card_preserved(self):
        text = "Card number: 4111 1111 1111 1112"
        result = mask_pii_entities(text)

        assert "4111 1111 1111 1112" in result
        assert "[CREDIT_CARD_REDACTED]" not in result

    def test_ssn_redaction(self):
        text = "SSN: 123-45-6789"
        result = mask_pii_entities(text)

        assert "[SSN_REDACTED]" in result
        assert "123-45-6789" not in result

    def test_aadhaar_redaction(self):
        text = "Aadhaar: 2345 6789 0123"
        result = mask_pii_entities(text)

        assert "[AADHAAR_REDACTED]" in result
        assert "2345 6789 0123" not in result

    def test_error_codes_preserved(self):
        text = "HTTP 404, ERR-500 and API_ERROR_403 occurred."
        result = mask_pii_entities(text)

        assert "HTTP 404" in result
        assert "ERR-500" in result
        assert "API_ERROR_403" in result

    def test_multiple_pii_entities(self):
        text = (
            "Email: customer@example.com, "
            "Phone: +91 98765 43210, "
            "Card: 4111111111111111"
        )

        result = mask_pii_entities(text)

        assert "[EMAIL_REDACTED]" in result
        assert "[PHONE_REDACTED]" in result
        assert "[CREDIT_CARD_REDACTED]" in result

    def test_empty_input(self):
        assert mask_pii_entities("") == ""

    def test_normal_text_unchanged(self):
        text = "The server returned an internal processing error."

        assert mask_pii_entities(text) == text

    def test_non_string_input(self):
        with pytest.raises(TypeError):
            mask_pii_entities(None)

    def test_idempotent_redaction(self):
        text = "Contact customer@example.com"

        first_result = mask_pii_entities(text)
        second_result = mask_pii_entities(first_result)

        assert first_result == second_result
