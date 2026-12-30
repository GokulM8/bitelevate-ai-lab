
import pytest

from app.services.intent_classifier import (
    INTENT_CATEGORIES,
    IntentCandidate,
    TicketIntentResult,
    classify_ticket_intent,
)


TEST_CASES = [
    ("I forgot my password and cannot sign in", "ACCOUNT_ACCESS"),
    ("My account has been locked after multiple failed attempts", "ACCOUNT_ACCESS"),
    ("The password recovery email never arrived", "ACCOUNT_ACCESS"),
    ("I cannot access my account using two factor authentication", "ACCOUNT_ACCESS"),

    ("I have been charged twice for the same subscription", "BILLING_DISPUTE"),
    ("Please refund the incorrect payment on my account", "BILLING_DISPUTE"),
    ("The invoice amount does not match my subscription", "BILLING_DISPUTE"),
    ("My credit card was charged after cancellation", "BILLING_DISPUTE"),

    ("Our production server is completely unavailable", "SYSTEM_OUTAGE"),
    ("The entire application is down for all customers", "SYSTEM_OUTAGE"),
    ("Our API service has stopped responding", "SYSTEM_OUTAGE"),
    ("Database connectivity is unavailable across the platform", "SYSTEM_OUTAGE"),

    ("Please introduce a dark mode option", "FEATURE_REQUEST"),
    ("We would like an option to export reports as CSV", "FEATURE_REQUEST"),
    ("Can you add multi-language support to the application", "FEATURE_REQUEST"),
    ("Please introduce custom dashboard notifications", "FEATURE_REQUEST"),

    ("The application crashes whenever I upload a document", "BUG_REPORT"),
    ("The search functionality returns incorrect results", "BUG_REPORT"),
    ("The dashboard displays duplicate customer records", "BUG_REPORT"),
    ("The save button does nothing when I click it", "BUG_REPORT"),
]


@pytest.mark.parametrize("text, expected_intent", TEST_CASES)
def test_intent_classification(text, expected_intent):
    result = classify_ticket_intent(text)

    assert isinstance(result, TicketIntentResult)
    assert result.primary_intent == expected_intent
    assert result.primary_intent in INTENT_CATEGORIES
    assert 0.0 <= result.confidence <= 1.0


def test_empty_input_raises_error():
    with pytest.raises(ValueError):
        classify_ticket_intent("")


def test_whitespace_input_raises_error():
    with pytest.raises(ValueError):
        classify_ticket_intent("   ")


def test_secondary_candidates_have_valid_structure():
    result = classify_ticket_intent(
        "I cannot access my account because my password is not working"
    )

    assert isinstance(result.secondary_candidates, list)

    for candidate in result.secondary_candidates:
        assert isinstance(candidate, IntentCandidate)
        assert candidate.intent in INTENT_CATEGORIES
        assert 0.0 <= candidate.confidence <= 1.0


def test_confidence_scores_are_probabilities():
    result = classify_ticket_intent(
        "The payment was deducted but my subscription is still inactive"
    )

    assert isinstance(result.confidence, float)
    assert 0.0 <= result.confidence <= 1.0
