
import pytest

from app.services.guardrails import (
    verify_answer_groundedness,
    guard_answer,
    SAFE_ESCALATION_MESSAGE,
)


@pytest.fixture
def context():
    return """
    Acme Cloud offers a Pro subscription for $29 per month.
    The subscription includes 100 GB of storage.
    The policy was updated on January 15, 2026.
    """


# --------------------------------------------------
# Grounded answer tests
# --------------------------------------------------

def test_grounded_answer(context):
    answer = (
        "Acme Cloud offers a Pro subscription for $29 per month "
        "with 100 GB of storage."
    )
    assert verify_answer_groundedness(answer, context) is True


def test_grounded_date(context):
    answer = "The policy was updated on January 15, 2026."
    assert verify_answer_groundedness(answer, context) is True


def test_grounded_storage_and_pricing(context):
    answer = (
        "Acme Cloud offers a Pro subscription for $29 per month "
        "with 100 GB of storage."
    )
    assert verify_answer_groundedness(answer, context) is True


# --------------------------------------------------
# Hallucinated information tests
# --------------------------------------------------

def test_hallucinated_price(context):
    answer = "Acme Cloud offers a Pro subscription for $99 per month."
    assert verify_answer_groundedness(answer, context) is False


def test_hallucinated_entity(context):
    answer = "Microsoft offers a Pro subscription for $29 per month."
    assert verify_answer_groundedness(answer, context) is False


def test_hallucinated_storage_limit(context):
    answer = "Acme Cloud offers 500 GB of storage."
    assert verify_answer_groundedness(answer, context) is False


def test_hallucinated_date(context):
    answer = "The policy was updated on March 20, 2026."
    assert verify_answer_groundedness(answer, context) is False


def test_hallucinated_refund_policy(context):
    answer = (
        "Acme Cloud offers a Pro subscription for $29 per month. "
        "It guarantees users a full refund at any time."
    )
    assert verify_answer_groundedness(answer, context) is False


def test_hallucinated_feature(context):
    answer = (
        "Acme Cloud offers a Pro subscription for $29 per month "
        "with unlimited API access."
    )
    assert verify_answer_groundedness(answer, context) is False


# --------------------------------------------------
# Input validation tests
# --------------------------------------------------

def test_empty_answer(context):
    assert verify_answer_groundedness("", context) is False


def test_empty_context():
    assert verify_answer_groundedness(
        "Acme Cloud costs $29.", ""
    ) is False


def test_non_string_inputs():
    assert verify_answer_groundedness(
        None, "Some context"
    ) is False


# --------------------------------------------------
# Safe escalation tests
# --------------------------------------------------

def test_safe_escalation(context):
    answer = "Acme Cloud costs $999 per month."

    result = guard_answer(answer, context)

    assert result == SAFE_ESCALATION_MESSAGE


def test_valid_answer_is_preserved(context):
    answer = (
        "Acme Cloud offers a Pro subscription for $29 per month."
    )

    assert guard_answer(answer, context) == answer


def test_hallucinated_refund_triggers_escalation(context):
    answer = (
        "Acme Cloud offers a Pro subscription for $29 per month. "
        "It guarantees users a full refund at any time."
    )

    assert guard_answer(answer, context) == SAFE_ESCALATION_MESSAGE
