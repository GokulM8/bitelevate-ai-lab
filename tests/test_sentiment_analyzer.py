
import pytest

from app.services.sentiment_analyzer import (
    analyze_sentiment_and_urgency,
)


def test_positive_sentiment():
    result = analyze_sentiment_and_urgency(
        "Thank you! Your support team is amazing."
    )

    assert result["sentiment_score"] > 0
    assert result["sentiment_label"] == "positive"
    assert result["urgency_score"] == 1
    assert result["escalate_to_tier_3"] is False


def test_neutral_sentiment():
    result = analyze_sentiment_and_urgency(
        "I would like an update on my subscription."
    )

    assert result["sentiment_label"] == "neutral"
    assert result["urgency_score"] == 1
    assert result["escalate_to_tier_3"] is False


def test_furious_customer_escalation():
    result = analyze_sentiment_and_urgency(
        "I am absolutely furious! "
        "Cancel my subscription. I will contact my lawyer."
    )

    assert result["sentiment_score"] < 0
    assert result["sentiment_label"] == "negative"
    assert result["urgency_score"] == 5
    assert result["escalate_to_tier_3"] is True


def test_production_down_escalation():
    result = analyze_sentiment_and_urgency(
        "Our production down situation needs immediate attention."
    )

    assert result["urgency_score"] == 5
    assert result["escalate_to_tier_3"] is True


def test_empty_text():
    with pytest.raises(ValueError):
        analyze_sentiment_and_urgency("")


def test_invalid_input():
    with pytest.raises(TypeError):
        analyze_sentiment_and_urgency(None)
