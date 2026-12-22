
import re
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


_analyzer = SentimentIntensityAnalyzer()

HIGH_URGENCY_KEYWORDS = [
    "lawyer",
    "cancellation",
    "production down",
    "breach",
    "furious",
]

# Neutral customer-service request patterns
NEUTRAL_REQUEST_PATTERNS = [
    r"\bi would like an update\b",
    r"\bi want an update\b",
    r"\bplease provide an update\b",
    r"\bcan you provide an update\b",
    r"\bi am requesting an update\b",
]


def analyze_sentiment_and_urgency(text: str) -> dict:
    """
    Analyze customer sentiment and calculate urgency.

    Returns:
        sentiment_score: float (-1.0 to +1.0)
        sentiment_label: positive, neutral, or negative
        urgency_score: integer (1 to 5)
        escalate_to_tier_3: boolean
        detected_keywords: list
    """

    if not isinstance(text, str):
        raise TypeError("text must be a string")

    if not text.strip():
        raise ValueError("text cannot be empty")

    normalized_text = text.lower().strip()

    # 1. Detect neutral customer-service requests
    is_neutral_request = any(
        re.search(pattern, normalized_text)
        for pattern in NEUTRAL_REQUEST_PATTERNS
    )

    # 2. Calculate sentiment polarity
    sentiment_score = _analyzer.polarity_scores(text)["compound"]

    # Neutral requests should not be classified as positive
    if is_neutral_request:
        sentiment_score = 0.0

    # 3. Classify sentiment
    if sentiment_score >= 0.05:
        sentiment_label = "positive"
    elif sentiment_score <= -0.05:
        sentiment_label = "negative"
    else:
        sentiment_label = "neutral"

    # 4. Detect high-urgency keywords
    detected_keywords = [
        keyword
        for keyword in HIGH_URGENCY_KEYWORDS
        if re.search(
            rf"(?<!\w){re.escape(keyword)}(?!\w)",
            normalized_text
        )
    ]

    # 5. Calculate urgency
    urgency_score = 1

    if sentiment_score <= -0.05:
        urgency_score = 3

    if sentiment_score <= -0.5:
        urgency_score = 4

    if detected_keywords:
        urgency_score = 5

    # 6. Determine Tier 3 escalation
    escalate_to_tier_3 = urgency_score == 5

    return {
        "sentiment_score": round(sentiment_score, 4),
        "sentiment_label": sentiment_label,
        "urgency_score": urgency_score,
        "escalate_to_tier_3": escalate_to_tier_3,
        "detected_keywords": detected_keywords,
    }
