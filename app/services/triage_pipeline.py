
# app/services/triage_pipeline.py

from dataclasses import asdict
from typing import Any, Dict

from app.services.pii_masker import mask_pii_entities
from app.services.entity_extractor import extract_ticket_entities
from app.services.intent_classifier import classify_ticket_intent
from app.services.sentiment_analyzer import analyze_sentiment_and_urgency


# --------------------------------------------------
# SLA Configuration
# --------------------------------------------------

SLA_POLICIES = {
    "URGENT_TIER_3": 15,
    "URGENT_TIER_2": 30,
    "HIGH_TIER_2": 60,
    "NORMAL_TIER_1": 240,
    "LOW_TIER_1": 1440,
}


# --------------------------------------------------
# Customer Type Normalization
# --------------------------------------------------

def normalize_customer_type(customer_type: str) -> str:
    """
    Normalize customer type.

    Supported:
        ENTERPRISE
        STANDARD
    """

    if not isinstance(customer_type, str):
        raise TypeError("customer_type must be a string")

    normalized = customer_type.strip().upper()

    if normalized not in {"ENTERPRISE", "STANDARD"}:
        raise ValueError(
            "customer_type must be ENTERPRISE or STANDARD"
        )

    return normalized


# --------------------------------------------------
# Priority and SLA Assignment
# --------------------------------------------------

def assign_priority(
    urgency_score: int,
    customer_type: str,
) -> Dict[str, Any]:
    """
    Assign ticket priority, escalation tier and SLA.

    Enterprise tickets with urgency score 5
    automatically receive Tier 3 escalation.
    """

    if not 1 <= urgency_score <= 5:
        raise ValueError("urgency_score must be between 1 and 5")

    if urgency_score == 5 and customer_type == "ENTERPRISE":
        priority = "PRIORITY_URGENT_TIER_3"
        tier = 3
        sla = SLA_POLICIES["URGENT_TIER_3"]

    elif urgency_score == 5:
        priority = "PRIORITY_URGENT_TIER_2"
        tier = 2
        sla = SLA_POLICIES["URGENT_TIER_2"]

    elif urgency_score == 4:
        priority = "PRIORITY_HIGH_TIER_2"
        tier = 2
        sla = SLA_POLICIES["HIGH_TIER_2"]

    elif urgency_score >= 2:
        priority = "PRIORITY_NORMAL_TIER_1"
        tier = 1
        sla = SLA_POLICIES["NORMAL_TIER_1"]

    else:
        priority = "PRIORITY_LOW_TIER_1"
        tier = 1
        sla = SLA_POLICIES["LOW_TIER_1"]

    return {
        "priority": priority,
        "assigned_tier": tier,
        "sla_minutes": sla,
    }


# --------------------------------------------------
# Main Ticket Triage Pipeline
# --------------------------------------------------

def process_ticket(
    subject: str,
    content: str,
    customer_type: str = "STANDARD",
) -> Dict[str, Any]:
    """
    Execute the complete automated ticket triage pipeline.

    Processing stages:
        1. Input validation
        2. PII masking
        3. Entity extraction
        4. Intent classification
        5. Sentiment and urgency analysis
        6. Priority and SLA assignment

    Returns:
        Comprehensive ticket triage result.
    """

    # 1. Validate input
    if not isinstance(subject, str) or not subject.strip():
        raise ValueError("Ticket subject cannot be empty")

    if not isinstance(content, str) or not content.strip():
        raise ValueError("Ticket content cannot be empty")

    customer_type = normalize_customer_type(customer_type)

    # 2. Combine and mask ticket information
    combined_text = f"{subject.strip()}\n{content.strip()}"

    masked_text = mask_pii_entities(combined_text)

    # 3. Extract entities from masked text
    extracted_entities = extract_ticket_entities(masked_text)

    entities = asdict(extracted_entities)

    # 4. Classify ticket intent
    intent_result = classify_ticket_intent(masked_text)

    intent = {
        "primary_intent": intent_result.primary_intent,
        "confidence": round(intent_result.confidence, 4),
        "secondary_candidates": [
            {
                "intent": candidate.intent,
                "confidence": round(candidate.confidence, 4),
            }
            for candidate in intent_result.secondary_candidates
        ],
    }

    # 5. Analyze sentiment and urgency
    sentiment = analyze_sentiment_and_urgency(masked_text)

    # 6. Assign priority and SLA
    routing = assign_priority(
        urgency_score=sentiment["urgency_score"],
        customer_type=customer_type,
    )

    # 7. Construct response
    return {
        "customer_type": customer_type,
        "masked_text": masked_text,
        "intent": intent,
        "entities": entities,
        "sentiment": sentiment,
        "priority": routing["priority"],
        "assigned_tier": routing["assigned_tier"],
        "sla_minutes": routing["sla_minutes"],
    }
