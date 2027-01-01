
import pytest

from app.services.triage_pipeline import process_ticket


def test_enterprise_urgent_ticket_gets_tier_3():
    result = process_ticket(
        subject="Production outage",
        content=(
            "I am furious! Production down. "
            "Our enterprise operations are blocked."
        ),
        customer_type="ENTERPRISE",
    )

    assert result["priority"] == "PRIORITY_URGENT_TIER_3"
    assert result["assigned_tier"] == 3
    assert result["sla_minutes"] == 15
    assert result["sentiment"]["urgency_score"] == 5


def test_standard_urgent_ticket_gets_tier_2():
    result = process_ticket(
        subject="Production down",
        content="The production down issue is affecting our users.",
        customer_type="STANDARD",
    )

    assert result["priority"] == "PRIORITY_URGENT_TIER_2"
    assert result["assigned_tier"] == 2


def test_account_access_classification():
    result = process_ticket(
        subject="Login failure",
        content="I cannot log into my account.",
    )

    assert result["intent"]["primary_intent"] == "ACCOUNT_ACCESS"


def test_billing_dispute_classification():
    result = process_ticket(
        subject="Incorrect payment",
        content="I was charged twice for my subscription.",
    )

    assert result["intent"]["primary_intent"] == "BILLING_DISPUTE"


def test_system_outage_classification():
    result = process_ticket(
        subject="Server unavailable",
        content="Our API is unavailable for all users.",
    )

    assert result["intent"]["primary_intent"] == "SYSTEM_OUTAGE"


def test_feature_request_classification():
    result = process_ticket(
        subject="New feature",
        content="Please add dark mode to the dashboard.",
    )

    assert result["intent"]["primary_intent"] == "FEATURE_REQUEST"


def test_bug_report_classification():
    result = process_ticket(
        subject="Application bug",
        content="The application crashes when I upload a file.",
    )

    assert result["intent"]["primary_intent"] == "BUG_REPORT"


def test_pii_is_masked():
    result = process_ticket(
        subject="Account support",
        content="Contact me at customer@example.com",
    )

    assert "customer@example.com" not in result["masked_text"]
    assert "[EMAIL_REDACTED]" in result["masked_text"]


def test_entity_extraction():
    result = process_ticket(
        subject="Infrastructure issue",
        content=(
            "Organization org-123 encountered "
            "ERR_DATABASE in ap-south-1 "
            "at ip:192.168.1.10"
        ),
    )

    entities = result["entities"]

    assert entities["organization_id"] == "org-123"
    assert entities["error_code"] == "ERR_DATABASE"
    assert entities["cluster_region"] == "ap-south-1"
    assert entities["ip_address"] == "192.168.1.10"


def test_empty_subject_is_rejected():
    with pytest.raises(ValueError):
        process_ticket(
            subject=" ",
            content="My application is not working.",
        )
