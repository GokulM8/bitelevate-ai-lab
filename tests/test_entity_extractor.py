
import pytest

from app.services.entity_extractor import extract_ticket_entities


def test_extract_all_entities():
    text = (
        "My tenant org-9921 failed with error "
        "ERR_DATABASE_TIMEOUT on cluster us-east-2. "
        "Server IP: 192.168.1.100"
    )

    result = extract_ticket_entities(text)

    assert result.organization_id == "org-9921"
    assert result.cluster_region == "us-east-2"
    assert result.error_code == "ERR_DATABASE_TIMEOUT"
    assert result.ip_address == "192.168.1.100"


def test_extract_organization_id():
    result = extract_ticket_entities(
        "Organization org-12345 encountered a problem."
    )

    assert result.organization_id == "org-12345"


def test_extract_error_code():
    result = extract_ticket_entities(
        "System returned ERR_AUTHENTICATION_FAILED."
    )

    assert result.error_code == "ERR_AUTHENTICATION_FAILED"


def test_extract_cluster_region():
    result = extract_ticket_entities(
        "Deployment failed in ap-south-1."
    )

    assert result.cluster_region == "ap-south-1"


def test_extract_ip_address():
    result = extract_ticket_entities(
        "Connection failed at ip: 10.0.0.1"
    )

    assert result.ip_address == "10.0.0.1"


def test_missing_entities():
    result = extract_ticket_entities(
        "The application is running slowly."
    )

    assert result.organization_id is None
    assert result.cluster_region is None
    assert result.error_code is None
    assert result.ip_address is None


def test_invalid_ip_address():
    result = extract_ticket_entities(
        "Server IP: ip: 999.999.999.999"
    )

    assert result.ip_address is None


def test_messy_customer_complaint():
    text = """
    Hey support!!!
    Our tenant (ORG-7788) keeps failing.
    Getting ERR_DATABASE_TIMEOUT repeatedly.
    Cluster: US-EAST-2.
    IP: 172.16.0.10.
    Please fix ASAP!!!
    """

    result = extract_ticket_entities(text)

    assert result.organization_id == "ORG-7788"
    assert result.error_code == "ERR_DATABASE_TIMEOUT"
    assert result.cluster_region == "US-EAST-2"
    assert result.ip_address == "172.16.0.10"


def test_empty_input():
    result = extract_ticket_entities("")

    assert result.organization_id is None
    assert result.cluster_region is None
    assert result.error_code is None
    assert result.ip_address is None


def test_non_string_input():
    with pytest.raises(TypeError):
        extract_ticket_entities(None)
