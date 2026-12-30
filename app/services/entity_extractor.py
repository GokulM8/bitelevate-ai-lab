
import re
import ipaddress
from dataclasses import dataclass
from typing import Optional


@dataclass
class ExtractedEntities:
    organization_id: Optional[str] = None
    cluster_region: Optional[str] = None
    error_code: Optional[str] = None
    ip_address: Optional[str] = None


# Compiled regular expressions
ORG_PATTERN = re.compile(
    r"\borg-[0-9]+\b",
    re.IGNORECASE
)

ERROR_PATTERN = re.compile(
    r"\bERR_[A-Z0-9_]+\b",
    re.IGNORECASE
)

REGION_PATTERN = re.compile(
    r"\b[a-z]{2}-[a-z]+-\d+\b",
    re.IGNORECASE
)

IP_PATTERN = re.compile(
    r"\bip\s*:\s*(\d{1,3}(?:\.\d{1,3}){3})\b",
    re.IGNORECASE
)


def extract_ticket_entities(text: str) -> ExtractedEntities:
    """
    Extract structured entities from an unstructured
    customer support ticket.

    Entities:
        - Organization ID
        - Cluster Region
        - Error Code
        - IP Address
    """

    if not isinstance(text, str):
        raise TypeError("Input text must be a string")

    organization_match = ORG_PATTERN.search(text)
    error_match = ERROR_PATTERN.search(text)
    region_match = REGION_PATTERN.search(text)
    ip_match = IP_PATTERN.search(text)

    # Validate IPv4 address
    valid_ip = None

    if ip_match:
        candidate_ip = ip_match.group(1)

        try:
            ipaddress.IPv4Address(candidate_ip)
            valid_ip = candidate_ip
        except ipaddress.AddressValueError:
            valid_ip = None

    return ExtractedEntities(
        organization_id=(
            organization_match.group(0)
            if organization_match else None
        ),
        cluster_region=(
            region_match.group(0)
            if region_match else None
        ),
        error_code=(
            error_match.group(0)
            if error_match else None
        ),
        ip_address=valid_ip
    )
