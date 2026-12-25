
# app/services/pii_masker.py

import re


# --------------------------------------------------
# Redaction Tokens
# --------------------------------------------------

EMAIL_TOKEN = "[EMAIL_REDACTED]"
PHONE_TOKEN = "[PHONE_REDACTED]"
CREDIT_CARD_TOKEN = "[CREDIT_CARD_REDACTED]"
SSN_TOKEN = "[SSN_REDACTED]"
AADHAAR_TOKEN = "[AADHAAR_REDACTED]"


# --------------------------------------------------
# PII Detection Patterns
# --------------------------------------------------

# Email addresses
EMAIL_PATTERN = re.compile(
    r"(?<![\w.+-])"
    r"[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+"
    r"@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+"
    r"(?![\w.-])"
)


# US Social Security Number: XXX-XX-XXXX
SSN_PATTERN = re.compile(
    r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)"
)


# Aadhaar: 12 digits
# Supports continuous, space-separated and hyphen-separated formats.
# Prevents matching partial credit card sequences.
AADHAAR_PATTERN = re.compile(
    r"(?<!\d)"
    r"(?<!\d[ -])"
    r"(?:\d{4}[ -]\d{4}[ -]\d{4}|\d{12})"
    r"(?!\d|[ -]\d)"
)


# Credit card candidate: 13–19 digits
# Supports spaces and hyphens.
CREDIT_CARD_PATTERN = re.compile(
    r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)"
)


# Phone numbers
PHONE_PATTERN = re.compile(
    r"(?<!\w)"
    r"(?:"
    r"\+91[\s.-]?[6-9]\d{4}[\s.-]?\d{5}"
    r"|"
    r"\+?\d{1,3}[\s.-]?"
    r"\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}"
    r"|"
    r"\(?[6-9]\d{4}\)?[\s.-]?\d{5}"
    r"|"
    r"\d{3}[\s.-]\d{3}[\s.-]\d{4}"
    r")"
    r"(?!\w)"
)


# --------------------------------------------------
# Credit Card Validation
# --------------------------------------------------

def _passes_luhn(number: str) -> bool:
    """
    Validate a credit card number using the Luhn algorithm.
    """

    digits = [
        int(char)
        for char in number
        if char.isdigit()
    ]

    if not 13 <= len(digits) <= 19:
        return False

    checksum = 0

    for index, digit in enumerate(reversed(digits)):

        if index % 2 == 1:
            digit *= 2

            if digit > 9:
                digit -= 9

        checksum += digit

    return checksum % 10 == 0


# --------------------------------------------------
# Credit Card Masking
# --------------------------------------------------

def _mask_credit_cards(text: str) -> str:
    """
    Mask only credit card candidates passing Luhn validation.
    Invalid candidates remain unchanged.
    """

    def replace(match: re.Match) -> str:

        candidate = match.group()

        if _passes_luhn(candidate):
            return CREDIT_CARD_TOKEN

        return candidate

    return CREDIT_CARD_PATTERN.sub(replace, text)


# --------------------------------------------------
# Main PII Masking Function
# --------------------------------------------------

def mask_pii_entities(text: str) -> str:
    """
    Detect and redact sensitive customer information.

    Supported entities:
        - Email addresses
        - Phone numbers
        - Credit card numbers (Luhn validated)
        - Social Security Numbers
        - Aadhaar numbers

    Args:
        text: Original customer input.

    Returns:
        Customer text with detected PII replaced by
        standardized redaction tokens.

    Raises:
        TypeError: If the input is not a string.
    """

    if not isinstance(text, str):
        raise TypeError("text must be a string")

    if not text:
        return text

    # 1. Social Security Numbers
    text = SSN_PATTERN.sub(SSN_TOKEN, text)

    # 2. Credit cards (Luhn validation)
    text = _mask_credit_cards(text)

    # 3. Aadhaar numbers
    text = AADHAAR_PATTERN.sub(AADHAAR_TOKEN, text)

    # 4. Email addresses
    text = EMAIL_PATTERN.sub(EMAIL_TOKEN, text)

    # 5. Phone numbers
    text = PHONE_PATTERN.sub(PHONE_TOKEN, text)

    return text
