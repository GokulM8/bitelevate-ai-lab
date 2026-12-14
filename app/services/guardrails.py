
import re
import unicodedata


SAFE_ESCALATION_MESSAGE = (
    "I'm unable to verify all the information in the available "
    "source material. Please contact our support team for "
    "accurate assistance."
)


def _normalize_text(text: str) -> str:
    """Normalize text for consistent comparisons."""
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"\s+", " ", text).strip().casefold()


def _extract_numbers(text: str) -> set[str]:
    """Extract numerical values, including currencies and units."""
    pattern = (
        r"(?<!\w)"
        r"(?:[$€£₹]\s*)?"
        r"\d[\d,]*(?:\.\d+)?"
        r"\s*(?:%|percent|percentage|"
        r"USD|INR|EUR|GBP|days?|months?|years?|"
        r"GB|MB|TB|hours?|minutes?)?"
        r"(?!\w)"
    )

    return {
        _normalize_text(match)
        for match in re.findall(pattern, text, re.IGNORECASE)
    }


def _extract_dates(text: str) -> set[str]:
    """Extract common date formats."""
    patterns = [
        r"\b\d{4}-\d{1,2}-\d{1,2}\b",
        r"\b\d{1,2}/\d{1,2}/\d{2,4}\b",
        r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|"
        r"Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
        r"Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|"
        r"Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2},?"
        r"(?:\s+\d{4})?\b",
    ]

    dates = set()

    for pattern in patterns:
        dates.update(
            _normalize_text(match)
            for match in re.findall(pattern, text, re.IGNORECASE)
        )

    return dates


def _extract_entities(text: str) -> set[str]:
    """Extract potential named entities using capitalization."""
    pattern = (
        r"\b[A-Z][a-zA-Z0-9&.-]*"
        r"(?:\s+(?:[A-Z][a-zA-Z0-9&.-]*)){0,4}\b"
    )

    ignored = {
        "I", "The", "A", "An", "This", "That",
        "It", "We", "They", "He", "She",
        "However", "Therefore", "Additionally",
        "According", "Please", "Note",
    }

    entities = set()

    for match in re.findall(pattern, text):
        words = match.split()

        if words[0] in ignored:
            continue

        entities.add(_normalize_text(match))

    return entities


def _extract_claims(text: str) -> list[str]:
    """Split an answer into individual sentences."""
    return [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", text.strip())
        if sentence.strip()
    ]


def _verify_claims(answer: str, context: str) -> bool:
    """
    Perform conservative lexical verification of individual claims.

    This catches claims containing meaningful words that do not
    appear in the source context. It is not semantic entailment.
    """

    context_words = set(
        re.findall(r"\b\w+\b", _normalize_text(context))
    )

    stopwords = {
        "the", "a", "an", "is", "are", "was", "were",
        "and", "or", "but", "to", "of", "in", "on",
        "for", "with", "this", "that", "it", "they",
        "he", "she", "we", "you", "i", "has", "have",
        "had", "can", "could", "will", "would",
        "may", "might", "be", "been", "being",
        "at", "by", "from", "as", "its", "their",
        "there", "here", "also"
    }

    for claim in _extract_claims(answer):

        claim_words = {
            word
            for word in re.findall(
                r"\b\w+\b",
                _normalize_text(claim)
            )
            if word not in stopwords and len(word) > 1
        }

        if not claim_words.issubset(context_words):
            return False

    return True


def verify_answer_groundedness(
    answer: str,
    context: str
) -> bool:
    """
    Verify whether answer entities, numbers, dates and lexical
    claim content are supported by the provided source context.

    Returns:
        True: Extracted signals and lexical claims are supported.
        False: Unsupported signals or claims are detected.
    """

    if not isinstance(answer, str) or not isinstance(context, str):
        return False

    if not answer.strip() or not context.strip():
        return False

    normalized_context = _normalize_text(context)

    answer_entities = _extract_entities(answer)
    answer_numbers = _extract_numbers(answer)
    answer_dates = _extract_dates(answer)

    context_entities = _extract_entities(context)
    context_numbers = _extract_numbers(context)
    context_dates = _extract_dates(context)

    # 1. Verify named entities.
    if not answer_entities.issubset(context_entities):
        return False

    # 2. Verify numerical figures.
    if not answer_numbers.issubset(context_numbers):
        return False

    # 3. Verify dates.
    if not answer_dates.issubset(context_dates):
        return False

    # 4. Verify entity text against the original context.
    for entity in answer_entities:
        if entity not in normalized_context:
            return False

    # 5. Verify individual claims.
    if not _verify_claims(answer, context):
        return False

    return True


def guard_answer(answer: str, context: str) -> str:
    """
    Return the original answer if grounded.
    Otherwise, return a safe escalation message.
    """

    if verify_answer_groundedness(answer, context):
        return answer

    return SAFE_ESCALATION_MESSAGE
