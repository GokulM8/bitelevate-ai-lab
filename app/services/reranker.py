
import re


def _tokenize(text: str) -> set[str]:
    """Normalize text and return its unique word tokens."""
    return set(re.findall(r"\b\w+\b", text.lower()))


def _jaccard_similarity(text_a: str, text_b: str) -> float:
    """Calculate Jaccard similarity between two passages."""
    tokens_a = _tokenize(text_a)
    tokens_b = _tokenize(text_b)

    union = tokens_a | tokens_b

    if not union:
        return 1.0

    intersection = tokens_a & tokens_b

    return len(intersection) / len(union)


def deduplicate_passages(
    passages: list[str],
    threshold: float = 0.8,
) -> list[str]:
    """
    Remove near-duplicate passages using Jaccard similarity.

    Preserves the first occurrence of each sufficiently unique passage.
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0.0 and 1.0")

    unique_passages: list[str] = []

    for passage in passages:
        if not isinstance(passage, str):
            raise TypeError("Every passage must be a string")

        if not passage.strip():
            continue

        is_duplicate = any(
            _jaccard_similarity(passage, existing) >= threshold
            for existing in unique_passages
        )

        if not is_duplicate:
            unique_passages.append(passage)

    return unique_passages
