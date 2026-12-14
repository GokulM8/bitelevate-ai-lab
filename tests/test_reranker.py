
import pytest

from app.services.reranker import deduplicate_passages


def test_identical_passages():
    passages = [
        "Machine learning improves search accuracy.",
        "Machine learning improves search accuracy.",
    ]

    result = deduplicate_passages(passages)

    assert len(result) == 1


def test_near_duplicate_passages():
    passages = [
        "Machine learning improves search accuracy significantly.",
        "Machine learning improves search accuracy.",
    ]

    result = deduplicate_passages(passages, threshold=0.8)

    assert len(result) == 1


def test_unique_passages():
    passages = [
        "Machine learning improves search accuracy.",
        "Cloud computing provides scalable infrastructure.",
    ]

    result = deduplicate_passages(passages)

    assert len(result) == 2


def test_empty_input():
    assert deduplicate_passages([]) == []


def test_single_passage():
    passages = ["Artificial intelligence is transforming industries."]

    assert deduplicate_passages(passages) == passages


def test_custom_threshold():
    passages = [
        "Python is a popular programming language.",
        "Python is a popular programming language for developers.",
    ]

    result = deduplicate_passages(passages, threshold=0.95)

    assert len(result) == 2


def test_empty_strings_are_skipped():
    passages = ["", "   ", "Machine learning is useful."]

    result = deduplicate_passages(passages)

    assert result == ["Machine learning is useful."]


def test_invalid_threshold():
    with pytest.raises(ValueError):
        deduplicate_passages(["Hello world"], threshold=1.5)


def test_non_string_passage():
    with pytest.raises(TypeError):
        deduplicate_passages(["Hello", 123])


def test_original_input_is_not_modified():
    passages = ["Hello world", "Hello world"]

    deduplicate_passages(passages)

    assert len(passages) == 2
