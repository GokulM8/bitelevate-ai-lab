
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.schemas.ticket_analysis import TicketAnalysisOutput

from app.services import structured_output
from app.services.structured_output import (
    call_llm_with_structured_schema,
    extract_json,
    StructuredOutputValidationError,
)


VALID_OUTPUT = {
    "root_cause": "Database connection pool exhaustion.",
    "customer_impact": "Production users experience request timeouts.",
    "recommended_fix": "Inspect connection leaks and pool configuration.",
    "reproducibility_score": 85,
}


def make_llm_response(content):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content)
            )
        ]
    )


@pytest.fixture
def mock_llm(monkeypatch):
    """
    Configure a fake LiteLLM provider.
    """

    completion = Mock(
        return_value=make_llm_response(
            json.dumps(VALID_OUTPUT)
        )
    )

    fake_litellm = SimpleNamespace(
        completion=completion
    )

    monkeypatch.setattr(
        structured_output,
        "litellm",
        fake_litellm,
    )

    monkeypatch.setattr(
        structured_output.llm_service,
        "_use_mock",
        lambda: False,
    )

    return completion


def test_valid_json_returns_pydantic_object(mock_llm):
    result = call_llm_with_structured_schema(
        "Analyze this database outage.",
        TicketAnalysisOutput,
    )

    assert isinstance(result, TicketAnalysisOutput)
    assert result.root_cause == VALID_OUTPUT["root_cause"]
    assert result.reproducibility_score == 85


def test_invalid_json_triggers_retry(mock_llm):
    mock_llm.side_effect = [
        make_llm_response("{invalid json"),
        make_llm_response(json.dumps(VALID_OUTPUT)),
    ]

    result = call_llm_with_structured_schema(
        "Analyze this ticket.",
        TicketAnalysisOutput,
    )

    assert isinstance(result, TicketAnalysisOutput)
    assert mock_llm.call_count == 2

    second_system_prompt = mock_llm.call_args_list[1].kwargs[
        "messages"
    ][0]["content"]

    assert "PREVIOUS RESPONSE FAILED VALIDATION" in second_system_prompt


def test_missing_field_triggers_retry(mock_llm):
    invalid_output = {
        "root_cause": "Database failure.",
        "customer_impact": "Users experience downtime.",
    }

    mock_llm.side_effect = [
        make_llm_response(json.dumps(invalid_output)),
        make_llm_response(json.dumps(VALID_OUTPUT)),
    ]

    result = call_llm_with_structured_schema(
        "Analyze ticket.",
        TicketAnalysisOutput,
    )

    assert result.recommended_fix == VALID_OUTPUT["recommended_fix"]
    assert mock_llm.call_count == 2


def test_invalid_score_triggers_retry(mock_llm):
    invalid_output = VALID_OUTPUT.copy()
    invalid_output["reproducibility_score"] = 150

    mock_llm.side_effect = [
        make_llm_response(json.dumps(invalid_output)),
        make_llm_response(json.dumps(VALID_OUTPUT)),
    ]

    result = call_llm_with_structured_schema(
        "Analyze ticket.",
        TicketAnalysisOutput,
    )

    assert result.reproducibility_score == 85
    assert mock_llm.call_count == 2


def test_extra_fields_are_rejected(mock_llm):
    invalid_output = VALID_OUTPUT.copy()
    invalid_output["unexpected_field"] = "unexpected"

    mock_llm.side_effect = [
        make_llm_response(json.dumps(invalid_output)),
        make_llm_response(json.dumps(VALID_OUTPUT)),
    ]

    result = call_llm_with_structured_schema(
        "Analyze ticket.",
        TicketAnalysisOutput,
    )

    assert isinstance(result, TicketAnalysisOutput)
    assert mock_llm.call_count == 2


def test_markdown_json_is_supported(mock_llm):
    mock_llm.return_value = make_llm_response(
        f"```json\n{json.dumps(VALID_OUTPUT)}\n```"
    )

    result = call_llm_with_structured_schema(
        "Analyze ticket.",
        TicketAnalysisOutput,
    )

    assert result.reproducibility_score == 85


def test_introductory_text_triggers_retry(mock_llm):
    mock_llm.side_effect = [
        make_llm_response(
            "Sure, here is your JSON:\n"
            + json.dumps(VALID_OUTPUT)
        ),
        make_llm_response(json.dumps(VALID_OUTPUT)),
    ]

    result = call_llm_with_structured_schema(
        "Analyze ticket.",
        TicketAnalysisOutput,
    )

    assert isinstance(result, TicketAnalysisOutput)
    assert mock_llm.call_count == 2


def test_all_retries_exhausted(mock_llm):
    mock_llm.return_value = make_llm_response(
        "{invalid json"
    )

    with pytest.raises(StructuredOutputValidationError):
        call_llm_with_structured_schema(
            "Analyze ticket.",
            TicketAnalysisOutput,
            max_retries=2,
        )

    assert mock_llm.call_count == 3


def test_empty_prompt_is_rejected(mock_llm):
    with pytest.raises(ValueError):
        call_llm_with_structured_schema(
            "",
            TicketAnalysisOutput,
        )

    mock_llm.assert_not_called()


def test_non_pydantic_schema_is_rejected(mock_llm):
    with pytest.raises(TypeError):
        call_llm_with_structured_schema(
            "Analyze ticket.",
            dict,
        )

    mock_llm.assert_not_called()


def test_extract_plain_json():
    result = extract_json(json.dumps(VALID_OUTPUT))

    assert json.loads(result) == VALID_OUTPUT


def test_extract_markdown_json():
    response = f"```json\n{json.dumps(VALID_OUTPUT)}\n```"

    result = extract_json(response)

    assert json.loads(result) == VALID_OUTPUT


def test_empty_response_rejected_by_extractor():
    with pytest.raises(ValueError):
        extract_json("")


def test_zero_retries_means_one_attempt(mock_llm):
    mock_llm.return_value = make_llm_response("{invalid")

    with pytest.raises(StructuredOutputValidationError):
        call_llm_with_structured_schema(
            "Analyze ticket.",
            TicketAnalysisOutput,
            max_retries=0,
        )

    assert mock_llm.call_count == 1


def test_negative_retries_rejected(mock_llm):
    with pytest.raises(ValueError):
        call_llm_with_structured_schema(
            "Analyze ticket.",
            TicketAnalysisOutput,
            max_retries=-1,
        )

    mock_llm.assert_not_called()


def test_non_integer_retries_rejected(mock_llm):
    with pytest.raises(TypeError):
        call_llm_with_structured_schema(
            "Analyze ticket.",
            TicketAnalysisOutput,
            max_retries=1.5,
        )

    mock_llm.assert_not_called()


def test_twenty_consecutive_valid_calls(mock_llm):
    for _ in range(20):
        result = call_llm_with_structured_schema(
            "Analyze a production database ticket.",
            TicketAnalysisOutput,
        )

        assert isinstance(result, TicketAnalysisOutput)
        assert result.reproducibility_score == 85

    assert mock_llm.call_count == 20


def test_provider_failure_raises_controlled_exception(mock_llm):
    mock_llm.side_effect = RuntimeError("Provider unavailable")

    from app.services.structured_output import StructuredOutputError

    with pytest.raises(StructuredOutputError):
        call_llm_with_structured_schema(
            "Analyze ticket.",
            TicketAnalysisOutput,
        )

    assert mock_llm.call_count == 1


def test_model_returns_no_choices(mock_llm):
    mock_llm.return_value = SimpleNamespace(choices=[])

    with pytest.raises(StructuredOutputValidationError):
        call_llm_with_structured_schema(
            "Analyze ticket.",
            TicketAnalysisOutput,
            max_retries=0,
        )

    assert mock_llm.call_count == 1
