
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.services import react_agent as module


def test_agent_initialization():
    agent = module.ReActAgent()
    assert agent.max_iterations == 4


def test_invalid_iteration_limit():
    with pytest.raises(ValueError):
        module.ReActAgent(max_iterations=0)


def test_invalid_iteration_type():
    with pytest.raises(ValueError):
        module.ReActAgent(max_iterations=2.5)


def test_parse_action():
    response = """
    Thought: Check worker health.
    Action: check_service_status
    Action Input: {"service_name": "worker"}
    """

    result = module.parse_react_response(response)

    assert result["type"] == "action"
    assert result["action"] == "check_service_status"
    assert result["arguments"]["service_name"] == "worker"


def test_parse_final_answer():
    response = """
    Thought: Investigation is complete.
    Final Answer: Worker service is degraded.
    """

    result = module.parse_react_response(response)

    assert result["type"] == "final"
    assert result["answer"] == "Worker service is degraded."


def test_parse_invalid_json():
    response = """
    Thought: Check worker.
    Action: check_service_status
    Action Input: {invalid-json}
    """

    with pytest.raises(module.ReActAgentError):
        module.parse_react_response(response)


def test_parse_missing_action_input():
    response = """
    Thought: Check worker.
    Action: check_service_status
    """

    with pytest.raises(module.ReActAgentError):
        module.parse_react_response(response)


def test_parse_empty_response():
    with pytest.raises(module.ReActAgentError):
        module.parse_react_response("")


def test_mock_order_lookup():
    agent = module.ReActAgent()

    result = agent.run_with_trace(
        "Where is order ORD-4491?"
    )

    assert "ORD-4491" in result["answer"]
    assert result["iterations"] == 1
    assert result["steps"][0]["action"] == "lookup_order"


def test_mock_multi_step_investigation():
    agent = module.ReActAgent()

    result = agent.run_with_trace(
        "The server is slow. Investigate worker and database health."
    )

    assert result["iterations"] == 2
    assert len(result["steps"]) == 2

    services = [
        step["arguments"]["service_name"]
        for step in result["steps"]
    ]

    assert services == ["worker", "database"]
    assert "DEGRADED" in result["answer"]
    assert "HEALTHY" in result["answer"]


def test_mock_agent_respects_iteration_limit():
    agent = module.ReActAgent(max_iterations=1)

    result = agent.run_with_trace(
        "Investigate worker, database and API health."
    )

    assert result["iterations"] == 1
    assert len(result["steps"]) == 1


def test_run_returns_string():
    agent = module.ReActAgent()

    result = agent.run("Where is order ORD-4491?")

    assert isinstance(result, str)
    assert "ORD-4491" in result


def test_empty_query_rejected():
    agent = module.ReActAgent()

    with pytest.raises(ValueError):
        agent.run_with_trace("")


def test_llm_react_loop(monkeypatch):
    agent = module.ReActAgent()

    action_response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=(
                        "Thought: Check worker health.\n"
                        "Action: check_service_status\n"
                        'Action Input: {"service_name": "worker"}'
                    )
                )
            )
        ]
    )

    final_response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=(
                        "Thought: The health check is complete.\n"
                        "Final Answer: Worker service is degraded."
                    )
                )
            )
        ]
    )

    completion = Mock(
        side_effect=[action_response, final_response]
    )

    monkeypatch.setattr(
        module.llm_service,
        "_use_mock",
        lambda: False,
    )

    monkeypatch.setattr(
        module,
        "litellm",
        SimpleNamespace(completion=completion),
    )

    result = agent.run_with_trace(
        "Investigate worker health."
    )

    assert "degraded" in result["answer"].lower()
    assert result["iterations"] == 2
    assert len(result["steps"]) == 1
    assert completion.call_count == 2

    second_messages = completion.call_args_list[1].kwargs["messages"]

    assert any(
        "Observation:" in message.get("content", "")
        for message in second_messages
    )


def test_llm_maximum_iteration_limit(monkeypatch):
    agent = module.ReActAgent(max_iterations=2)

    action_response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=(
                        "Thought: Check worker.\n"
                        "Action: check_service_status\n"
                        'Action Input: {"service_name": "worker"}'
                    )
                )
            )
        ]
    )

    completion = Mock(return_value=action_response)

    monkeypatch.setattr(
        module.llm_service,
        "_use_mock",
        lambda: False,
    )

    monkeypatch.setattr(
        module,
        "litellm",
        SimpleNamespace(completion=completion),
    )

    result = agent.run_with_trace("Investigate worker health.")

    assert result["iterations"] == 2
    assert len(result["steps"]) == 2
    assert completion.call_count == 2


def test_llm_provider_failure(monkeypatch):
    agent = module.ReActAgent()

    def failing_completion(**kwargs):
        raise RuntimeError("Provider unavailable")

    monkeypatch.setattr(
        module.llm_service,
        "_use_mock",
        lambda: False,
    )

    monkeypatch.setattr(
        module,
        "litellm",
        SimpleNamespace(completion=failing_completion),
    )

    with pytest.raises(module.ReActAgentError):
        agent.run_with_trace("Investigate worker health.")


def test_unknown_tool_is_rejected_in_llm_loop(monkeypatch):
    agent = module.ReActAgent()

    action_response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=(
                        "Thought: Attempt an unsupported action.\n"
                        "Action: delete_database\n"
                        "Action Input: {}"
                    )
                )
            )
        ]
    )

    final_response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=(
                        "Thought: The action was rejected.\n"
                        "Final Answer: Unsupported tool was rejected."
                    )
                )
            )
        ]
    )

    completion = Mock(
        side_effect=[action_response, final_response]
    )

    monkeypatch.setattr(
        module.llm_service,
        "_use_mock",
        lambda: False,
    )

    monkeypatch.setattr(
        module,
        "litellm",
        SimpleNamespace(completion=completion),
    )

    result = agent.run_with_trace("Investigate the database.")

    assert "rejected" in result["answer"].lower()

    observation_message = completion.call_args_list[1].kwargs["messages"][-1]

    observation = observation_message["content"]

    assert "TOOL_EXECUTION_ERROR" in observation
    assert "Unsupported tool" in observation
