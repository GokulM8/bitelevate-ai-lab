
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.tools.crm_tools import (
    CRM_TOOLS,
    lookup_order,
    check_service_status,
    execute_tool,
)
from app.services import agent_service as agent_module


# --------------------------------------------------
# CRM TOOL TESTS
# --------------------------------------------------

def test_tool_definitions_exist():
    names = [
        tool["function"]["name"]
        for tool in CRM_TOOLS
    ]

    assert "lookup_order" in names
    assert "check_service_status" in names


def test_lookup_order_success():
    result = lookup_order("ORD-4491")

    assert result["success"] is True
    assert result["order"]["status"] == "IN_TRANSIT"
    assert result["order"]["estimated_delivery"] == "2027-01-02"


def test_lookup_order_case_insensitive():
    result = lookup_order("ord-4491")

    assert result["success"] is True


def test_lookup_order_not_found():
    result = lookup_order("ORD-9999")

    assert result["success"] is False
    assert result["error"] == "ORDER_NOT_FOUND"


def test_lookup_order_empty_id():
    with pytest.raises(ValueError):
        lookup_order("")


def test_check_service_status_success():
    result = check_service_status("api")

    assert result["success"] is True
    assert result["service"]["status"] == "HEALTHY"


def test_check_service_status_case_insensitive():
    result = check_service_status("API")

    assert result["success"] is True


def test_check_service_status_unknown():
    result = check_service_status("unknown")

    assert result["success"] is False
    assert result["error"] == "SERVICE_NOT_FOUND"


def test_execute_tool_lookup_order():
    result = execute_tool(
        "lookup_order",
        {"order_id": "ORD-4491"},
    )

    assert result["success"] is True


def test_execute_tool_unknown_function():
    with pytest.raises(ValueError):
        execute_tool(
            "delete_customer",
            {"customer_id": "123"},
        )


def test_execute_tool_rejects_extra_arguments():
    with pytest.raises(ValueError):
        execute_tool(
            "lookup_order",
            {
                "order_id": "ORD-4491",
                "admin": True,
            },
        )


def test_execute_tool_rejects_non_dict_arguments():
    with pytest.raises(ValueError):
        execute_tool("lookup_order", "ORD-4491")


# --------------------------------------------------
# MOCK AGENT CONVERSATION TESTS
# --------------------------------------------------

def test_agent_order_query():
    agent = agent_module.AgentService()

    result = agent.run("Where is order #ORD-4491?")

    assert "ORD-4491" in result
    assert "in transit" in result.lower()
    assert "2027-01-02" in result


def test_agent_service_query():
    agent = agent_module.AgentService()

    result = agent.run("Check the API service health")

    assert "healthy" in result.lower()


def test_agent_unknown_query():
    agent = agent_module.AgentService()

    result = agent.run("Can you help me?")

    assert "order ID" in result


def test_agent_rejects_empty_query():
    agent = agent_module.AgentService()

    with pytest.raises(ValueError):
        agent.run("")


def test_agent_rejects_invalid_round_limit():
    with pytest.raises(ValueError):
        agent_module.AgentService(max_tool_rounds=0)


# --------------------------------------------------
# REAL TOOL-CALL ORCHESTRATION WITH MOCKED LLM
# --------------------------------------------------

def test_agent_executes_llm_tool_call(monkeypatch):
    agent = agent_module.AgentService()

    tool_call = SimpleNamespace(
        id="call_001",
        function=SimpleNamespace(
            name="lookup_order",
            arguments=json.dumps({
                "order_id": "ORD-4491",
            }),
        ),
    )

    tool_response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=None,
                    tool_calls=[tool_call],
                )
            )
        ]
    )

    final_response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=(
                        "Order ORD-4491 is in transit "
                        "and will arrive on 2027-01-02."
                    ),
                    tool_calls=None,
                )
            )
        ]
    )

    completion = Mock(
        side_effect=[tool_response, final_response]
    )

    monkeypatch.setattr(
        agent_module.llm_service,
        "_use_mock",
        lambda: False,
    )

    monkeypatch.setattr(
        agent_module,
        "litellm",
        SimpleNamespace(completion=completion),
    )

    result = agent.run("Where is order ORD-4491?")

    assert "in transit" in result.lower()
    assert completion.call_count == 2

    second_messages = completion.call_args_list[1].kwargs["messages"]

    tool_messages = [
        message
        for message in second_messages
        if message["role"] == "tool"
    ]

    assert len(tool_messages) == 1
    assert tool_messages[0]["tool_call_id"] == "call_001"

    tool_result = json.loads(tool_messages[0]["content"])

    assert tool_result["success"] is True
    assert tool_result["order"]["order_id"] == "ORD-4491"


def test_agent_handles_malformed_tool_arguments(monkeypatch):
    agent = agent_module.AgentService()

    tool_call = SimpleNamespace(
        id="call_bad",
        function=SimpleNamespace(
            name="lookup_order",
            arguments="{invalid-json",
        ),
    )

    tool_response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=None,
                    tool_calls=[tool_call],
                )
            )
        ]
    )

    final_response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="I could not process the order lookup.",
                    tool_calls=None,
                )
            )
        ]
    )

    completion = Mock(
        side_effect=[tool_response, final_response]
    )

    monkeypatch.setattr(
        agent_module.llm_service,
        "_use_mock",
        lambda: False,
    )

    monkeypatch.setattr(
        agent_module,
        "litellm",
        SimpleNamespace(completion=completion),
    )

    result = agent.run("Find order ORD-4491")

    assert "could not process" in result.lower()

    tool_message = completion.call_args_list[1].kwargs["messages"][-1]

    assert tool_message["role"] == "tool"

    tool_result = json.loads(tool_message["content"])

    assert tool_result["success"] is False
    assert tool_result["error"] == "INVALID_TOOL_CALL"


def test_agent_provider_error(monkeypatch):
    agent = agent_module.AgentService()

    def failing_completion(**kwargs):
        raise RuntimeError("Provider unavailable")

    monkeypatch.setattr(
        agent_module.llm_service,
        "_use_mock",
        lambda: False,
    )

    monkeypatch.setattr(
        agent_module,
        "litellm",
        SimpleNamespace(completion=failing_completion),
    )

    with pytest.raises(agent_module.AgentServiceError):
        agent.run("Where is order ORD-4491?")


def test_agent_maximum_tool_rounds(monkeypatch):
    agent = agent_module.AgentService(max_tool_rounds=2)

    tool_call = SimpleNamespace(
        id="call_repeat",
        function=SimpleNamespace(
            name="lookup_order",
            arguments=json.dumps({"order_id": "ORD-4491"}),
        ),
    )

    repeated_tool_response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=None,
                    tool_calls=[tool_call],
                )
            )
        ]
    )

    completion = Mock(return_value=repeated_tool_response)

    monkeypatch.setattr(
        agent_module.llm_service,
        "_use_mock",
        lambda: False,
    )

    monkeypatch.setattr(
        agent_module,
        "litellm",
        SimpleNamespace(completion=completion),
    )

    with pytest.raises(agent_module.AgentServiceError):
        agent.run("Where is order ORD-4491?")

    assert completion.call_count == 2
