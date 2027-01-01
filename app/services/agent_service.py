
"""LLM agent service with safe function/tool execution."""

import json
import re
from typing import Any

from app.core.config import settings
from app.services.llm_provider import litellm, llm_service
from app.tools.crm_tools import CRM_TOOLS, execute_tool


MAX_TOOL_ROUNDS = 3


class AgentServiceError(Exception):
    """Raised when agent execution fails."""


def _get_value(obj: Any, key: str, default=None):
    """Read a field from either a dictionary or an object."""
    if isinstance(obj, dict):
        return obj.get(key, default)

    return getattr(obj, key, default)


def _mock_agent_response(query: str) -> str:
    """Provide deterministic tool-use behavior without an API key."""

    order_match = re.search(
        r"\bORD-\d+\b",
        query,
        re.IGNORECASE,
    )

    if order_match:
        result = execute_tool(
            "lookup_order",
            {"order_id": order_match.group(0)},
        )

        if not result["success"]:
            return result["message"]

        order = result["order"]

        return (
            f"Your order {order['order_id']} is currently "
            f"{order['status'].replace('_', ' ').lower()}. "
            f"Estimated delivery: {order['estimated_delivery']}. "
            f"Tracking update: {order['tracking_status']}"
        )

    service_match = re.search(
        r"\b(api|worker|database)\b",
        query,
        re.IGNORECASE,
    )

    if service_match and any(
        keyword in query.lower()
        for keyword in ["status", "health", "healthy", "check"]
    ):
        result = execute_tool(
            "check_service_status",
            {"service_name": service_match.group(0)},
        )

        service = result.get("service")

        if not service:
            return result["message"]

        return (
            f"The {service['service_name']} service is "
            f"{service['status'].lower()}. {service['message']}"
        )

    return (
        "I can help you check order delivery status or "
        "infrastructure service health. Please provide an "
        "order ID or service name."
    )


class AgentService:
    """Coordinates LLM requests and safe tool execution."""

    def __init__(self, max_tool_rounds: int = MAX_TOOL_ROUNDS):
        if (
            not isinstance(max_tool_rounds, int)
            or isinstance(max_tool_rounds, bool)
            or max_tool_rounds < 1
        ):
            raise ValueError(
                "max_tool_rounds must be a positive integer."
            )

        self.max_tool_rounds = max_tool_rounds

    def run(self, query: str) -> str:
        """Run an agent conversation and return the final answer."""

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        query = query.strip()

        # Use deterministic mock behavior when API access is unavailable.
        if llm_service._use_mock():
            return _mock_agent_response(query)

        if litellm is None:
            raise AgentServiceError("LiteLLM is not available.")

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a customer support agent for PulseServe. "
                    "Use available tools when necessary to answer order "
                    "and infrastructure status questions. Never invent "
                    "tool results. Base your answer on returned tool data."
                ),
            },
            {
                "role": "user",
                "content": query,
            },
        ]

        for _ in range(self.max_tool_rounds):

            # Request a response from the LLM.
            try:
                response = litellm.completion(
                    model=settings.MODEL_NAME,
                    messages=messages,
                    tools=CRM_TOOLS,
                    tool_choice="auto",
                    timeout=20,
                )

            except Exception as exc:
                raise AgentServiceError(
                    f"LLM request failed: {type(exc).__name__}"
                ) from exc

            choices = _get_value(response, "choices", [])

            if not choices:
                raise AgentServiceError(
                    "LLM returned no response choices."
                )

            message = _get_value(
                choices[0],
                "message",
            )

            if message is None:
                raise AgentServiceError(
                    "LLM response did not contain a message."
                )

            tool_calls = _get_value(
                message,
                "tool_calls",
                None,
            )

            # No tool calls means the model has generated its final answer.
            if not tool_calls:
                content = _get_value(message, "content")

                if not isinstance(content, str) or not content.strip():
                    raise AgentServiceError(
                        "LLM returned an empty final response."
                    )

                return content.strip()

            # Preserve the assistant's tool-call message in conversation history.
            messages.append(
                {
                    "role": "assistant",
                    "content": _get_value(message, "content"),
                    "tool_calls": [
                        {
                            "id": _get_value(call, "id"),
                            "type": "function",
                            "function": {
                                "name": _get_value(
                                    _get_value(call, "function"),
                                    "name",
                                ),
                                "arguments": _get_value(
                                    _get_value(call, "function"),
                                    "arguments",
                                ),
                            },
                        }
                        for call in tool_calls
                    ],
                }
            )

            # Execute each requested tool through the allowlisted registry.
            for call in tool_calls:

                function = _get_value(call, "function")

                function_name = _get_value(
                    function,
                    "name",
                )

                raw_arguments = _get_value(
                    function,
                    "arguments",
                )

                tool_call_id = _get_value(
                    call,
                    "id",
                )

                if (
                    not isinstance(tool_call_id, str)
                    or not tool_call_id
                ):
                    raise AgentServiceError(
                        "Invalid tool call ID."
                    )

                try:
                    arguments = (
                        json.loads(raw_arguments)
                        if isinstance(raw_arguments, str)
                        else raw_arguments
                    )

                    result = execute_tool(
                        function_name,
                        arguments,
                    )

                except (ValueError, TypeError, json.JSONDecodeError) as exc:
                    result = {
                        "success": False,
                        "error": "INVALID_TOOL_CALL",
                        "message": str(exc),
                    }

                # Return the tool result to the LLM.
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call_id,
                        "content": json.dumps(result),
                    }
                )

        raise AgentServiceError(
            "Maximum tool-call rounds exceeded."
        )


# Shared agent service instance.
agent_service = AgentService()


def handle_agent_query(query: str) -> str:
    """Public helper for handling a customer support query."""
    return agent_service.run(query)
