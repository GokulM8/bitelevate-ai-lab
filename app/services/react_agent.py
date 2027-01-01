
"""ReAct agent implementing bounded reasoning and tool execution cycles."""

import json
import re
from typing import Any

from app.core.config import settings
from app.services.llm_provider import litellm, llm_service
from app.tools.crm_tools import CRM_TOOLS, execute_tool


DEFAULT_MAX_ITERATIONS = 4


class ReActAgentError(Exception):
    """Raised when ReAct agent execution fails."""


def _get_value(obj: Any, key: str, default=None):
    """Read a field from either a dictionary or an object."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def parse_react_response(response: str) -> dict[str, Any]:
    """Parse an Action or Final Answer from a ReAct response."""

    if not isinstance(response, str) or not response.strip():
        raise ReActAgentError("LLM returned an empty response.")

    text = response.strip()

    thought_match = re.search(
        r"(?im)^\s*Thought:\s*(.+?)\s*$",
        text,
    )

    final_match = re.search(
        r"(?ims)^\s*Final Answer:\s*(.+?)\s*$",
        text,
    )

    if final_match:
        return {
            "type": "final",
            "thought": thought_match.group(1).strip()
            if thought_match else "",
            "answer": final_match.group(1).strip(),
        }

    action_match = re.search(
        r"(?im)^\s*Action:\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*$",
        text,
    )

    if not action_match:
        raise ReActAgentError(
            "Response must contain an Action or Final Answer."
        )

    input_match = re.search(
        r"(?im)^\s*Action Input:\s*(\{.*\})\s*$",
        text,
    )

    if not input_match:
        raise ReActAgentError(
            "Action Input is missing or invalid."
        )

    try:
        arguments = json.loads(input_match.group(1))
    except json.JSONDecodeError as exc:
        raise ReActAgentError(
            "Action Input must contain valid JSON."
        ) from exc

    if not isinstance(arguments, dict):
        raise ReActAgentError(
            "Action Input must be a JSON object."
        )

    return {
        "type": "action",
        "thought": thought_match.group(1).strip()
        if thought_match else "",
        "action": action_match.group(1).strip(),
        "arguments": arguments,
    }


class ReActAgent:
    """Agent that alternates between tool actions and observations."""

    def __init__(self, max_iterations: int = DEFAULT_MAX_ITERATIONS):
        if (
            not isinstance(max_iterations, int)
            or isinstance(max_iterations, bool)
            or max_iterations < 1
        ):
            raise ValueError(
                "max_iterations must be a positive integer."
            )

        self.max_iterations = max_iterations

    def _mock_run(self, query: str) -> dict[str, Any]:
        """Run a deterministic workflow using existing mock tools."""

        steps = []

        # First, check whether the user is asking about an order.
        order_match = re.search(
            r"\bORD-\d+\b",
            query,
            re.IGNORECASE,
        )

        if order_match:
            action = "lookup_order"
            arguments = {"order_id": order_match.group(0)}

            result = execute_tool(action, arguments)

            steps.append({
                "iteration": 1,
                "thought": "The customer is asking about a specific order.",
                "action": action,
                "arguments": arguments,
                "observation": result,
            })

            if result["success"]:
                order = result["order"]

                answer = (
                    f"Order {order['order_id']} is currently "
                    f"{order['status'].replace('_', ' ').lower()}. "
                    f"Estimated delivery: {order['estimated_delivery']}. "
                    f"Tracking update: {order['tracking_status']}"
                )
            else:
                answer = result["message"]

            return {
                "answer": answer,
                "steps": steps,
                "iterations": len(steps),
            }

        # Identify every supported service mentioned in the query.
        service_names = re.findall(
            r"\b(api|worker|database)\b",
            query,
            re.IGNORECASE,
        )

        # Remove duplicates while preserving order.
        service_names = list(dict.fromkeys(
            name.lower() for name in service_names
        ))

        # Select default diagnostic services if none were specified.
        if not service_names:
            if any(
                word in query.lower()
                for word in [
                    "slow",
                    "latency",
                    "server",
                    "performance",
                ]
            ):
                service_names = ["worker", "database"]
            else:
                service_names = ["api"]

        # Execute sequential actions, respecting the iteration limit.
        for index, service_name in enumerate(
            service_names[:self.max_iterations],
            start=1,
        ):
            action = "check_service_status"
            arguments = {"service_name": service_name}

            result = execute_tool(action, arguments)

            steps.append({
                "iteration": index,
                "thought": (
                    f"Check the {service_name} service to gather "
                    "diagnostic information."
                ),
                "action": action,
                "arguments": arguments,
                "observation": result,
            })

        # Construct the final response from actual tool observations.
        summaries = []

        for step in steps:
            observation = step["observation"]
            service = observation.get("service")

            if service:
                summaries.append(
                    f"{service['service_name']}: "
                    f"{service['status']} - {service['message']}"
                )
            else:
                summaries.append(
                    observation.get(
                        "message",
                        "No result available.",
                    )
                )

        answer = (
            "Investigation results: "
            + " ".join(summaries)
            + " These checks report service health only; "
            "CPU metrics and database lock counts were not measured."
        )

        return {
            "answer": answer,
            "steps": steps,
            "iterations": len(steps),
        }

    def run_with_trace(self, query: str) -> dict[str, Any]:
        """Execute the agent and return its answer and action trace."""

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        query = query.strip()

        # Use deterministic execution when the provider is in mock mode.
        if llm_service._use_mock():
            return self._mock_run(query)

        if litellm is None:
            raise ReActAgentError("LiteLLM is not available.")

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a ReAct customer support agent for PulseServe. "
                    "Investigate user requests using the available tools.\n\n"
                    "Use this response format:\n"
                    "Thought: Brief action rationale.\n"
                    "Action: tool_name\n"
                    'Action Input: {"argument": "value"}\n\n'
                    "After receiving an Observation, either select another "
                    "tool or return:\n"
                    "Thought: Brief explanation that the investigation "
                    "is complete.\n"
                    "Final Answer: Your answer.\n\n"
                    "Available tools:\n"
                    + json.dumps(CRM_TOOLS)
                    + "\nOnly use the available tools. Never invent "
                    "observations or claim to have measured unavailable "
                    "metrics. Do not reveal private chain-of-thought."
                ),
            },
            {
                "role": "user",
                "content": query,
            },
        ]

        steps = []

        for iteration in range(1, self.max_iterations + 1):
            try:
                response = litellm.completion(
                    model=settings.MODEL_NAME,
                    messages=messages.copy(),
                    temperature=0,
                    timeout=20,
                )
            except Exception as exc:
                raise ReActAgentError(
                    f"LLM request failed: {type(exc).__name__}"
                ) from exc

            choices = _get_value(response, "choices", [])

            if not choices:
                raise ReActAgentError(
                    "LLM returned no response choices."
                )

            message = _get_value(choices[0], "message")

            if message is None:
                raise ReActAgentError(
                    "LLM response did not contain a message."
                )

            content = _get_value(message, "content")

            if not isinstance(content, str) or not content.strip():
                raise ReActAgentError(
                    "LLM returned an empty message."
                )

            parsed = parse_react_response(content)

            messages.append({
                "role": "assistant",
                "content": content,
            })

            # The model has completed its investigation.
            if parsed["type"] == "final":
                return {
                    "answer": parsed["answer"],
                    "steps": steps,
                    "iterations": iteration,
                }

            action = parsed["action"]
            arguments = parsed["arguments"]

            # Execute only functions registered in the tool allowlist.
            try:
                observation = execute_tool(action, arguments)

            except (ValueError, TypeError) as exc:
                observation = {
                    "success": False,
                    "error": "TOOL_EXECUTION_ERROR",
                    "message": str(exc),
                }

            steps.append({
                "iteration": iteration,
                "thought": parsed["thought"],
                "action": action,
                "arguments": arguments,
                "observation": observation,
            })

            # Feed the observation back to the model.
            messages.append({
                "role": "user",
                "content": (
                    "Observation: "
                    + json.dumps(observation)
                    + "\nContinue the investigation or provide "
                    "a Final Answer."
                ),
            })

        return {
            "answer": (
                "The investigation reached the maximum of "
                f"{self.max_iterations} iterations. "
                "Here are the observations collected so far."
            ),
            "steps": steps,
            "iterations": self.max_iterations,
        }

    def run(self, query: str) -> str:
        """Execute the ReAct agent and return only the final answer."""
        return self.run_with_trace(query)["answer"]


# Shared agent instance.
react_agent = ReActAgent()


def handle_react_query(query: str) -> str:
    """Public helper for ReAct agent queries."""
    return react_agent.run(query)
