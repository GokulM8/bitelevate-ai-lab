
"""Safe mock CRM and infrastructure tools for LLM function calling."""

from typing import Any


# Deterministic mock data for development and testing.
ORDERS = {
    "ORD-4491": {
        "order_id": "ORD-4491",
        "status": "IN_TRANSIT",
        "estimated_delivery": "2027-01-02",
        "tracking_status": "Package has left the regional distribution center.",
    },
    "ORD-4492": {
        "order_id": "ORD-4492",
        "status": "PROCESSING",
        "estimated_delivery": "2027-01-04",
        "tracking_status": "Order is being prepared for dispatch.",
    },
}

SERVICES = {
    "api": {
        "service_name": "api",
        "status": "HEALTHY",
        "message": "API service is operational.",
    },
    "worker": {
        "service_name": "worker",
        "status": "DEGRADED",
        "message": "Worker queue latency is elevated.",
    },
    "database": {
        "service_name": "database",
        "status": "HEALTHY",
        "message": "Database connections are operating normally.",
    },
}


# OpenAI-compatible function/tool definitions.
CRM_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_order",
            "description": "Look up the delivery status of a customer order.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "Order identifier, e.g. ORD-4491.",
                    }
                },
                "required": ["order_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_service_status",
            "description": "Check the health status of an infrastructure service.",
            "parameters": {
                "type": "object",
                "properties": {
                    "service_name": {
                        "type": "string",
                        "enum": ["api", "worker", "database"],
                    }
                },
                "required": ["service_name"],
                "additionalProperties": False,
            },
        },
    },
]


def lookup_order(order_id: str) -> dict[str, Any]:
    """Return mock order details for a known order."""
    if not isinstance(order_id, str) or not order_id.strip():
        raise ValueError("order_id must be a non-empty string.")

    normalized_id = order_id.strip().upper()
    order = ORDERS.get(normalized_id)

    if order is None:
        return {
            "success": False,
            "error": "ORDER_NOT_FOUND",
            "message": f"No order found with ID {normalized_id}.",
        }

    return {"success": True, "order": order.copy()}


def check_service_status(service_name: str) -> dict[str, Any]:
    """Return mock health information for a known service."""
    if not isinstance(service_name, str) or not service_name.strip():
        raise ValueError("service_name must be a non-empty string.")

    normalized_name = service_name.strip().lower()
    service = SERVICES.get(normalized_name)

    if service is None:
        return {
            "success": False,
            "error": "SERVICE_NOT_FOUND",
            "message": f"Unknown service: {normalized_name}.",
        }

    return {"success": True, "service": service.copy()}


# Explicit allowlist: never execute arbitrary model-supplied function names.
TOOL_REGISTRY = {
    "lookup_order": lookup_order,
    "check_service_status": check_service_status,
}


def execute_tool(
    function_name: str,
    arguments: dict[str, Any],
) -> dict[str, Any]:
    """Validate and execute an allowlisted tool."""
    if not isinstance(function_name, str):
        raise ValueError("Function name must be a string.")

    if not isinstance(arguments, dict):
        raise ValueError("Tool arguments must be a JSON object.")

    function = TOOL_REGISTRY.get(function_name)

    if function is None:
        raise ValueError(f"Unsupported tool: {function_name}")

    expected_arguments = {
        "lookup_order": {"order_id"},
        "check_service_status": {"service_name"},
    }

    if set(arguments) != expected_arguments[function_name]:
        raise ValueError(
            f"Invalid arguments for {function_name}. "
            f"Expected: {sorted(expected_arguments[function_name])}"
        )

    return function(**arguments)
