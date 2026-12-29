
# app/services/structured_output.py

"""
Structured LLM output service.

Features:
- LiteLLM integration
- JSON response extraction
- Pydantic schema validation
- Automatic self-correction retries
- Configurable retry limits
"""

import json
import re
from typing import Type, TypeVar

from pydantic import BaseModel, ValidationError

from app.core.config import settings
from app.services.llm_provider import litellm, llm_service


T = TypeVar("T", bound=BaseModel)


# --------------------------------------------------
# Configuration
# --------------------------------------------------

DEFAULT_MAX_RETRIES = 3
LLM_TIMEOUT = 20


# --------------------------------------------------
# Custom Exceptions
# --------------------------------------------------

class StructuredOutputError(Exception):
    """Raised when structured output generation fails."""


class StructuredOutputValidationError(StructuredOutputError):
    """Raised when the LLM repeatedly generates invalid output."""


# --------------------------------------------------
# JSON Extraction
# --------------------------------------------------

def extract_json(response: str) -> str:
    """
    Extract JSON from a model response.

    Supports plain JSON and Markdown fenced JSON.
    Does not silently accept arbitrary introductory text.
    """

    if not isinstance(response, str) or not response.strip():
        raise ValueError("LLM returned an empty response.")

    cleaned = response.strip()

    # Remove Markdown JSON fences.
    cleaned = re.sub(
        r"^```(?:json)?\s*",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )

    cleaned = re.sub(r"\s*```$", "", cleaned)

    cleaned = cleaned.strip()

    if not cleaned.startswith("{") or not cleaned.endswith("}"):
        raise ValueError(
            "Response must contain a JSON object without introductory text."
        )

    return cleaned


# --------------------------------------------------
# LLM Invocation
# --------------------------------------------------

def _invoke_llm(
    prompt: str,
    schema: Type[BaseModel],
    previous_error: str = "",
) -> str:
    """
    Invoke the configured LiteLLM provider.

    Previous validation errors are included in subsequent
    attempts to enable model self-correction.
    """

    if litellm is None:
        raise RuntimeError(
            "LiteLLM is unavailable. Install the litellm package."
        )

    system_prompt = f"""
You are a structured JSON generation assistant.

Generate a response matching the supplied JSON schema exactly.

STRICT REQUIREMENTS:
- Return only valid JSON.
- Do not include Markdown fences.
- Do not include introductory or explanatory text.
- Do not add fields outside the schema.
- Respect all field types and validation constraints.

JSON Schema:
{json.dumps(schema.model_json_schema(), indent=2)}
"""

    if previous_error:
        system_prompt += f"""

YOUR PREVIOUS RESPONSE FAILED VALIDATION.

Validation errors:
{previous_error}

Correct all reported errors and generate a completely
new JSON response matching the schema.
"""

    response = litellm.completion(
        model=settings.MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
        response_format={"type": "json_object"},
        temperature=0,
        timeout=LLM_TIMEOUT,
    )

    choices = getattr(response, "choices", None)

    if not choices:
        raise ValueError("LLM provider returned no choices.")

    message = getattr(choices[0], "message", None)
    content = getattr(message, "content", None) if message else None

    if not isinstance(content, str) or not content.strip():
        raise ValueError("LLM provider returned an empty response.")

    return content.strip()


# --------------------------------------------------
# Structured Output Pipeline
# --------------------------------------------------

def call_llm_with_structured_schema(
    prompt: str,
    schema: Type[T],
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> T:
    """
    Generate and validate structured LLM output.

    Args:
        prompt: User prompt.
        schema: Pydantic model class.
        max_retries: Number of correction attempts
                     after the initial request.

    Returns:
        Validated Pydantic model instance.

    Raises:
        ValueError: Invalid arguments.
        StructuredOutputValidationError:
            All JSON/schema validation attempts failed.
        StructuredOutputError:
            Provider invocation failed.
    """

    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt cannot be empty.")

    if not isinstance(schema, type) or not issubclass(schema, BaseModel):
        raise TypeError("schema must be a Pydantic BaseModel class.")

    if not isinstance(max_retries, int) or isinstance(max_retries, bool):
        raise TypeError("max_retries must be an integer.")

    if max_retries < 0:
        raise ValueError("max_retries cannot be negative.")

    # Do not silently return ordinary mock text as structured output.
    if llm_service._use_mock():
        raise StructuredOutputError(
            "Structured output requires an active LLM provider. "
            "Configure a supported API key and LiteLLM."
        )

    previous_error = ""
    total_attempts = max_retries + 1

    for attempt in range(1, total_attempts + 1):

        try:
            raw_response = _invoke_llm(
                prompt=prompt,
                schema=schema,
                previous_error=previous_error,
            )

            json_content = extract_json(raw_response)

            payload = json.loads(json_content)

            # Strict Pydantic validation
            return schema.model_validate(payload)

        except (json.JSONDecodeError, ValidationError, ValueError) as exc:

            previous_error = (
                f"Attempt {attempt}/{total_attempts} failed.\n"
                f"Error type: {type(exc).__name__}\n"
                f"Error details: {str(exc)}"
            )

            if attempt == total_attempts:
                raise StructuredOutputValidationError(
                    "Unable to generate valid structured output "
                    f"after {total_attempts} attempts. "
                    f"Last error: {exc}"
                ) from exc

        except Exception as exc:
            raise StructuredOutputError(
                f"LLM provider invocation failed: {exc}"
            ) from exc

    raise StructuredOutputError(
        "Unexpected structured output processing failure."
    )
