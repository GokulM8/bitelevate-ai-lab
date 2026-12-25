
from typing import Any, Dict

from pydantic import BaseModel, Field


class TicketTriageRequest(BaseModel):
    subject: str = Field(
        ...,
        min_length=1,
        description="Customer ticket subject",
    )

    content: str = Field(
        ...,
        min_length=1,
        description="Customer ticket description",
    )

    customer_type: str = Field(
        default="STANDARD",
        description="ENTERPRISE or STANDARD",
    )


class TicketTriageResponse(BaseModel):
    customer_type: str
    masked_text: str

    intent: Dict[str, Any]
    entities: Dict[str, Any]
    sentiment: Dict[str, Any]

    priority: str
    assigned_tier: int
    sla_minutes: int
