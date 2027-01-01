
from typing import Annotated

from pydantic import BaseModel, Field, ConfigDict


class TicketAnalysisOutput(BaseModel):
    """
    Strict structured output for technical ticket analysis.
    """

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    root_cause: Annotated[
        str,
        Field(min_length=5, max_length=1000)
    ]

    customer_impact: Annotated[
        str,
        Field(min_length=5, max_length=1000)
    ]

    recommended_fix: Annotated[
        str,
        Field(min_length=5, max_length=1500)
    ]

    reproducibility_score: Annotated[
        int,
        Field(ge=0, le=100)
    ]
