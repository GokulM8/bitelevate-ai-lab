
from fastapi import APIRouter, HTTPException

from app.schemas.ticket_triage import (
    TicketTriageRequest,
    TicketTriageResponse,
)

from app.services.triage_pipeline import process_ticket


router = APIRouter(
    prefix="/tickets",
    tags=["Ticket Triage"],
)


@router.post(
    "/triage",
    response_model=TicketTriageResponse,
)
def triage_ticket(
    request: TicketTriageRequest,
):
    """
    Automatically triage incoming customer support tickets.
    """

    try:
        result = process_ticket(
            subject=request.subject,
            content=request.content,
            customer_type=request.customer_type,
        )

        return result

    except (ValueError, TypeError) as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Ticket triage processing failed.",
        ) from exc
