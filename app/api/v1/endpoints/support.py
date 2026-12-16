
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.schemas.support import RAGRequest, RAGResponse
from app.services.rag_engine import rag_engine

router = APIRouter()


@router.post(
    "/support/assist",
    response_model=RAGResponse,
    tags=["Support AI"],
    summary="Unified RAG support assistance",
)
def assist_customer(
    request: RAGRequest,
    db: Session = Depends(get_db),
):
    """
    Retrieve relevant knowledge-base documents,
    generate a grounded response, and return citations.
    """

    query = request.query.strip()

    if not query:
        raise HTTPException(
            status_code=422,
            detail="Customer query cannot be empty.",
        )

    try:
        result = rag_engine.answer_query(query, db)

        if not result.answer:
            raise HTTPException(
                status_code=503,
                detail="Unable to generate a support response.",
            )

        return result

    except TimeoutError:
        raise HTTPException(
            status_code=504,
            detail="The AI response service timed out. Please try again.",
        )

    except HTTPException:
        raise

    except Exception:
        raise HTTPException(
            status_code=503,
            detail="Support assistance is temporarily unavailable.",
        )
