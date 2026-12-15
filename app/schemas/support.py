
from typing import List, Optional

from pydantic import BaseModel, Field, HttpUrl


class CitationItem(BaseModel):
    document_id: str
    document_title: str
    url: Optional[HttpUrl] = None
    snippet: str
    similarity_score: float = Field(ge=-1.0, le=1.0)


class RAGRequest(BaseModel):
    query: str = Field(min_length=1)


class RAGResponse(BaseModel):
    answer: str
    citations: List[CitationItem] = Field(default_factory=list)
    confidence_score: float = Field(ge=0.0, le=1.0)
