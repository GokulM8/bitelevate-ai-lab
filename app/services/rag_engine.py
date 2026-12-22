from sqlalchemy.orm import Session

from app.models.domain import KnowledgeDoc
from app.schemas.support import CitationItem, RAGResponse
from app.services.llm_provider import llm_service
from app.services.vector_search import (
    mock_text_embedding,
    cosine_similarity,
)


class RAGEngine:
    def __init__(self, top_k: int = 5):
        self.top_k = top_k

    def retrieve_documents(self, query: str, db: Session):
        query_vec = mock_text_embedding(query)

        documents = db.query(KnowledgeDoc).all()
        results = []

        for doc in documents:
            doc_vec = mock_text_embedding(
                f"{doc.title} {doc.content}"
            )

            similarity = cosine_similarity(query_vec, doc_vec)

            results.append({
                "document_id": doc.id,
                "document_title": doc.title,
                "url": doc.url,
                "snippet": doc.content[:150],
                "content": doc.content,
                "similarity_score": similarity,
            })

        results.sort(
            key=lambda item: item["similarity_score"],
            reverse=True,
        )

        return results[:self.top_k]

    def answer_query(self, query: str, db: Session) -> RAGResponse:
        retrieved = self.retrieve_documents(query, db)

        if not retrieved:
            return RAGResponse(
                answer=(
                    "I couldn't find relevant information "
                    "in the knowledge base."
                ),
                citations=[],
                confidence_score=0.0,
            )

        context_parts = []

        for index, document in enumerate(retrieved, start=1):
            context_parts.append(
                f"Source {index}: {document['document_title']}\n"
                f"Content: {document['content']}"
            )

        context = "\n\n".join(context_parts)

        answer = llm_service.generate_rag_response(
            query=query,
            context=context,
        )

        citations = [
            CitationItem(
                document_id=doc["document_id"],
                document_title=doc["document_title"],
                url=doc["url"],
                snippet=doc["snippet"],
                similarity_score=doc["similarity_score"],
            )
            for doc in retrieved
        ]

        # This is a retrieval-relevance estimate, not factual certainty.
        confidence = max(
            0.0,
            min(1.0, retrieved[0]["similarity_score"]),
        )

        return RAGResponse(
            answer=answer,
            citations=citations,
            confidence_score=confidence,
        )


rag_engine = RAGEngine()