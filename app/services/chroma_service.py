
"""Persistent vector storage using ChromaDB."""

from pathlib import Path
from typing import Optional

import chromadb


DEFAULT_DB_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "vector_db"
)

COLLECTION_NAME = "knowledge_base"


class ChromaService:
    """Manage persistent document embeddings and similarity search."""

    def __init__(
        self,
        db_path=DEFAULT_DB_PATH,
        collection_name: str = COLLECTION_NAME,
    ):
        self.client = chromadb.PersistentClient(
            path=str(db_path)
        )

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            configuration={
                "hnsw": {
                    "space": "cosine"
                }
            },
        )

    def upsert_documents(
        self,
        ids: list[str],
        documents: list[str],
        metadatas: Optional[list[dict]] = None,
        embeddings: Optional[list[list[float]]] = None,
    ) -> None:
        """Insert or update documents using unique IDs."""

        if len(ids) != len(documents):
            raise ValueError(
                "IDs and documents must have equal lengths."
            )

        if not documents:
            return

        if any(not doc.strip() for doc in documents):
            raise ValueError("Documents cannot be empty.")

        if len(set(ids)) != len(ids):
            raise ValueError("Document IDs must be unique.")

        payload = {
            "ids": ids,
            "documents": documents,
        }

        if metadatas is not None:
            payload["metadatas"] = metadatas

        if embeddings is not None:
            payload["embeddings"] = embeddings

        self.collection.upsert(**payload)

    def search(
        self,
        query: str | list[float],
        top_k: int = 5,
    ) -> list[dict]:
        """Retrieve the most similar documents."""

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        if isinstance(query, str) and not query.strip():
            raise ValueError("Query cannot be empty.")

        total = self.collection.count()

        if total == 0:
            return []

        payload = {
            "n_results": min(top_k, total),
            "include": [
                "documents",
                "metadatas",
                "distances",
            ],
        }

        if isinstance(query, str):
            payload["query_texts"] = [query]
        else:
            payload["query_embeddings"] = [query]

        results = self.collection.query(**payload)

        return [
            {
                "id": doc_id,
                "document": document,
                "metadata": metadata,
                "distance": float(distance),
                "score": 1.0 - float(distance),
            }
            for doc_id, document, metadata, distance in zip(
                results["ids"][0],
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            )
        ]

    def get_document(self, document_id: str) -> dict:
        """Retrieve a document by its unique ID."""

        return self.collection.get(ids=[document_id])

    def delete_document(self, document_id: str) -> None:
        """Delete a document from persistent storage."""

        self.collection.delete(ids=[document_id])

    def count(self) -> int:
        """Return the total number of stored documents."""

        return self.collection.count()
