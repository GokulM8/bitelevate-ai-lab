"""In-memory vector store backed by a NumPy matrix.

Embeddings are L2-normalized once at insertion, so cosine similarity between
a query and every stored document is a single matrix-vector product:

    scores = M @ q      # M: (n_docs, dim) normalized rows, q: (dim,) normalized

Batches of queries use matrix-matrix multiplication (Q @ M.T).
Zero vectors are allowed: they score 0.0 against everything (no division by zero).
"""
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
DEFAULT_TOP_K = 3
DEFAULT_MIN_SCORE = 0.65
_SCORE_DECIMALS = 12  # round away float noise so equal scores tie cleanly

@dataclass(frozen=True)
class SearchResult:
    doc_id: str
    text: str
    score: float
    metadata: Dict[str, Any]


class InMemoryVectorStore:
    def __init__(self, dim: Optional[int] = None):
        self._dim: Optional[int] = dim
        self._ids: List[str] = []
        self._texts: List[str] = []
        self._metadata: List[Dict[str, Any]] = []
        self._rows: List[np.ndarray] = []
        self._index: Dict[str, int] = {}
        self._matrix: Optional[np.ndarray] = None  # cached np.vstack(self._rows)

    # --- basic info --------------------------------------------------------------
    def __len__(self) -> int:
        return len(self._ids)

    def __contains__(self, doc_id: str) -> bool:
        return doc_id in self._index

    @property
    def dim(self) -> Optional[int]:
        return self._dim

    # --- helpers -----------------------------------------------------------------
    def _prepare(self, embedding: Sequence[float]) -> np.ndarray:
        vec = np.asarray(embedding, dtype=np.float64)
        if vec.ndim != 1 or vec.size == 0:
            raise ValueError("embedding must be a non-empty 1-D sequence of numbers")
        if not np.all(np.isfinite(vec)):
            raise ValueError("embedding contains NaN or infinite values")
        if self._dim is not None and vec.size != self._dim:
            raise ValueError(f"Expected {self._dim} dimensions, got {vec.size}")
        return vec

    @staticmethod
    def _normalize(vec: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec  # zero vector stays zero

    @property
    def matrix(self) -> np.ndarray:
        """(n_docs, dim) matrix of normalized embeddings."""
        if self._matrix is None:
            if self._rows:
                self._matrix = np.vstack(self._rows)
            else:
                self._matrix = np.empty((0, self._dim or 0))
        return self._matrix

    def _top_results(self, scores: np.ndarray, top_k: int, min_score: Optional[float]) -> List[SearchResult]:
        order = np.argsort(-scores, kind="stable")[:top_k]  # stable -> ties keep insertion order
        results: List[SearchResult] = []
        for idx in order:
            score = float(np.clip(scores[idx], -1.0, 1.0))
            if min_score is not None and score < min_score:
                break  # sorted descending, so everything after is lower too
            results.append(
                SearchResult(self._ids[idx], self._texts[idx], score, dict(self._metadata[idx]))
            )
        return results

    @staticmethod
    def _check_top_k(top_k: int) -> None:
        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be an integer >= 1")

    # --- write operations --------------------------------------------------------
    def add_document(
        self,
        doc_id: str,
        text: str,
        embedding: Sequence[float],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Add a document (or replace it if doc_id already exists)."""
        if not isinstance(doc_id, str) or not doc_id.strip():
            raise ValueError("doc_id must be a non-empty string")
        row = self._normalize(self._prepare(embedding))
        if self._dim is None:
            self._dim = row.size

        meta = dict(metadata or {})
        if doc_id in self._index:
            i = self._index[doc_id]
            self._texts[i], self._metadata[i], self._rows[i] = text, meta, row
        else:
            self._index[doc_id] = len(self._ids)
            self._ids.append(doc_id)
            self._texts.append(text)
            self._metadata.append(meta)
            self._rows.append(row)
        self._matrix = None  # rebuild the matrix on the next search

    def remove_document(self, doc_id: str) -> bool:
        if doc_id not in self._index:
            return False
        i = self._index[doc_id]
        for items in (self._ids, self._texts, self._metadata, self._rows):
            del items[i]
        self._index = {d: n for n, d in enumerate(self._ids)}
        self._matrix = None
        return True

    def clear(self) -> None:
        self.__init__(dim=None)

    # --- read operations ---------------------------------------------------------
    def get_document(self, doc_id: str) -> Optional[Dict[str, Any]]:
        i = self._index.get(doc_id)
        if i is None:
            return None
        return {"doc_id": doc_id, "text": self._texts[i], "metadata": dict(self._metadata[i])}

    def similarity_scores(self, query_embedding: Sequence[float]) -> np.ndarray:
        """Cosine similarity of the query against every stored document (one matrix product)."""
        q = self._normalize(self._prepare(query_embedding))
        if not self._ids:
            return np.empty(0)
        return self.matrix @ q

    def search(
        self,
        query_embedding: Sequence[float],
        top_k: int = 5,
        min_score: Optional[float] = None,
    ) -> List[SearchResult]:
        self._check_top_k(top_k)
        scores = self.similarity_scores(query_embedding)
        if scores.size == 0:
            return []
        return self._top_results(scores, top_k, min_score)

    def search_batch(
        self,
        query_embeddings: Sequence[Sequence[float]],
        top_k: int = 5,
        min_score: Optional[float] = None,
    ) -> List[List[SearchResult]]:
        """Score many queries at once with one matrix-matrix product (Q @ M.T)."""
        self._check_top_k(top_k)
        Q = np.asarray(query_embeddings, dtype=np.float64)
        if Q.ndim == 1:
            Q = Q[None, :]
        if Q.ndim != 2 or Q.shape[1] == 0:
            raise ValueError("query_embeddings must be a 2-D array of shape (n_queries, dim)")
        if not np.all(np.isfinite(Q)):
            raise ValueError("query embeddings contain NaN or infinite values")
        if self._dim is not None and Q.shape[1] != self._dim:
            raise ValueError(f"Expected {self._dim} dimensions, got {Q.shape[1]}")
        if not self._ids:
            return [[] for _ in range(Q.shape[0])]

        norms = np.linalg.norm(Q, axis=1, keepdims=True)
        Q = np.divide(Q, norms, out=np.zeros_like(Q), where=norms > 0)
        all_scores = Q @ self.matrix.T  # (n_queries, n_docs)
        return [self._top_results(row, top_k, min_score) for row in all_scores]

        # --- ranked top-k retrieval ------------------------------------------------
    @staticmethod
    def _check_min_score(min_score: Optional[float]) -> None:
        if min_score is not None and not (-1.0 <= min_score <= 1.0):
            raise ValueError("min_score must be between -1.0 and 1.0 (or None to disable)")

    def _filter_candidate_indices(
        self,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> np.ndarray:
        """Return document indices matching every metadata condition."""

        if metadata_filter is not None and not isinstance(metadata_filter, dict):
            raise ValueError("metadata_filter must be a dictionary")

        if not metadata_filter:
            return np.arange(len(self._ids), dtype=np.intp)

        matching_indices = [
            i
            for i, metadata in enumerate(self._metadata)
            if all(
                key in metadata and metadata[key] == value
                for key, value in metadata_filter.items()
            )
        ]

        return np.asarray(matching_indices, dtype=np.intp)

    def _rank_top_k(
        self,
        scores: np.ndarray,
        top_k: int,
        min_score: Optional[float],
        candidate_indices: Optional[np.ndarray] = None,
    ) -> List[SearchResult]:
        """Rank candidate scores and map them to original documents."""

        scores = np.clip(
            np.round(scores, _SCORE_DECIMALS),
            -1.0,
            1.0,
        )

        if candidate_indices is None:
            candidate_indices = np.arange(
                scores.size, dtype=np.intp
            )

        positions = np.arange(scores.size)

        if min_score is not None:
            positions = np.flatnonzero(scores >= min_score)

        if positions.size == 0:
            return []

        cand_scores = scores[positions]

        if positions.size > top_k:
            cutoff = cand_scores.size - top_k

            kth_best = np.partition(
                cand_scores, cutoff
            )[cutoff]

            keep = np.flatnonzero(
                cand_scores >= kth_best
            )

            positions = positions[keep]
            cand_scores = cand_scores[keep]

        doc_indices = candidate_indices[positions]

        order = np.lexsort(
            (doc_indices, -cand_scores)
        )[:top_k]

        return [
            SearchResult(
                self._ids[i],
                self._texts[i],
                float(score),
                dict(self._metadata[i]),
            )
            for i, score in zip(
                doc_indices[order],
                cand_scores[order],
            )
        ]

    def similarity_search(
        self,
        query_vec: Optional[Sequence[float]] = None,
        top_k: int = DEFAULT_TOP_K,
        min_score: Optional[float] = DEFAULT_MIN_SCORE,
        metadata_filter: Optional[Dict[str, Any]] = None,
        *,
        query_embedding: Optional[Sequence[float]] = None,
        filter: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        """Retrieve ranked documents within an optional metadata scope.

        Metadata conditions use exact-match AND logic.
        Filtering occurs before cosine similarity computation.
        """

        if query_vec is not None and query_embedding is not None:
            raise ValueError(
                "pass either query_vec or query_embedding, not both"
            )

        query = (
            query_vec
            if query_vec is not None
            else query_embedding
        )

        if query is None:
            raise ValueError("a query vector is required")

        if metadata_filter is not None and filter is not None:
            raise ValueError(
                "pass either metadata_filter or filter, not both"
            )

        active_filter = (
            metadata_filter
            if metadata_filter is not None
            else filter
        )

        self._check_top_k(top_k)
        self._check_min_score(min_score)

        q = self._normalize(self._prepare(query))

        candidate_indices = self._filter_candidate_indices(
            active_filter
        )

        if candidate_indices.size == 0:
            return []

        if candidate_indices.size == len(self._ids):
            scores = self.matrix @ q
        else:
            candidate_matrix = self.matrix[candidate_indices]
            scores = candidate_matrix @ q

        return self._rank_top_k(
            scores,
            top_k,
            min_score,
            candidate_indices,
        )

