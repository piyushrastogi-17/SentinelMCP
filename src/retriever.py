"""Permission-aware Hybrid RAG retriever (Dense + BM25 + RRF Fusion with RBAC pre-filtering)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from src.config import Settings, get_settings
from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import QdrantClient, models


@dataclass(frozen=True)
class RetrievedChunk:
    """A single retrieved document chunk returned by hybrid search."""

    doc_name: str
    section: str
    text: str
    updated_at: str
    allowed_roles: list[str]
    score: float

    @property
    def citation(self) -> str:
        return f"{self.doc_name} §{self.section}"


class HybridRetriever:
    """Permission-filtered Dense + BM25 hybrid retriever backed by local Qdrant."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.client = QdrantClient(path=str(self.settings.qdrant_path))
        self.dense_model = TextEmbedding(model_name=self.settings.dense_model_name)
        self.sparse_model = SparseTextEmbedding(model_name=self.settings.sparse_model_name)

    def close(self) -> None:
        """Close the underlying local Qdrant client to release file locks."""
        self.client.close()

    def _build_role_filter(self, user_role: str) -> models.Filter:
        """Build Qdrant pre-filter enforcing RBAC on `allowed_roles` inside query prefetch."""
        return models.Filter(
            must=[
                models.FieldCondition(
                    key="allowed_roles",
                    match=models.MatchValue(value=user_role),
                )
            ]
        )

    def search(
        self,
        query: str,
        user_role: str = "intern",
        top_k: int | None = None,
        prefetch_limit: int | None = None,
    ) -> list[RetrievedChunk]:
        """Run RBAC pre-filtered hybrid (Dense + BM25) search with Reciprocal Rank Fusion."""
        if not query or not query.strip():
            return []

        limit = top_k or self.settings.retrieval_top_k
        pf_limit = prefetch_limit or self.settings.retrieval_prefetch_limit

        dense_query = next(iter(self.dense_model.query_embed(query))).tolist()
        sparse_embedding = next(iter(self.sparse_model.query_embed(query)))
        sparse_query = models.SparseVector(
            indices=sparse_embedding.indices.tolist(),
            values=sparse_embedding.values.tolist(),
        )

        # RBAC pre-filter applied directly inside each prefetch before scoring/fusion.
        role_filter = self._build_role_filter(user_role)

        result = self.client.query_points(
            collection_name=self.settings.collection_name,
            prefetch=[
                models.Prefetch(
                    query=dense_query,
                    using=self.settings.dense_vector_name,
                    filter=role_filter,
                    limit=pf_limit,
                ),
                models.Prefetch(
                    query=sparse_query,
                    using=self.settings.sparse_vector_name,
                    filter=role_filter,
                    limit=pf_limit,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
        )

        chunks: list[RetrievedChunk] = []
        for point in result.points:
            payload = point.payload or {}
            chunks.append(
                RetrievedChunk(
                    doc_name=str(payload.get("doc_name", "")),
                    section=str(payload.get("section", "")),
                    text=str(payload.get("text", "")),
                    updated_at=str(payload.get("updated_at", "")),
                    allowed_roles=list(payload.get("allowed_roles", [])),
                    score=float(point.score or 0.0),
                )
            )
        return chunks


def format_context_block(chunks: Sequence[RetrievedChunk]) -> str:
    """Format retrieved chunks inside an explicit `<context>` delimiter block."""
    if not chunks:
        return "<context>\n(No authorized documents matched this query.)\n</context>"

    formatted_sections: list[str] = []
    for chunk in chunks:
        formatted_sections.append(
            f"[Source: {chunk.doc_name} §{chunk.section} | Updated: {chunk.updated_at}]\n"
            f"{chunk.text}"
        )
    joined = "\n\n---\n\n".join(formatted_sections)
    return f"<context>\n{joined}\n</context>"
