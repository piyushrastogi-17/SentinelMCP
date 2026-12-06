"""Offline Markdown chunking and Qdrant hybrid (Dense + BM25) indexing pipeline (Layer 2)."""

from __future__ import annotations

import logging
import re
import sys
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

# Allow running directly via `python src/ingest.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import Settings, get_settings  # noqa: E402
from fastembed import SparseTextEmbedding, TextEmbedding  # noqa: E402
from qdrant_client import QdrantClient, models  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Fallback ACL map if a markdown document omits YAML frontmatter
DEFAULT_DOC_ACL: dict[str, list[str]] = {
    "leave_policy.md": ["intern", "employee", "hr_admin"],
    "it_security.md": ["intern", "employee", "hr_admin"],
    "exec_compensation.md": ["hr_admin"],
}


@dataclass(frozen=True)
class DocumentChunk:
    """Single heading-scoped chunk with provenance and RBAC metadata."""

    chunk_id: str
    doc_name: str
    section: str
    text: str
    updated_at: str
    allowed_roles: list[str]

    @property
    def citation(self) -> str:
        return f"{self.doc_name} §{self.section}"

    @property
    def embedding_text(self) -> str:
        """Contextualized text prefixed with document & section headers (Contextual Retrieval)."""
        return f"Document: {self.doc_name} | Section: {self.section}\n{self.text}"


def parse_frontmatter(raw_text: str) -> tuple[dict[str, Any], str]:
    """Extract optional YAML frontmatter and return (metadata, markdown_body)."""
    match = re.match(r"^---\s*\n(.*?)\n---\s*\n?", raw_text, flags=re.DOTALL)
    if not match:
        return {}, raw_text
    metadata = yaml.safe_load(match.group(1)) or {}
    body = raw_text[match.end() :]
    return metadata, body


def chunk_markdown_file(file_path: Path) -> list[DocumentChunk]:
    """Split a Markdown file into chunks by `##` section headings with ACL metadata."""
    raw_text = file_path.read_text(encoding="utf-8")
    metadata, body = parse_frontmatter(raw_text)

    doc_name = str(metadata.get("doc_name") or file_path.name)
    allowed_roles = list(
        metadata.get("allowed_roles") or DEFAULT_DOC_ACL.get(doc_name, ["hr_admin"])
    )
    updated_at = str(
        metadata.get("updated_at")
        or datetime.fromtimestamp(file_path.stat().st_mtime, tz=timezone.utc).strftime("%Y-%m-%d")
    )

    # Split on level-2 headings (`## Section Title`)
    heading_pattern = re.compile(r"^##\s+(.+?)\s*$", flags=re.MULTILINE)
    matches = list(heading_pattern.finditer(body))

    chunks: list[DocumentChunk] = []
    if not matches:
        clean_body = body.strip()
        if clean_body:
            section = "General"
            chunks.append(
                DocumentChunk(
                    chunk_id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_name}::{section}")),
                    doc_name=doc_name,
                    section=section,
                    text=clean_body,
                    updated_at=updated_at,
                    allowed_roles=allowed_roles,
                )
            )
        return chunks

    for idx, match in enumerate(matches):
        section_title = match.group(1).strip()
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(body)
        section_body = body[start:end].strip()
        if not section_body:
            continue

        chunk_text = f"## {section_title}\n{section_body}"
        chunk_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_name}::{section_title}"))
        chunks.append(
            DocumentChunk(
                chunk_id=chunk_id,
                doc_name=doc_name,
                section=section_title,
                text=chunk_text,
                updated_at=updated_at,
                allowed_roles=allowed_roles,
            )
        )

    return chunks


def load_all_chunks(docs_dir: Path) -> list[DocumentChunk]:
    """Load and chunk every Markdown file in `docs_dir`."""
    md_files = sorted(docs_dir.glob("*.md"))
    if not md_files:
        raise FileNotFoundError(f"No Markdown files found in {docs_dir}")

    all_chunks: list[DocumentChunk] = []
    for md_file in md_files:
        file_chunks = chunk_markdown_file(md_file)
        logger.info(
            "Parsed %s -> %d sections (roles=%s)",
            md_file.name,
            len(file_chunks),
            file_chunks[0].allowed_roles if file_chunks else [],
        )
        all_chunks.extend(file_chunks)
    return all_chunks


def ingest_documents(settings: Settings | None = None) -> int:
    """Chunk company docs, compute dense + BM25 sparse embeddings, and index in local Qdrant."""
    cfg = settings or get_settings()
    chunks = load_all_chunks(cfg.docs_dir)
    if not chunks:
        logger.warning("No chunks produced; skipping ingestion.")
        return 0

    logger.info("Loading dense embedding model: %s", cfg.dense_model_name)
    dense_model = TextEmbedding(model_name=cfg.dense_model_name)

    logger.info("Loading sparse BM25 embedding model: %s", cfg.sparse_model_name)
    sparse_model = SparseTextEmbedding(model_name=cfg.sparse_model_name)

    texts = [chunk.embedding_text for chunk in chunks]
    logger.info("Generating dense + BM25 vectors for %d chunks...", len(texts))
    dense_embeddings = list(dense_model.passage_embed(texts))
    sparse_embeddings = list(sparse_model.passage_embed(texts))

    cfg.qdrant_path.mkdir(parents=True, exist_ok=True)
    client = QdrantClient(path=str(cfg.qdrant_path))
    try:
        if client.collection_exists(cfg.collection_name):
            logger.info("Recreating existing collection '%s'", cfg.collection_name)
            client.delete_collection(cfg.collection_name)

        client.create_collection(
            collection_name=cfg.collection_name,
            vectors_config={
                cfg.dense_vector_name: models.VectorParams(
                    size=cfg.dense_vector_size,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                cfg.sparse_vector_name: models.SparseVectorParams(
                    modifier=models.Modifier.IDF,
                )
            },
        )

        points: list[models.PointStruct] = []
        for chunk, dense_vec, sparse_vec in zip(chunks, dense_embeddings, sparse_embeddings):
            points.append(
                models.PointStruct(
                    id=chunk.chunk_id,
                    vector={
                        cfg.dense_vector_name: dense_vec.tolist(),
                        cfg.sparse_vector_name: models.SparseVector(
                            indices=sparse_vec.indices.tolist(),
                            values=sparse_vec.values.tolist(),
                        ),
                    },
                    payload={
                        "doc_name": chunk.doc_name,
                        "section": chunk.section,
                        "text": chunk.text,
                        "updated_at": chunk.updated_at,
                        "allowed_roles": chunk.allowed_roles,
                    },
                )
            )

        client.upsert(collection_name=cfg.collection_name, points=points)
        logger.info(
            "Successfully indexed %d chunks into '%s' at %s",
            len(points),
            cfg.collection_name,
            cfg.qdrant_path,
        )
        return len(points)
    finally:
        client.close()


if __name__ == "__main__":
    total = ingest_documents()
    print(f"Ingestion complete: {total} chunks indexed.")
