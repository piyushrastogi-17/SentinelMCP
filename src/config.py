"""Environment, path, and versioned prompt configuration loader."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env", override=True)
# Avoid hf_xet hangs on Windows when FastEmbed fetches ONNX weights from HuggingFace Hub
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


class PromptConfig(BaseModel):
    """Git-versioned Layer 1 system prompt and model configuration."""

    version: str
    model: str
    temperature: float = 0.1
    max_output_tokens: int = 256
    thinking_budget: int | None = 0
    thinking_level: str | None = "MINIMAL"
    system_prompt: str


class Settings(BaseModel):
    """Application settings loaded from environment variables and defaults."""

    base_dir: Path = BASE_DIR
    docs_dir: Path = BASE_DIR / "data" / "docs"
    prompt_path: Path = BASE_DIR / "prompts" / "v1.yaml"
    qdrant_path: Path = BASE_DIR / "qdrant_local"
    collection_name: str = "acme_docs"

    dense_model_name: str = "BAAI/bge-small-en-v1.5"
    dense_vector_size: int = 384
    dense_vector_name: str = "dense"

    sparse_model_name: str = "Qdrant/bm25"
    sparse_vector_name: str = "bm25"

    retrieval_prefetch_limit: int = 20
    retrieval_top_k: int = 3
    cache_ttl_seconds: int = 300
    cache_max_entries: int = 256
    valid_roles: tuple[str, ...] = ("intern", "employee", "hr_admin")
    fallback_answer: str = "I don't know based on current company docs. Please contact HR."

    gemini_api_key: str = Field(default_factory=lambda: os.getenv("GEMINI_API_KEY", "").strip())

    @property
    def has_gemini_api_key(self) -> bool:
        return bool(self.gemini_api_key) and self.gemini_api_key != "your_key_here"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings(
        qdrant_path=Path(os.getenv("QDRANT_PATH", str(BASE_DIR / "qdrant_local"))),
        prompt_path=Path(os.getenv("PROMPT_PATH", str(BASE_DIR / "prompts" / "v1.yaml"))),
        collection_name=os.getenv("QDRANT_COLLECTION", "acme_docs"),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
    )


@lru_cache(maxsize=4)
def load_prompt_config(prompt_path: Path | None = None) -> PromptConfig:
    """Load and validate a git-versioned YAML prompt config (Layer 1)."""
    path = prompt_path or get_settings().prompt_path
    with path.open("r", encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh)
    return PromptConfig(**raw)
