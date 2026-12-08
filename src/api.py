"""Glass Tower Day 1 FastAPI service (Layer 0 LLM + Layer 1 Prompt + Layer 2 Hybrid RAG + Low-Latency Optimizations)."""

from __future__ import annotations

import json
import logging
import re
import ssl
import threading
import time
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Literal, Protocol

import certifi
import httpx2
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, Field

from src.config import PromptConfig, Settings, get_settings, load_prompt_config
from src.retriever import HybridRetriever, RetrievedChunk, format_context_block

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

UserRole = Literal["intern", "employee", "hr_admin"]


class AskRequest(BaseModel):
    """Incoming request schema for POST /v1/ask and POST /v1/ask/stream."""

    question: str = Field(..., min_length=1, max_length=2000, description="User's question.")
    user_role: UserRole = Field(
        default="intern",
        description="Caller RBAC role enforced at Qdrant retrieval pre-filtering and cache keying.",
    )


class AskResponse(BaseModel):
    """Structured response returned by POST /v1/ask."""

    answer: str
    citations: list[str]
    prompt_version: str
    model: str
    latency_ms: float
    retrieval_ms: float = 0.0
    llm_ms: float = 0.0
    cached: bool = False


class HealthResponse(BaseModel):
    """Health check response schema."""

    status: str
    prompt_version: str
    model: str
    collection: str
    indexed_chunks: int
    gemini_configured: bool
    cache_entries: int = 0


class LLMGenerator(Protocol):
    """Protocol for Layer 0 LLM generation (enables clean testing/injection)."""

    def generate(self, question: str, context_block: str, prompt_cfg: PromptConfig) -> str:
        ...


@dataclass(frozen=True)
class _CacheEntry:
    answer: str
    citations: list[str]
    expires_at: float


class RoleScopedCache:
    """Thread-safe TTL cache strictly partitioned by (user_role, prompt_version, model, question).

    Enforces Layer 6 security invariant: an intern can never receive an hr_admin's cached answer.
    """

    def __init__(self, ttl_seconds: int = 300, max_entries: int = 256) -> None:
        self._ttl_seconds = max(0, ttl_seconds)
        self._max_entries = max(1, max_entries)
        self._lock = threading.Lock()
        self._store: OrderedDict[tuple[str, str, str, str], _CacheEntry] = OrderedDict()

    @staticmethod
    def _normalize_question(question: str) -> str:
        return re.sub(r"\s+", " ", question.strip().lower())

    def _make_key(
        self, user_role: str, prompt_version: str, model: str, question: str
    ) -> tuple[str, str, str, str]:
        return (user_role, prompt_version, model, self._normalize_question(question))

    def get(
        self, user_role: str, prompt_version: str, model: str, question: str
    ) -> tuple[str, list[str]] | None:
        if self._ttl_seconds <= 0:
            return None
        key = self._make_key(user_role, prompt_version, model, question)
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            if entry.expires_at <= now:
                self._store.pop(key, None)
                return None
            self._store.move_to_end(key)
            return entry.answer, list(entry.citations)

    def set(
        self,
        user_role: str,
        prompt_version: str,
        model: str,
        question: str,
        answer: str,
        citations: list[str],
    ) -> None:
        if self._ttl_seconds <= 0:
            return
        key = self._make_key(user_role, prompt_version, model, question)
        expires_at = time.monotonic() + self._ttl_seconds
        with self._lock:
            self._store[key] = _CacheEntry(
                answer=answer,
                citations=list(citations),
                expires_at=expires_at,
            )
            self._store.move_to_end(key)
            while len(self._store) > self._max_entries:
                self._store.popitem(last=False)

    def size(self) -> int:
        now = time.monotonic()
        with self._lock:
            expired = [k for k, v in self._store.items() if v.expires_at <= now]
            for k in expired:
                self._store.pop(k, None)
            return len(self._store)


def _build_resilient_httpx_client() -> httpx2.Client:
    """Create a keep-alive httpx2 client resilient to Windows/OpenSSL 3.0 UNEXPECTED_EOF drops."""
    ssl_ctx = ssl.create_default_context(cafile=certifi.where())
    if hasattr(ssl, "OP_IGNORE_UNEXPECTED_EOF"):
        ssl_ctx.options |= ssl.OP_IGNORE_UNEXPECTED_EOF
    return httpx2.Client(
        verify=ssl_ctx,
        http2=False,
        follow_redirects=True,
        timeout=httpx2.Timeout(60.0, connect=15.0),
        limits=httpx2.Limits(
            max_connections=20,
            max_keepalive_connections=5,
            keepalive_expiry=30.0,
        ),
    )


def _build_user_message(question: str, context_block: str) -> str:
    return (
        f"{context_block}\n\n"
        f"Question: {question}\n\n"
        "Remember: Answer ONLY from <context>, cite claims inline as [doc_name §section], "
        'or say "I don\'t know based on current company docs. Please contact HR." if missing.'
    )


def _build_generation_config(
    prompt_cfg: PromptConfig, include_thinking: bool = True
) -> types.GenerateContentConfig:
    """Build Gemini GenerateContentConfig with output cap and model-appropriate minimal thinking."""
    kwargs: dict[str, object] = {
        "system_instruction": prompt_cfg.system_prompt,
        "temperature": prompt_cfg.temperature,
        "max_output_tokens": prompt_cfg.max_output_tokens,
    }
    if include_thinking:
        model_lower = prompt_cfg.model.lower()
        if "gemini-3" in model_lower and prompt_cfg.thinking_level:
            kwargs["thinking_config"] = types.ThinkingConfig(
                thinking_level=prompt_cfg.thinking_level
            )
        elif "gemini-2.5" in model_lower and prompt_cfg.thinking_budget is not None:
            kwargs["thinking_config"] = types.ThinkingConfig(
                thinking_budget=prompt_cfg.thinking_budget
            )
    return types.GenerateContentConfig(**kwargs)


class GeminiLLMGenerator:
    """Layer 0 LLM wrapper calling Google Gemini via `google-genai` (sync + streaming)."""

    def __init__(self, api_key: str) -> None:
        self._api_key = api_key
        self._http_client: httpx2.Client | None = None
        self._client: genai.Client | None = None
        if api_key:
            self._init_client()

    def _init_client(self) -> None:
        if self._http_client is not None:
            try:
                self._http_client.close()
            except Exception:
                pass
        self._http_client = _build_resilient_httpx_client()
        self._client = genai.Client(
            api_key=self._api_key,
            http_options=types.HttpOptions(httpx_client=self._http_client),
        )

    def close(self) -> None:
        if self._http_client is not None:
            try:
                self._http_client.close()
            except Exception:
                pass
            self._http_client = None

    def _ensure_client(self) -> genai.Client:
        if self._client is None:
            raise HTTPException(
                status_code=503,
                detail=(
                    "GEMINI_API_KEY is not configured. Copy .env.example to .env, "
                    "set GEMINI_API_KEY, and restart the server."
                ),
            )
        return self._client

    def generate(self, question: str, context_block: str, prompt_cfg: PromptConfig) -> str:
        self._ensure_client()
        user_message = _build_user_message(question, context_block)
        include_thinking = True
        last_transport_err: Exception | None = None

        for attempt in range(3):
            try:
                client = self._ensure_client()
                response = client.models.generate_content(
                    model=prompt_cfg.model,
                    contents=user_message,
                    config=_build_generation_config(
                        prompt_cfg, include_thinking=include_thinking
                    ),
                )
                text = (response.text or "").strip()
                if not text:
                    return get_settings().fallback_answer
                return text
            except genai_errors.APIError as exc:
                msg = str(exc.message or exc)
                if include_thinking and exc.code == 400 and "thinking" in msg.lower():
                    logger.warning("Model rejected thinking_config; retrying without it.")
                    include_thinking = False
                    continue
                status_code = exc.code if isinstance(exc.code, int) and 400 <= exc.code < 600 else 502
                logger.error("Gemini API error (%s): %s", status_code, msg)
                raise HTTPException(
                    status_code=status_code,
                    detail=f"Gemini API error ({status_code}): {msg}",
                ) from exc
            except (httpx2.ConnectError, httpx2.RemoteProtocolError, httpx2.ReadError, ssl.SSLError) as exc:
                last_transport_err = exc
                logger.warning(
                    "Transient TLS/network error calling Gemini (attempt %d/3): %s",
                    attempt + 1,
                    exc,
                )
                self._init_client()
                if attempt < 2:
                    time.sleep(0.4 * (attempt + 1))

        raise HTTPException(
            status_code=502,
            detail=(
                f"Failed to reach Gemini API over TLS after 3 attempts: {last_transport_err}. "
                "Check your network, VPN, firewall, or antivirus HTTPS scanning."
            ),
        )

    def generate_stream(
        self, question: str, context_block: str, prompt_cfg: PromptConfig
    ) -> Iterator[str]:
        """Yield text deltas from Gemini as soon as tokens arrive (low TTFT)."""
        self._ensure_client()
        user_message = _build_user_message(question, context_block)
        include_thinking = True
        last_transport_err: Exception | None = None

        for attempt in range(3):
            emitted_any = False
            try:
                client = self._ensure_client()
                stream = client.models.generate_content_stream(
                    model=prompt_cfg.model,
                    contents=user_message,
                    config=_build_generation_config(
                        prompt_cfg, include_thinking=include_thinking
                    ),
                )
                for chunk in stream:
                    delta = chunk.text or ""
                    if delta:
                        emitted_any = True
                        yield delta
                return
            except genai_errors.APIError as exc:
                msg = str(exc.message or exc)
                if not emitted_any and include_thinking and exc.code == 400 and "thinking" in msg.lower():
                    logger.warning("Model rejected thinking_config during stream; retrying without it.")
                    include_thinking = False
                    continue
                status_code = exc.code if isinstance(exc.code, int) and 400 <= exc.code < 600 else 502
                logger.error("Gemini stream API error (%s): %s", status_code, msg)
                raise HTTPException(
                    status_code=status_code,
                    detail=f"Gemini API error ({status_code}): {msg}",
                ) from exc
            except (httpx2.ConnectError, httpx2.RemoteProtocolError, httpx2.ReadError, ssl.SSLError) as exc:
                last_transport_err = exc
                logger.warning(
                    "Transient TLS/network error streaming Gemini (attempt %d/3): %s",
                    attempt + 1,
                    exc,
                )
                self._init_client()
                if emitted_any or attempt >= 2:
                    break
                time.sleep(0.4 * (attempt + 1))

        raise HTTPException(
            status_code=502,
            detail=(
                f"Failed to stream from Gemini API over TLS: {last_transport_err}. "
                "Check your network, VPN, firewall, or antivirus HTTPS scanning."
            ),
        )


def _build_citations(answer: str, chunks: list[RetrievedChunk]) -> list[str]:
    """Return unique `doc_name §section` citations for retrieved chunks (empty on refusal)."""
    lowered = answer.lower()
    if lowered.startswith("i don't know") or "i don't know based on current company docs" in lowered:
        return []

    seen: set[str] = set()
    citations: list[str] = []
    for chunk in chunks:
        cite = chunk.citation
        if cite not in seen:
            seen.add(cite)
            citations.append(cite)
    return citations


def _sse_event(event: str, payload: dict[str, object]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def create_app(
    settings: Settings | None = None,
    retriever: HybridRetriever | None = None,
    llm_generator: LLMGenerator | None = None,
) -> FastAPI:
    """Application factory creating the FastAPI service."""
    cfg = settings or get_settings()
    prompt_cfg = load_prompt_config(cfg.prompt_path)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        owns_retriever = retriever is None
        app.state.settings = cfg
        app.state.prompt_config = prompt_cfg
        app.state.retriever = retriever or HybridRetriever(cfg)
        app.state.llm = llm_generator or GeminiLLMGenerator(
            cfg.gemini_api_key if cfg.has_gemini_api_key else ""
        )
        app.state.cache = RoleScopedCache(
            ttl_seconds=cfg.cache_ttl_seconds,
            max_entries=cfg.cache_max_entries,
        )
        logger.info(
            "Glass Tower ready | prompt=%s | model=%s | top_k=%d | max_out=%d | cache_ttl=%ds",
            prompt_cfg.version,
            prompt_cfg.model,
            cfg.retrieval_top_k,
            prompt_cfg.max_output_tokens,
            cfg.cache_ttl_seconds,
        )
        try:
            yield
        finally:
            if owns_retriever and hasattr(app.state, "retriever"):
                app.state.retriever.close()
            if hasattr(app.state, "llm") and hasattr(app.state.llm, "close"):
                app.state.llm.close()

    app = FastAPI(
        title="Glass Tower — Acme Enterprise AI Agent (Day 1)",
        description="Layer 0 (Gemini API) + Layer 1 (Versioned Prompt) + Layer 2 (Permission-Aware Hybrid RAG) + Low-Latency Streaming & Role-Keyed Cache",
        version=prompt_cfg.version,
        lifespan=lifespan,
    )

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        active_retriever: HybridRetriever = app.state.retriever
        active_cfg: Settings = app.state.settings
        active_prompt: PromptConfig = app.state.prompt_config
        active_cache: RoleScopedCache = app.state.cache
        count = 0
        if active_retriever.client.collection_exists(active_cfg.collection_name):
            count = active_retriever.client.count(
                collection_name=active_cfg.collection_name,
                exact=True,
            ).count
        return HealthResponse(
            status="ok",
            prompt_version=active_prompt.version,
            model=active_prompt.model,
            collection=active_cfg.collection_name,
            indexed_chunks=count,
            gemini_configured=active_cfg.has_gemini_api_key,
            cache_entries=active_cache.size(),
        )

    @app.post("/v1/ask", response_model=AskResponse)
    def ask(payload: AskRequest) -> AskResponse:
        start = time.perf_counter()
        active_retriever: HybridRetriever = app.state.retriever
        active_prompt: PromptConfig = app.state.prompt_config
        active_cfg: Settings = app.state.settings
        active_llm: LLMGenerator = app.state.llm
        active_cache: RoleScopedCache = app.state.cache

        # Layer 6: Role-keyed response cache lookup
        cached_hit = active_cache.get(
            user_role=payload.user_role,
            prompt_version=active_prompt.version,
            model=active_prompt.model,
            question=payload.question,
        )
        if cached_hit is not None:
            answer, citations = cached_hit
            elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
            logger.info(
                "ask | role=%s | cached=True | total_ms=%.2f",
                payload.user_role,
                elapsed_ms,
            )
            return AskResponse(
                answer=answer,
                citations=citations,
                prompt_version=active_prompt.version,
                model=active_prompt.model,
                latency_ms=elapsed_ms,
                retrieval_ms=0.0,
                llm_ms=0.0,
                cached=True,
            )

        t_ret_start = time.perf_counter()
        chunks = active_retriever.search(
            query=payload.question,
            user_role=payload.user_role,
            top_k=active_cfg.retrieval_top_k,
        )
        retrieval_ms = round((time.perf_counter() - t_ret_start) * 1000, 2)

        if not chunks:
            elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
            return AskResponse(
                answer=active_cfg.fallback_answer,
                citations=[],
                prompt_version=active_prompt.version,
                model=active_prompt.model,
                latency_ms=elapsed_ms,
                retrieval_ms=retrieval_ms,
                llm_ms=0.0,
                cached=False,
            )

        context_block = format_context_block(chunks)
        t_llm_start = time.perf_counter()
        answer = active_llm.generate(
            question=payload.question,
            context_block=context_block,
            prompt_cfg=active_prompt,
        )
        llm_ms = round((time.perf_counter() - t_llm_start) * 1000, 2)

        citations = _build_citations(answer, chunks)
        active_cache.set(
            user_role=payload.user_role,
            prompt_version=active_prompt.version,
            model=active_prompt.model,
            question=payload.question,
            answer=answer,
            citations=citations,
        )
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)

        logger.info(
            "ask | role=%s | chunks=%d | prompt=%s | retrieval_ms=%.2f | llm_ms=%.2f | total_ms=%.2f | cached=False",
            payload.user_role,
            len(chunks),
            active_prompt.version,
            retrieval_ms,
            llm_ms,
            elapsed_ms,
        )

        return AskResponse(
            answer=answer,
            citations=citations,
            prompt_version=active_prompt.version,
            model=active_prompt.model,
            latency_ms=elapsed_ms,
            retrieval_ms=retrieval_ms,
            llm_ms=llm_ms,
            cached=False,
        )

    @app.post("/v1/ask/stream")
    def ask_stream(payload: AskRequest) -> StreamingResponse:
        """Stream answer tokens via Server-Sent Events (SSE) for low Time-To-First-Token."""
        active_retriever: HybridRetriever = app.state.retriever
        active_prompt: PromptConfig = app.state.prompt_config
        active_cfg: Settings = app.state.settings
        active_llm: LLMGenerator = app.state.llm
        active_cache: RoleScopedCache = app.state.cache

        def event_stream() -> Iterator[str]:
            start = time.perf_counter()

            # Layer 6: Role-keyed cache hit -> instant response
            cached_hit = active_cache.get(
                user_role=payload.user_role,
                prompt_version=active_prompt.version,
                model=active_prompt.model,
                question=payload.question,
            )
            if cached_hit is not None:
                answer, citations = cached_hit
                elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
                logger.info(
                    "ask_stream | role=%s | cached=True | total_ms=%.2f",
                    payload.user_role,
                    elapsed_ms,
                )
                yield _sse_event("token", {"text": answer})
                yield _sse_event(
                    "done",
                    AskResponse(
                        answer=answer,
                        citations=citations,
                        prompt_version=active_prompt.version,
                        model=active_prompt.model,
                        latency_ms=elapsed_ms,
                        retrieval_ms=0.0,
                        llm_ms=0.0,
                        cached=True,
                    ).model_dump(),
                )
                return

            t_ret_start = time.perf_counter()
            chunks = active_retriever.search(
                query=payload.question,
                user_role=payload.user_role,
                top_k=active_cfg.retrieval_top_k,
            )
            retrieval_ms = round((time.perf_counter() - t_ret_start) * 1000, 2)

            if not chunks:
                answer = active_cfg.fallback_answer
                elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
                yield _sse_event("token", {"text": answer})
                yield _sse_event(
                    "done",
                    AskResponse(
                        answer=answer,
                        citations=[],
                        prompt_version=active_prompt.version,
                        model=active_prompt.model,
                        latency_ms=elapsed_ms,
                        retrieval_ms=retrieval_ms,
                        llm_ms=0.0,
                        cached=False,
                    ).model_dump(),
                )
                return

            context_block = format_context_block(chunks)
            t_llm_start = time.perf_counter()
            parts: list[str] = []

            try:
                if hasattr(active_llm, "generate_stream"):
                    for delta in active_llm.generate_stream(
                        question=payload.question,
                        context_block=context_block,
                        prompt_cfg=active_prompt,
                    ):
                        parts.append(delta)
                        yield _sse_event("token", {"text": delta})
                else:
                    full = active_llm.generate(
                        question=payload.question,
                        context_block=context_block,
                        prompt_cfg=active_prompt,
                    )
                    parts.append(full)
                    yield _sse_event("token", {"text": full})
            except HTTPException as exc:
                yield _sse_event("error", {"status": exc.status_code, "detail": str(exc.detail)})
                return
            except Exception as exc:
                logger.exception("Unexpected error in ask_stream")
                yield _sse_event("error", {"status": 500, "detail": str(exc)})
                return

            llm_ms = round((time.perf_counter() - t_llm_start) * 1000, 2)
            answer = "".join(parts).strip() or active_cfg.fallback_answer
            citations = _build_citations(answer, chunks)
            active_cache.set(
                user_role=payload.user_role,
                prompt_version=active_prompt.version,
                model=active_prompt.model,
                question=payload.question,
                answer=answer,
                citations=citations,
            )
            elapsed_ms = round((time.perf_counter() - start) * 1000, 2)

            logger.info(
                "ask_stream | role=%s | chunks=%d | prompt=%s | retrieval_ms=%.2f | llm_ms=%.2f | total_ms=%.2f | cached=False",
                payload.user_role,
                len(chunks),
                active_prompt.version,
                retrieval_ms,
                llm_ms,
                elapsed_ms,
            )

            yield _sse_event(
                "done",
                AskResponse(
                    answer=answer,
                    citations=citations,
                    prompt_version=active_prompt.version,
                    model=active_prompt.model,
                    latency_ms=elapsed_ms,
                    retrieval_ms=retrieval_ms,
                    llm_ms=llm_ms,
                    cached=False,
                ).model_dump(),
            )

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/", response_class=HTMLResponse)
    def chat_ui() -> HTMLResponse:
        return HTMLResponse(content=CHAT_UI_HTML)

    return app


CHAT_UI_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Glass Tower · Acme AI (Day 1)</title>
  <style>
    :root {
      --bg: #0b101b;
      --panel: #121a2b;
      --panel-2: #182238;
      --border: #253352;
      --text: #e6edf7;
      --muted: #8ea0bf;
      --accent: #38bdf8;
      --accent-soft: rgba(56, 189, 248, 0.14);
      --ok: #34d399;
      --warn: #f59e0b;
      --danger: #f87171;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
      background: radial-gradient(circle at top, #13203a 0%, var(--bg) 55%);
      color: var(--text);
      min-height: 100vh;
      display: flex;
      justify-content: center;
      padding: 24px 16px;
    }
    .app {
      width: 100%;
      max-width: 880px;
      display: flex;
      flex-direction: column;
      height: calc(100vh - 48px);
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 16px;
      overflow: hidden;
      box-shadow: 0 24px 60px rgba(0, 0, 0, 0.45);
    }
    header {
      padding: 16px 20px;
      border-bottom: 1px solid var(--border);
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      background: rgba(18, 26, 43, 0.9);
    }
    .brand h1 {
      margin: 0;
      font-size: 1.05rem;
      letter-spacing: 0.2px;
    }
    .brand p {
      margin: 2px 0 0;
      font-size: 0.78rem;
      color: var(--muted);
    }
    .controls {
      display: flex;
      align-items: center;
      gap: 10px;
    }
    label.role-label {
      font-size: 0.8rem;
      color: var(--muted);
    }
    select {
      background: var(--panel-2);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 7px 12px;
      font-size: 0.85rem;
      cursor: pointer;
    }
    .badge {
      font-size: 0.72rem;
      padding: 4px 8px;
      border-radius: 999px;
      background: var(--accent-soft);
      color: var(--accent);
      border: 1px solid rgba(56, 189, 248, 0.35);
    }
    .suggestions {
      padding: 10px 20px;
      border-bottom: 1px solid var(--border);
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      background: rgba(11, 16, 27, 0.4);
    }
    .chip {
      background: var(--panel-2);
      color: var(--muted);
      border: 1px solid var(--border);
      border-radius: 999px;
      padding: 5px 11px;
      font-size: 0.76rem;
      cursor: pointer;
      transition: border-color 0.15s, color 0.15s;
    }
    .chip:hover {
      border-color: var(--accent);
      color: var(--text);
    }
    #messages {
      flex: 1;
      overflow-y: auto;
      padding: 20px;
      display: flex;
      flex-direction: column;
      gap: 14px;
    }
    .msg {
      max-width: 85%;
      padding: 12px 15px;
      border-radius: 12px;
      line-height: 1.5;
      font-size: 0.92rem;
      white-space: pre-wrap;
    }
    .msg.user {
      align-self: flex-end;
      background: #1d4ed8;
      color: #fff;
      border-bottom-right-radius: 4px;
    }
    .msg.bot {
      align-self: flex-start;
      background: var(--panel-2);
      border: 1px solid var(--border);
      border-bottom-left-radius: 4px;
    }
    .msg.error {
      border-color: var(--danger);
      color: #fecaca;
    }
    .meta {
      margin-top: 8px;
      padding-top: 8px;
      border-top: 1px solid rgba(255, 255, 255, 0.08);
      font-size: 0.74rem;
      color: var(--muted);
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
    }
    .cite-pill {
      background: rgba(52, 211, 153, 0.12);
      color: var(--ok);
      border: 1px solid rgba(52, 211, 153, 0.3);
      padding: 2px 8px;
      border-radius: 6px;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 0.72rem;
    }
    .cache-pill {
      background: rgba(245, 158, 11, 0.14);
      color: var(--warn);
      border: 1px solid rgba(245, 158, 11, 0.35);
      padding: 2px 7px;
      border-radius: 6px;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 0.7rem;
      font-weight: 600;
    }
    form {
      display: flex;
      gap: 10px;
      padding: 14px 20px;
      border-top: 1px solid var(--border);
      background: rgba(11, 16, 27, 0.75);
    }
    input[type="text"] {
      flex: 1;
      background: var(--panel-2);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 11px 14px;
      font-size: 0.92rem;
      outline: none;
    }
    input[type="text"]:focus {
      border-color: var(--accent);
    }
    button[type="submit"] {
      background: var(--accent);
      color: #061321;
      border: none;
      border-radius: 10px;
      padding: 0 20px;
      font-weight: 600;
      font-size: 0.9rem;
      cursor: pointer;
    }
    button[type="submit"]:disabled {
      opacity: 0.55;
      cursor: not-allowed;
    }
  </style>
</head>
<body>
  <div class="app">
    <header>
      <div class="brand">
        <h1>Glass Tower · Acme Enterprise AI</h1>
        <p>Layer 0 (Streaming Gemini) · Layer 1 (Versioned Prompt) · Layer 2 (RBAC Hybrid RAG) · Layer 6 (Role Cache)</p>
      </div>
      <div class="controls">
        <label class="role-label" for="role">Role:</label>
        <select id="role">
          <option value="intern">intern</option>
          <option value="employee">employee</option>
          <option value="hr_admin">hr_admin</option>
        </select>
        <span class="badge" id="status-badge">checking...</span>
      </div>
    </header>

    <div class="suggestions">
      <button class="chip" type="button" data-q="How many paid leaves do interns get and can they carry forward?">Intern leave policy</button>
      <button class="chip" type="button" data-q="Which form do I submit to report a security incident? (Form SEC-101)">Form SEC-101 lookup</button>
      <button class="chip" type="button" data-q="How often must passwords be rotated?">Password rotation</button>
      <button class="chip" type="button" data-q="What is the CEO's annual base salary?">CEO salary (RBAC test)</button>
    </div>

    <div id="messages">
      <div class="msg bot">
        Welcome to <strong>Acme AI</strong>. Select a role above (<code>intern</code>, <code>employee</code>, or <code>hr_admin</code>) and ask a question about company policies. Responses stream live!
      </div>
    </div>

    <form id="chat-form">
      <input id="question" type="text" placeholder="Ask about leave policies, IT security, or executive compensation..." autocomplete="off" required />
      <button id="send-btn" type="submit">Ask</button>
    </form>
  </div>

  <script>
    const messagesEl = document.getElementById("messages");
    const formEl = document.getElementById("chat-form");
    const inputEl = document.getElementById("question");
    const roleEl = document.getElementById("role");
    const sendBtn = document.getElementById("send-btn");
    const statusBadge = document.getElementById("status-badge");

    async function loadHealth() {
      try {
        const res = await fetch("/health");
        const data = await res.json();
        statusBadge.textContent = `${data.prompt_version} · ${data.model} · ${data.indexed_chunks} chunks`;
      } catch {
        statusBadge.textContent = "offline";
      }
    }

    function createMessageBubble(initialText, cls) {
      const div = document.createElement("div");
      div.className = `msg ${cls}`;
      const body = document.createElement("div");
      body.className = "msg-body";
      body.textContent = initialText;
      div.appendChild(body);
      messagesEl.appendChild(div);
      messagesEl.scrollTop = messagesEl.scrollHeight;
      return { div, body };
    }

    function attachMeta(div, metaData) {
      const meta = document.createElement("div");
      meta.className = "meta";

      if (metaData.cached) {
        const cachePill = document.createElement("span");
        cachePill.className = "cache-pill";
        cachePill.textContent = "CACHED";
        meta.appendChild(cachePill);
      }

      if (metaData.citations && metaData.citations.length > 0) {
        metaData.citations.forEach((c) => {
          const pill = document.createElement("span");
          pill.className = "cite-pill";
          pill.textContent = c;
          meta.appendChild(pill);
        });
      }

      const timing = metaData.cached
        ? `${metaData.latency_ms}ms`
        : `total ${metaData.latency_ms}ms (rag ${metaData.retrieval_ms}ms · llm ${metaData.llm_ms}ms)`;
      const stats = document.createElement("span");
      stats.textContent = `role: ${metaData.role} · ${metaData.prompt_version} · ${metaData.model} · ${timing}`;
      meta.appendChild(stats);
      div.appendChild(meta);
      messagesEl.scrollTop = messagesEl.scrollHeight;
    }

    async function askQuestion(question) {
      const role = roleEl.value;
      createMessageBubble(`[${role}] ${question}`, "user");
      const { div: botDiv, body: botBody } = createMessageBubble("Searching authorized docs...", "bot");
      sendBtn.disabled = true;

      try {
        const res = await fetch("/v1/ask/stream", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ question, user_role: role }),
        });

        if (!res.ok || !res.body) {
          const text = await res.text();
          botDiv.classList.add("error");
          botBody.textContent = `Error (${res.status}): ${text || "Request failed"}`;
          return;
        }

        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";
        let started = false;

        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });

          const events = buffer.split("\\n\\n");
          buffer = events.pop() || "";

          for (const rawEvent of events) {
            if (!rawEvent.trim()) continue;
            let eventType = "message";
            let dataStr = "";
            for (const line of rawEvent.split("\\n")) {
              if (line.startsWith("event:")) eventType = line.slice(6).trim();
              if (line.startsWith("data:")) dataStr += line.slice(5).trim();
            }
            if (!dataStr) continue;
            const payload = JSON.parse(dataStr);

            if (eventType === "token") {
              if (!started) {
                botBody.textContent = "";
                started = true;
              }
              botBody.textContent += payload.text;
              messagesEl.scrollTop = messagesEl.scrollHeight;
            } else if (eventType === "done") {
              if (!started) {
                botBody.textContent = payload.answer;
              }
              attachMeta(botDiv, { ...payload, role });
            } else if (eventType === "error") {
              botDiv.classList.add("error");
              botBody.textContent = `Error (${payload.status || 500}): ${payload.detail || "Stream failed"}`;
            }
          }
        }
      } catch (err) {
        botDiv.classList.add("error");
        botBody.textContent = `Network error: ${err.message}`;
      } finally {
        sendBtn.disabled = false;
        inputEl.focus();
      }
    }

    formEl.addEventListener("submit", (e) => {
      e.preventDefault();
      const q = inputEl.value.trim();
      if (!q) return;
      inputEl.value = "";
      askQuestion(q);
    });

    document.querySelectorAll(".chip").forEach((btn) => {
      btn.addEventListener("click", () => {
        const q = btn.getAttribute("data-q");
        if (q) askQuestion(q);
      });
    });

    loadHealth();
  </script>
</body>
</html>
"""

app = create_app()
