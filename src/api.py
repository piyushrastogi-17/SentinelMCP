"""Glass Tower Day 1 FastAPI service (Layer 0 LLM API + Layer 1 Prompt + Layer 2 Hybrid RAG)."""

from __future__ import annotations

import logging
import ssl
import time
from contextlib import asynccontextmanager
from typing import Literal, Protocol

import certifi
import httpx2
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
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
    """Incoming request schema for POST /v1/ask."""

    question: str = Field(..., min_length=1, max_length=2000, description="User's question.")
    user_role: UserRole = Field(
        default="intern",
        description="Caller RBAC role enforced at Qdrant retrieval pre-filtering.",
    )


class AskResponse(BaseModel):
    """Structured response returned by POST /v1/ask."""

    answer: str
    citations: list[str]
    prompt_version: str
    model: str
    latency_ms: float


class HealthResponse(BaseModel):
    """Health check response schema."""

    status: str
    prompt_version: str
    model: str
    collection: str
    indexed_chunks: int
    gemini_configured: bool


class LLMGenerator(Protocol):
    """Protocol for Layer 0 LLM generation (enables clean testing/injection)."""

    def generate(self, question: str, context_block: str, prompt_cfg: PromptConfig) -> str:
        ...


def _build_resilient_httpx_client() -> httpx2.Client:
    """Create an httpx2 client resilient to Windows/OpenSSL 3.0 UNEXPECTED_EOF TLS drops."""
    ssl_ctx = ssl.create_default_context(cafile=certifi.where())
    if hasattr(ssl, "OP_IGNORE_UNEXPECTED_EOF"):
        ssl_ctx.options |= ssl.OP_IGNORE_UNEXPECTED_EOF
    return httpx2.Client(
        verify=ssl_ctx,
        http2=False,
        follow_redirects=True,
        timeout=httpx2.Timeout(60.0, connect=15.0),
        limits=httpx2.Limits(max_keepalive_connections=0),
    )


class GeminiLLMGenerator:
    """Layer 0 LLM wrapper calling Google Gemini via `google-genai`."""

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

    def generate(self, question: str, context_block: str, prompt_cfg: PromptConfig) -> str:
        if self._client is None:
            raise HTTPException(
                status_code=503,
                detail=(
                    "GEMINI_API_KEY is not configured. Copy .env.example to .env, "
                    "set GEMINI_API_KEY, and restart the server."
                ),
            )

        user_message = (
            f"{context_block}\n\n"
            f"Question: {question}\n\n"
            "Remember: Answer ONLY from <context>, cite claims inline as [doc_name §section], "
            'or say "I don\'t know based on current company docs. Please contact HR." if missing.'
        )

        last_transport_err: Exception | None = None
        for attempt in range(3):
            try:
                response = self._client.models.generate_content(
                    model=prompt_cfg.model,
                    contents=user_message,
                    config=types.GenerateContentConfig(
                        system_instruction=prompt_cfg.system_prompt,
                        temperature=prompt_cfg.temperature,
                    ),
                )
                text = (response.text or "").strip()
                if not text:
                    return get_settings().fallback_answer
                return text
            except genai_errors.APIError as exc:
                status_code = exc.code if isinstance(exc.code, int) and 400 <= exc.code < 600 else 502
                logger.error("Gemini API error (%s): %s", status_code, exc.message)
                raise HTTPException(
                    status_code=status_code,
                    detail=f"Gemini API error ({status_code}): {exc.message}",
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
                    time.sleep(0.6 * (attempt + 1))

        raise HTTPException(
            status_code=502,
            detail=(
                f"Failed to reach Gemini API over TLS after 3 attempts: {last_transport_err}. "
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
        logger.info(
            "Glass Tower Day 1 ready | prompt=%s | model=%s | qdrant=%s",
            prompt_cfg.version,
            prompt_cfg.model,
            cfg.qdrant_path,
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
        description="Layer 0 (Gemini API) + Layer 1 (Versioned Prompt) + Layer 2 (Permission-Aware Hybrid RAG)",
        version=prompt_cfg.version,
        lifespan=lifespan,
    )

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        active_retriever: HybridRetriever = app.state.retriever
        active_cfg: Settings = app.state.settings
        active_prompt: PromptConfig = app.state.prompt_config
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
        )

    @app.post("/v1/ask", response_model=AskResponse)
    def ask(payload: AskRequest) -> AskResponse:
        start = time.perf_counter()
        active_retriever: HybridRetriever = app.state.retriever
        active_prompt: PromptConfig = app.state.prompt_config
        active_cfg: Settings = app.state.settings
        active_llm: LLMGenerator = app.state.llm

        chunks = active_retriever.search(
            query=payload.question,
            user_role=payload.user_role,
            top_k=active_cfg.retrieval_top_k,
        )

        if not chunks:
            elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
            return AskResponse(
                answer=active_cfg.fallback_answer,
                citations=[],
                prompt_version=active_prompt.version,
                model=active_prompt.model,
                latency_ms=elapsed_ms,
            )

        context_block = format_context_block(chunks)
        answer = active_llm.generate(
            question=payload.question,
            context_block=context_block,
            prompt_cfg=active_prompt,
        )
        citations = _build_citations(answer, chunks)
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)

        logger.info(
            "ask | role=%s | chunks=%d | prompt=%s | latency_ms=%.2f",
            payload.user_role,
            len(chunks),
            active_prompt.version,
            elapsed_ms,
        )

        return AskResponse(
            answer=answer,
            citations=citations,
            prompt_version=active_prompt.version,
            model=active_prompt.model,
            latency_ms=elapsed_ms,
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
        <p>Layer 0 (Gemini) · Layer 1 (Versioned Prompt) · Layer 2 (RBAC Hybrid RAG)</p>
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
        Welcome to <strong>Acme AI</strong>. Select a role above (<code>intern</code>, <code>employee</code>, or <code>hr_admin</code>) and ask a question about company policies.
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
        statusBadge.textContent = `${data.prompt_version} · ${data.indexed_chunks} chunks`;
      } catch {
        statusBadge.textContent = "offline";
      }
    }

    function appendMessage(text, cls, metaData = null) {
      const div = document.createElement("div");
      div.className = `msg ${cls}`;
      div.textContent = text;

      if (metaData) {
        const meta = document.createElement("div");
        meta.className = "meta";

        if (metaData.citations && metaData.citations.length > 0) {
          metaData.citations.forEach((c) => {
            const pill = document.createElement("span");
            pill.className = "cite-pill";
            pill.textContent = c;
            meta.appendChild(pill);
          });
        }

        const stats = document.createElement("span");
        stats.textContent = `role: ${metaData.role} · ${metaData.prompt_version} · ${metaData.model} · ${metaData.latency_ms}ms`;
        meta.appendChild(stats);
        div.appendChild(meta);
      }

      messagesEl.appendChild(div);
      messagesEl.scrollTop = messagesEl.scrollHeight;
      return div;
    }

    async function askQuestion(question) {
      const role = roleEl.value;
      appendMessage(`[${role}] ${question}`, "user");
      const thinkingEl = appendMessage("Searching authorized docs & generating answer...", "bot");
      sendBtn.disabled = true;

      try {
        const res = await fetch("/v1/ask", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ question, user_role: role }),
        });

        const data = await res.json();
        thinkingEl.remove();

        if (!res.ok) {
          appendMessage(`Error (${res.status}): ${data.detail || "Request failed"}`, "bot error");
          return;
        }

        appendMessage(data.answer, "bot", { ...data, role });
      } catch (err) {
        thinkingEl.remove();
        appendMessage(`Network error: ${err.message}`, "bot error");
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
