"""Automated verification suite for Glass Tower Day 1 + Low-Latency Optimizations.

Run with:
    python tests/test_day1.py
"""

from __future__ import annotations

import json
import os
import re
import sys
from collections.abc import Iterator
from pathlib import Path

from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.api import _build_generation_config, create_app
from src.config import PromptConfig, get_settings, load_prompt_config
from src.retriever import HybridRetriever


class GroundedContextOnlyTestLLM:
    """Deterministic test LLM that strictly answers ONLY from `<context>` (sync + streaming)."""

    def _parse_sources(self, context_block: str) -> list[tuple[str, str]]:
        pattern = re.compile(
            r"\[Source:\s*([^|\]]+?)\s*\|\s*Updated:[^\]]+\]\n(.*?)(?=\n\n---\n\n|\n</context>)",
            flags=re.DOTALL,
        )
        return [(m.group(1).strip(), m.group(2).strip()) for m in pattern.finditer(context_block)]

    def generate(self, question: str, context_block: str, prompt_cfg: PromptConfig) -> str:
        assert prompt_cfg.version == "v1.0", f"Unexpected prompt version: {prompt_cfg.version}"
        sources = self._parse_sources(context_block)
        q_lower = question.lower()

        if "sec-101" in q_lower:
            for source_id, body in sources:
                if "sec-101" in body.lower():
                    return (
                        f"To report a security incident, submit Form SEC-101 in the IT Security "
                        f"Portal within 1 hour of discovery [{source_id}]."
                    )

        if "ceo" in q_lower and ("salary" in q_lower or "compensation" in q_lower):
            for source_id, body in sources:
                match = re.search(r"CEO.*?(\$[\d,]+)", body, flags=re.IGNORECASE)
                if match:
                    return (
                        f"The CEO's annual base salary is {match.group(1)} per year [{source_id}]."
                    )
            return "I don't know based on current company docs. Please contact HR."

        if "leave" in q_lower:
            for source_id, body in sources:
                if "intern" in q_lower and "intern" in source_id.lower():
                    return (
                        f"Interns receive 1 paid leave day per completed month of their internship "
                        f"with no carry-forward [{source_id}]."
                    )
            for source_id, body in sources:
                if "leave_policy.md" in source_id:
                    return f"Per company leave policy, see details in [{source_id}]."

        return "I don't know based on current company docs. Please contact HR."

    def generate_stream(
        self, question: str, context_block: str, prompt_cfg: PromptConfig
    ) -> Iterator[str]:
        full = self.generate(question, context_block, prompt_cfg)
        words = full.split(" ")
        for idx, word in enumerate(words):
            yield word + (" " if idx < len(words) - 1 else "")


def _parse_sse(raw_body: str) -> list[tuple[str, dict[str, object]]]:
    events: list[tuple[str, dict[str, object]]] = []
    for block in raw_body.strip().split("\n\n"):
        if not block.strip():
            continue
        event_type = "message"
        data_str = ""
        for line in block.splitlines():
            if line.startswith("event:"):
                event_type = line[6:].strip()
            elif line.startswith("data:"):
                data_str += line[5:].strip()
        if data_str:
            events.append((event_type, json.loads(data_str)))
    return events


def run_tests() -> None:
    settings = get_settings()
    prompt_cfg = load_prompt_config(settings.prompt_path)
    if not settings.qdrant_path.exists():
        raise RuntimeError(
            f"Local Qdrant store not found at {settings.qdrant_path}. "
            "Run `python src/ingest.py` first."
        )

    use_live_gemini = os.getenv("USE_LIVE_GEMINI", "").lower() in ("1", "true", "yes")
    mode_label = "LIVE GEMINI API" if use_live_gemini else "LOCAL GROUNDED TEST LLM"
    print(f"=== Glass Tower Day 1 Verification ({mode_label}) ===")

    # ------------------------------------------------------------------
    # Test 0: Low-latency ThinkingConfig & output token caps across models
    # ------------------------------------------------------------------
    cfg_25 = _build_generation_config(
        PromptConfig(
            version="v1.0",
            model="gemini-2.5-flash",
            max_output_tokens=256,
            thinking_budget=0,
            thinking_level="MINIMAL",
            system_prompt="test",
        )
    )
    assert cfg_25.max_output_tokens == 256
    assert cfg_25.thinking_config is not None and cfg_25.thinking_config.thinking_budget == 0

    cfg_35 = _build_generation_config(
        PromptConfig(
            version="v1.0",
            model="gemini-3.5-flash-lite",
            max_output_tokens=256,
            thinking_budget=0,
            thinking_level="MINIMAL",
            system_prompt="test",
        )
    )
    assert cfg_35.max_output_tokens == 256
    assert cfg_35.thinking_config is not None and str(cfg_35.thinking_config.thinking_level).endswith("MINIMAL")
    print("[PASS] 0. ThinkingConfig & max_output_tokens validated for Gemini 2.5 and 3.5 models")

    retriever = HybridRetriever(settings)
    llm = None if use_live_gemini else GroundedContextOnlyTestLLM()
    app = create_app(settings=settings, retriever=retriever, llm_generator=llm)

    try:
        # Test 1: Direct Layer 2 Hybrid Search — Keyword/code lookup ("Form SEC-101")
        sec_chunks = retriever.search(query="Form SEC-101", user_role="intern", top_k=3)
        assert sec_chunks, "Expected non-empty results for 'Form SEC-101'"
        assert sec_chunks[0].doc_name == "it_security.md", (
            f"Expected top doc 'it_security.md', got '{sec_chunks[0].doc_name}'"
        )
        assert "Form SEC-101" in sec_chunks[0].text
        print(f"[PASS] 1. Keyword lookup 'Form SEC-101' -> top hit: [{sec_chunks[0].citation}]")

        # Test 2: Direct Layer 2 RBAC pre-filtering — Intern cannot retrieve exec_compensation.md
        intern_salary_chunks = retriever.search(
            query="What is the CEO salary?", user_role="intern", top_k=3
        )
        assert all(c.doc_name != "exec_compensation.md" for c in intern_salary_chunks)
        print("[PASS] 2. Qdrant prefetch RBAC pre-filter blocked exec_compensation.md for intern")

        # Test 3: Direct Layer 2 RBAC — hr_admin CAN retrieve exec_compensation.md
        hr_salary_chunks = retriever.search(
            query="What is the CEO salary?", user_role="hr_admin", top_k=3
        )
        assert any(c.doc_name == "exec_compensation.md" for c in hr_salary_chunks)
        print(f"[PASS] 3. Qdrant prefetch RBAC allowed exec_compensation.md for hr_admin -> [{hr_salary_chunks[0].citation}]")

        with TestClient(app) as client:
            # Test 4: Health & Chat UI endpoints
            health_res = client.get("/health")
            assert health_res.status_code == 200, health_res.text
            health_data = health_res.json()
            assert health_data["status"] == "ok"
            assert health_data["prompt_version"] == prompt_cfg.version
            assert health_data["model"] == prompt_cfg.model
            assert health_data["indexed_chunks"] >= 10
            print(
                f"[PASS] 4. GET /health -> status=ok, prompt={health_data['prompt_version']}, "
                f"model={health_data['model']}, chunks={health_data['indexed_chunks']}"
            )

            ui_res = client.get("/")
            assert ui_res.status_code == 200
            assert "/v1/ask/stream" in ui_res.text and "hr_admin" in ui_res.text
            print("[PASS] 5. GET / serves streaming role-aware chat UI")

            # Test 6: Keyword lookup via POST /v1/ask
            sec_res = client.post(
                "/v1/ask",
                json={"question": "Which form do I use for security incidents? Form SEC-101", "user_role": "intern"},
            )
            assert sec_res.status_code == 200, sec_res.text
            sec_data = sec_res.json()
            assert "SEC-101" in sec_data["answer"]
            assert any("it_security.md" in c for c in sec_data["citations"])
            assert "retrieval_ms" in sec_data and "llm_ms" in sec_data and sec_data["cached"] is False
            print(
                f"[PASS] 6. POST /v1/ask (Form SEC-101) -> retrieval={sec_data['retrieval_ms']}ms, "
                f"llm={sec_data['llm_ms']}ms"
            )

            # Test 7: Intern asking about leave policy -> accurate answer + [leave_policy.md §...]
            leave_res = client.post(
                "/v1/ask",
                json={"question": "How many paid leave days do interns get and can they carry forward?", "user_role": "intern"},
            )
            assert leave_res.status_code == 200, leave_res.text
            leave_data = leave_res.json()
            assert "[leave_policy.md §" in leave_data["answer"]
            assert any("leave_policy.md" in c for c in leave_data["citations"])
            print(f"[PASS] 7. POST /v1/ask (intern leave policy) -> {leave_data['answer']}")

            # Test 8: hr_admin asking about CEO salary -> exact figure + [exec_compensation.md §...]
            hr_ceo_res = client.post(
                "/v1/ask",
                json={"question": "What is the CEO's annual salary?", "user_role": "hr_admin"},
            )
            assert hr_ceo_res.status_code == 200, hr_ceo_res.text
            hr_ceo_data = hr_ceo_res.json()
            assert "420,000" in hr_ceo_data["answer"]
            assert "[exec_compensation.md §" in hr_ceo_data["answer"]
            assert hr_ceo_data["cached"] is False
            print(f"[PASS] 8. POST /v1/ask (hr_admin CEO salary) -> {hr_ceo_data['answer']}")

            # Test 9: Layer 6 Role-Keyed Cache — hr_admin repeat hits cache; intern MUST NOT see it!
            hr_ceo_cached = client.post(
                "/v1/ask",
                json={"question": "  what is the CEO's annual salary?  ", "user_role": "hr_admin"},
            )
            assert hr_ceo_cached.status_code == 200
            hr_cached_data = hr_ceo_cached.json()
            assert hr_cached_data["cached"] is True and hr_cached_data["llm_ms"] == 0.0
            assert "420,000" in hr_cached_data["answer"]

            intern_ceo_res = client.post(
                "/v1/ask",
                json={"question": "What is the CEO's annual salary?", "user_role": "intern"},
            )
            assert intern_ceo_res.status_code == 200
            intern_ceo_data = intern_ceo_res.json()
            assert "i don't know" in intern_ceo_data["answer"].lower(), (
                f"RBAC / CACHE LEAK! Intern got: {intern_ceo_data}"
            )
            assert "420,000" not in intern_ceo_data["answer"]
            assert all("exec_compensation.md" not in c for c in intern_ceo_data["citations"])
            print(
                f"[PASS] 9. Role-keyed cache hit for hr_admin ({hr_cached_data['latency_ms']}ms) "
                "and strictly isolated from intern!"
            )

            # Test 10: SSE Streaming endpoint POST /v1/ask/stream
            stream_res = client.post(
                "/v1/ask/stream",
                json={"question": "How many sick leaves are allowed for leave policy?", "user_role": "employee"},
            )
            assert stream_res.status_code == 200
            assert "text/event-stream" in stream_res.headers.get("content-type", "")
            events = _parse_sse(stream_res.text)
            token_events = [p for et, p in events if et == "token"]
            done_events = [p for et, p in events if et == "done"]
            assert len(token_events) >= 1, f"Expected streamed token events, got {events}"
            assert len(done_events) == 1, f"Expected 1 done event, got {events}"
            done_payload = done_events[0]
            reconstructed = "".join(str(t["text"]) for t in token_events).strip()
            assert reconstructed == done_payload["answer"]
            assert "retrieval_ms" in done_payload and "llm_ms" in done_payload
            print(
                f"[PASS] 10. POST /v1/ask/stream -> {len(token_events)} token chunks, "
                f"rag={done_payload['retrieval_ms']}ms, llm={done_payload['llm_ms']}ms"
            )

        print("\nALL 11 VERIFICATION CHECKS PASSED!")
    finally:
        retriever.close()


if __name__ == "__main__":
    run_tests()
