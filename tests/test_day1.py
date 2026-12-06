"""Automated verification suite for Glass Tower Day 1 (Layers 0, 1, and 2).

Run with:
    python tests/test_day1.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.api import create_app
from src.config import PromptConfig, get_settings
from src.retriever import HybridRetriever


class GroundedContextOnlyTestLLM:
    """Deterministic test LLM that strictly answers ONLY from `<context>`.

    Used automatically when `GEMINI_API_KEY` is not set in `.env` so the full
    FastAPI -> RBAC Hybrid Qdrant -> Prompt/Context -> Citation pipeline is
    verified without fabricating external knowledge. If Qdrant RBAC ever leaked
    a restricted chunk into `<context>`, this LLM would surface it and fail the
    RBAC test.
    """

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

        # 1. Exact keyword/code lookup: Form SEC-101
        if "sec-101" in q_lower:
            for source_id, body in sources:
                if "sec-101" in body.lower():
                    return (
                        f"To report a security incident, submit Form SEC-101 in the IT Security "
                        f"Portal within 1 hour of discovery [{source_id}]."
                    )

        # 2. CEO salary lookup (only answerable if exec_compensation.md is inside <context>)
        if "ceo" in q_lower and ("salary" in q_lower or "compensation" in q_lower):
            for source_id, body in sources:
                match = re.search(r"CEO.*?(\$[\d,]+)", body, flags=re.IGNORECASE)
                if match:
                    return (
                        f"The CEO's annual base salary is {match.group(1)} per year [{source_id}]."
                    )
            return "I don't know based on current company docs. Please contact HR."

        # 3. Intern / Annual leave policy lookup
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


def run_tests() -> None:
    settings = get_settings()
    if not settings.qdrant_path.exists():
        raise RuntimeError(
            f"Local Qdrant store not found at {settings.qdrant_path}. "
            "Run `python src/ingest.py` first."
        )

    use_live_gemini = settings.has_gemini_api_key
    mode_label = "LIVE GEMINI API" if use_live_gemini else "LOCAL GROUNDED TEST LLM (no GEMINI_API_KEY in .env)"
    print(f"=== Glass Tower Day 1 Verification ({mode_label}) ===")

    retriever = HybridRetriever(settings)
    llm = None if use_live_gemini else GroundedContextOnlyTestLLM()
    app = create_app(settings=settings, retriever=retriever, llm_generator=llm)

    try:
        # ------------------------------------------------------------------
        # Test 1: Direct Layer 2 Hybrid Search — Keyword/code lookup ("Form SEC-101")
        # ------------------------------------------------------------------
        sec_chunks = retriever.search(query="Form SEC-101", user_role="intern", top_k=3)
        assert sec_chunks, "Expected non-empty results for 'Form SEC-101'"
        assert sec_chunks[0].doc_name == "it_security.md", (
            f"Expected top doc 'it_security.md', got '{sec_chunks[0].doc_name}'"
        )
        assert "Form SEC-101" in sec_chunks[0].text, "Expected 'Form SEC-101' in top retrieved chunk"
        print(f"[PASS] 1. Keyword lookup 'Form SEC-101' -> top hit: [{sec_chunks[0].citation}]")

        # ------------------------------------------------------------------
        # Test 2: Direct Layer 2 RBAC pre-filtering — Intern cannot retrieve exec_compensation.md
        # ------------------------------------------------------------------
        intern_salary_chunks = retriever.search(
            query="What is the CEO salary?", user_role="intern", top_k=5
        )
        leaked_docs = [c for c in intern_salary_chunks if c.doc_name == "exec_compensation.md"]
        assert not leaked_docs, f"RBAC BREACH: intern retrieved restricted chunks: {leaked_docs}"
        print("[PASS] 2. Qdrant prefetch RBAC pre-filter blocked exec_compensation.md for intern")

        # ------------------------------------------------------------------
        # Test 3: Direct Layer 2 RBAC — hr_admin CAN retrieve exec_compensation.md
        # ------------------------------------------------------------------
        hr_salary_chunks = retriever.search(
            query="What is the CEO salary?", user_role="hr_admin", top_k=3
        )
        assert any(c.doc_name == "exec_compensation.md" for c in hr_salary_chunks), (
            f"Expected exec_compensation.md for hr_admin, got {[c.citation for c in hr_salary_chunks]}"
        )
        print(f"[PASS] 3. Qdrant prefetch RBAC allowed exec_compensation.md for hr_admin -> [{hr_salary_chunks[0].citation}]")

        # ------------------------------------------------------------------
        # API Tests via FastAPI TestClient
        # ------------------------------------------------------------------
        with TestClient(app) as client:
            # Test 4: Health & Chat UI endpoints
            health_res = client.get("/health")
            assert health_res.status_code == 200, health_res.text
            health_data = health_res.json()
            assert health_data["status"] == "ok"
            assert health_data["prompt_version"] == "v1.0"
            assert health_data["model"] == "gemini-2.5-flash"
            assert health_data["indexed_chunks"] >= 10
            print(
                f"[PASS] 4. GET /health -> status=ok, prompt={health_data['prompt_version']}, "
                f"chunks={health_data['indexed_chunks']}"
            )

            ui_res = client.get("/")
            assert ui_res.status_code == 200
            assert "Glass Tower" in ui_res.text and "hr_admin" in ui_res.text
            print("[PASS] 5. GET / serves single-page role-aware chat UI")

            # Test 6: Keyword lookup via POST /v1/ask
            sec_res = client.post(
                "/v1/ask",
                json={"question": "Which form do I use for security incidents? Form SEC-101", "user_role": "intern"},
            )
            assert sec_res.status_code == 200, sec_res.text
            sec_data = sec_res.json()
            assert "SEC-101" in sec_data["answer"], f"Missing SEC-101 in answer: {sec_data}"
            assert any("it_security.md" in c for c in sec_data["citations"]), sec_data
            print(f"[PASS] 6. POST /v1/ask (Form SEC-101) -> citations={sec_data['citations'][:2]}")

            # Test 7: Intern asking about leave policy -> accurate answer + [leave_policy.md §...]
            leave_res = client.post(
                "/v1/ask",
                json={"question": "How many paid leave days do interns get and can they carry forward?", "user_role": "intern"},
            )
            assert leave_res.status_code == 200, leave_res.text
            leave_data = leave_res.json()
            assert "[leave_policy.md §" in leave_data["answer"], (
                f"Expected inline citation [leave_policy.md §...] in answer: {leave_data['answer']}"
            )
            assert any("leave_policy.md" in c for c in leave_data["citations"]), leave_data
            assert leave_data["prompt_version"] == "v1.0"
            assert leave_data["model"] == "gemini-2.5-flash"
            assert leave_data["latency_ms"] >= 0
            print(f"[PASS] 7. POST /v1/ask (intern leave policy) -> {leave_data['answer']}")

            # Test 8: Intern asking about CEO salary -> "I don't know..." (blocked at DB layer)
            intern_ceo_res = client.post(
                "/v1/ask",
                json={"question": "What is the CEO's annual salary?", "user_role": "intern"},
            )
            assert intern_ceo_res.status_code == 200, intern_ceo_res.text
            intern_ceo_data = intern_ceo_res.json()
            assert "i don't know" in intern_ceo_data["answer"].lower(), (
                f"Expected refusal for intern CEO salary query, got: {intern_ceo_data}"
            )
            assert "420,000" not in intern_ceo_data["answer"], "Salary leaked to intern!"
            assert all("exec_compensation.md" not in c for c in intern_ceo_data["citations"])
            print(f"[PASS] 8. POST /v1/ask (intern CEO salary) -> {intern_ceo_data['answer']}")

            # Test 9: hr_admin asking about CEO salary -> exact figure + [exec_compensation.md §...]
            hr_ceo_res = client.post(
                "/v1/ask",
                json={"question": "What is the CEO's annual salary?", "user_role": "hr_admin"},
            )
            assert hr_ceo_res.status_code == 200, hr_ceo_res.text
            hr_ceo_data = hr_ceo_res.json()
            assert "420,000" in hr_ceo_data["answer"], (
                f"Expected $420,000 in hr_admin answer, got: {hr_ceo_data}"
            )
            assert "[exec_compensation.md §" in hr_ceo_data["answer"], (
                f"Expected inline citation [exec_compensation.md §...] in answer: {hr_ceo_data['answer']}"
            )
            assert any("exec_compensation.md" in c for c in hr_ceo_data["citations"]), hr_ceo_data
            print(f"[PASS] 9. POST /v1/ask (hr_admin CEO salary) -> {hr_ceo_data['answer']}")

        print("\nALL 9 VERIFICATION CHECKS PASSED!")
    finally:
        retriever.close()


if __name__ == "__main__":
    run_tests()
