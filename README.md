# Glass Tower — Enterprise AI Agent (Day 1)

Production-grade FastAPI service implementing the first three layers of the **7-Layer Glass Tower** architecture:

- **Layer 0 — LLM API (`src/api.py`):** Google Gemini (`gemini-2.5-flash`) via the official `google-genai` SDK.
- **Layer 1 — Git-Versioned System Prompt (`prompts/v1.yaml`):** Versioned persona (`Acme AI`), strict `<context>`-only grounding, inline `[doc_name §section]` citations, and zero secrets in prompt.
- **Layer 2 — Permission-Aware Hybrid RAG (`src/ingest.py`, `src/retriever.py`):**
  - Heading-based Markdown chunking (`##` sections) with `doc_name`, `section`, `text`, `updated_at`, and `allowed_roles` payload metadata.
  - Local disk-persisted Qdrant (`./qdrant_local`) `acme_docs` collection with Dense (`BAAI/bge-small-en-v1.5`, 384-dim Cosine) + Sparse BM25 (`Qdrant/bm25` with IDF modifier).
  - Pre-filtered RBAC (`FieldCondition` on `allowed_roles`) enforced **inside every Qdrant prefetch** before scoring and **Reciprocal Rank Fusion (`Fusion.RRF`)**.

## Project Structure

```text
.
├── data/docs/
│   ├── leave_policy.md        # intern, employee, hr_admin
│   ├── it_security.md         # intern, employee, hr_admin
│   └── exec_compensation.md   # hr_admin only
├── prompts/
│   └── v1.yaml                # Layer 1 versioned system prompt + model config
├── src/
│   ├── config.py              # Environment, paths, and YAML prompt loader
│   ├── ingest.py              # Offline Markdown chunking + Qdrant hybrid indexing
│   ├── retriever.py           # RBAC pre-filtered Dense + BM25 + RRF retriever
│   └── api.py                 # FastAPI app (POST /v1/ask, GET /health, GET /)
├── tests/
│   └── test_day1.py           # Automated Day 1 verification suite
├── requirements.txt
├── .env.example
└── README.md
```

## Quickstart

### 1. Activate Virtual Environment & Configure API Key

```powershell
.\venv\Scripts\Activate.ps1
Copy-Item .env.example .env
# Edit .env and set GEMINI_API_KEY=<your_real_gemini_api_key>
```

### 2. Ingest Company Documents into Local Qdrant

```powershell
python src/ingest.py
```

### 3. Run Automated Verification Tests

```powershell
python tests/test_day1.py
```

### 4. Start the FastAPI Server & Live Chat UI

```powershell
uvicorn src.api:app --reload --port 8000
```

Open [http://localhost:8000](http://localhost:8000) to chat with Acme AI and switch between `intern`, `employee`, and `hr_admin` roles live, or call `POST /v1/ask`:

```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8000/v1/ask -ContentType "application/json" -Body '{"question":"What is the CEO salary?","user_role":"intern"}'
```
