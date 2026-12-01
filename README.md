# Corrective RAG (CRAG) Pipeline with Dual-Model Routing & Strict Schema Guardrails

A production-oriented **Corrective Retrieval-Augmented Generation (CRAG)** application that decouples local CPU vector indexing from two-tier Groq inference (`openai/gpt-oss-20b` and `openai/gpt-oss-120b`). Every pipeline stage enforces deterministic JSON Schema constrained decoding (`strict: True`), inline citation grounding, and early-exit circuit breakers to minimize latency, token spend, and hallucinations.

---

## Architecture Overview

```text
[PDF / TXT / MD] ──► Sliding-Window Chunker ──► all-MiniLM-L6-v2 (CPU) ──► ChromaDB (Local Disk)
                                                                                  │
[User Question] ──► 1. Query Router & Rewriter (gpt-oss-20b, low) ──► 1–3 Queries ┘
                                                                        │
                    2. Multi-Query Cosine Search (ChromaDB) ◄───────────┘
                                   │
                    3. Batched Relevance Grader (gpt-oss-20b, low) ──► Filters Noise
                                   │
                    4. Citation-Backed Synthesizer (gpt-oss-120b) ──► Grounded JSON Response
```

### How It Works

1. **Local Ingestion & Deterministic Deduplication:**
   - Parses `.pdf`, `.txt`, and `.md` documents while preserving `source` filename and `page` metadata.
   - Slices text using a sliding window (`900` chars, `150`-char overlap) and assigns deterministic MD5 chunk IDs (`C-<hash>`) so repeated indexing updates records cleanly via `upsert()` without duplicates.
   - Embeds locally using `all-MiniLM-L6-v2` (384-d normalized vectors) into a persistent ChromaDB HNSW index—eliminating external embedding API costs.
2. **Stage 1 — Query Routing & Expansion (`gpt-oss-20b`):**
   - Evaluates whether the prompt requires document retrieval (`needs_retrieval`) and expands conversational questions into 1–3 keyword-rich search queries to bridge vocabulary mismatches.
3. **Stage 2 — Multi-Query Vector Retrieval (`ChromaDB`):**
   - Executes parallel cosine similarity lookups across all rewritten queries, deduplicates overlapping hits by lowest distance, and caps the candidate pool at `top_k * 2`.
4. **Stage 3 — Batched Chunk Relevance Grading (`gpt-oss-20b`):**
   - Evaluates all retrieved candidates in a single batched LLM call (`low` reasoning effort) to filter out keyword-matching noise before context reaches the synthesizer.
5. **Stage 4 — Citation-Backed Synthesis (`gpt-oss-120b`):**
   - Synthesizes answers strictly from verified chunks, attaching inline `[CHUNK_ID]` markers, verbatim source quotes, a `supported_by_context` verification flag, and two active-recall self-check questions.

---

## Key Engineering Features

- **Constrained Decoding (`strict: True`):** All three LLM stages (`ROUTE_SCHEMA`, `GRADE_SCHEMA`, `SYNTHESIS_SCHEMA`) use Groq's native JSON Schema mode, guaranteeing 100% schema adherence without fragile regex parsing.
- **Two-Stage Circuit Breakers:** Halts execution immediately—returning structured diagnostic telemetry—if the router flags a non-document query (`needs_retrieval: false`) or if zero chunks pass relevance grading (`kept_chunks == []`), preventing wasted `120B` reasoning tokens and forced hallucinations.
- **A/B Execution Modes:** Switch live between three pipeline topologies to benchmark latency, token burn, and retrieval precision:

| Mode                 | Stage 1 (Router) | Stage 3 (Grader) | Stage 4 (Synthesizer) | Purpose                                                                       |
| :------------------- | :--------------- | :--------------- | :-------------------- | :---------------------------------------------------------------------------- |
| **Hybrid (Default)** | `gpt-oss-20b`    | `gpt-oss-20b`    | `gpt-oss-120b`        | Best balance of noise filtering, citation accuracy, and token unit economics. |
| **Fast**             | `gpt-oss-20b`    | `gpt-oss-20b`    | `gpt-oss-20b`         | Ultra-low latency and minimal token consumption.                              |
| **Direct**           | Skipped          | Skipped          | `gpt-oss-120b`        | Baseline naive RAG comparison without query rewriting or relevance filtering. |

- **Per-Turn Telemetry & Audit Drawer:** Tracks stage-by-stage latency (`Route`, `ChromaDB`, `Grade`, `Synthesize`), prompt/completion token counts, optional reasoning traces, and side-by-side logs of **Kept Evidence** vs. **Filtered-Out Noise**.

---

## Quickstart

### 1. Clone & Install Dependencies

```bash
git clone [https://github.com/](https://github.com/)<your-username>/<your-repo-name>.git
cd <your-repo-name>
python -m venv .venv
source .venv/bin/activate  # On Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure Groq API Key

Set your key as an environment variable (or enter it securely via the masked sidebar input at runtime):

```bash
# Linux / macOS
export GROQ_API_KEY="gsk_your_api_key_here"

# Windows PowerShell
$env:GROQ_API_KEY="gsk_your_api_key_here"
```

### 3. Run the Application

```bash
streamlit run app.py
```

1. Open the sidebar, upload one or more `.pdf`, `.txt`, or `.md` files, and click **Index Files**.
2. Select your desired **Execution Mode** and **Synthesizer Reasoning Effort** (`low`, `medium`, `high`).
3. Ask questions in the chat input and inspect the **Pipeline Telemetry & Retrieved Evidence** drawer below each response.

---

## Project Structure

```text
.
├── app.py               # Streamlit UI, ChromaDB ingestion, and 4-stage Groq CRAG pipeline
├── requirements.txt     # Python dependencies
├── .gitignore           # Excludes local ChromaDB persistence and virtual environments
└── README.md            # Architecture documentation and setup guide
```

---

## Tech Stack

- **LLM Inference & Structured Outputs:** Groq API (`openai/gpt-oss-20b`, `openai/gpt-oss-120b`)
- **Vector Database:** ChromaDB (Persistent local HNSW store)
- **Embeddings:** Hugging Face `sentence-transformers` (`all-MiniLM-L6-v2`)
- **Document Parsing:** `pypdf`
- **Frontend & Telemetry UI:** Streamlit
