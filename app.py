import hashlib
import io
import json
import os
import time
from typing import Any

import chromadb
import streamlit as st
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from groq import Groq
from pypdf import PdfReader
from dotenv import load_dotenv

load_dotenv()  # Load .env file for local development (GROQ_API_KEY)

# -----------------------------------------------------------------------------
# Model & Vector Store Constants
# -----------------------------------------------------------------------------
MODEL_FAST = "openai/gpt-oss-20b"
MODEL_STRONG = "openai/gpt-oss-120b"
EMBED_MODEL = "all-MiniLM-L6-v2"
CHROMA_DIR = "./chroma_rag_db"
COLLECTION_NAME = "local_rag_docs"

# Strict JSON Schemas (all fields required + additionalProperties: False)
ROUTE_SCHEMA = {
    "name": "query_router",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "needs_retrieval": {"type": "boolean"},
            "search_queries": {"type": "array", "items": {"type": "string"}},
            "rationale": {"type": "string"},
        },
        "required": ["needs_retrieval", "search_queries", "rationale"],
        "additionalProperties": False,
    },
}

GRADE_SCHEMA = {
    "name": "chunk_grader",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "evaluations": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "chunk_id": {"type": "string"},
                        "relevant": {"type": "boolean"},
                        "reason": {"type": "string"},
                    },
                    "required": ["chunk_id", "relevant", "reason"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["evaluations"],
        "additionalProperties": False,
    },
}

SYNTHESIS_SCHEMA = {
    "name": "grounded_synthesis",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "supported_by_context": {"type": "boolean"},
            "answer": {"type": "string"},
            "citations": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "chunk_id": {"type": "string"},
                        "source": {"type": "string"},
                        "page": {"type": "string"},
                        "quote": {"type": "string"},
                    },
                    "required": ["chunk_id", "source", "page", "quote"],
                    "additionalProperties": False,
                },
            },
            "self_check_questions": {"type": "array", "items": {"type": "string"}},
        },
        "required": [
            "supported_by_context",
            "answer",
            "citations",
            "self_check_questions",
        ],
        "additionalProperties": False,
    },
}


# -----------------------------------------------------------------------------
# Local Embeddings & ChromaDB Store
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading local SentenceTransformer model...")
def get_embedding_fn() -> SentenceTransformerEmbeddingFunction:
    return SentenceTransformerEmbeddingFunction(
        model_name=EMBED_MODEL,
        device="cpu",
        normalize_embeddings=True,
    )


@st.cache_resource
def get_chroma_client() -> chromadb.PersistentClient:
    return chromadb.PersistentClient(path=CHROMA_DIR)


def get_collection():
    return get_chroma_client().get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=get_embedding_fn(),
        metadata={"hnsw:space": "cosine"},
    )


# -----------------------------------------------------------------------------
# Document Chunking & Ingestion
# -----------------------------------------------------------------------------
def split_text(text: str, chunk_size: int = 900, overlap: int = 150) -> list[str]:
    clean = " ".join(text.split())
    if not clean:
        return []
    chunks = []
    start = 0
    while start < len(clean):
        end = min(start + chunk_size, len(clean))
        chunks.append(clean[start:end])
        if end == len(clean):
            break
        start = max(0, end - overlap)
    return chunks


def ingest_files(uploaded_files: list[Any], chunk_size: int, overlap: int) -> int:
    collection = get_collection()
    docs, metas, ids = [], [], []
    seen_ids: set[str] = set()

    for uf in uploaded_files:
        raw = uf.getvalue()
        ext = os.path.splitext(uf.name)[1].lower()
        pages: list[tuple[str, str]] = []

        if ext == ".pdf":
            reader = PdfReader(io.BytesIO(raw))
            for idx, page in enumerate(reader.pages, start=1):
                pages.append((str(idx), page.extract_text() or ""))
        else:
            pages.append(("1", raw.decode("utf-8", errors="ignore")))

        for page_num, text in pages:
            for c_idx, chunk in enumerate(split_text(text, chunk_size, overlap)):
                digest = hashlib.md5(
                    f"{uf.name}:{page_num}:{c_idx}:{chunk}".encode("utf-8")
                ).hexdigest()[:10]
                chunk_id = f"C-{digest}"
                if chunk_id in seen_ids:
                    continue
                seen_ids.add(chunk_id)
                ids.append(chunk_id)
                docs.append(chunk)
                metas.append({"source": uf.name, "page": page_num})

    if docs:
        collection.upsert(ids=ids, documents=docs, metadatas=metas)
    return len(docs)


# -----------------------------------------------------------------------------
# Groq Structured Output Wrapper
# -----------------------------------------------------------------------------
def call_groq_json(
    client: Groq,
    model: str,
    system_prompt: str,
    user_prompt: str,
    json_schema: dict[str, Any],
    reasoning_effort: str = "low",
    max_completion_tokens: int = 2048,
    include_reasoning: bool = False,
) -> tuple[dict[str, Any], str | None, dict[str, int], float]:
    t0 = time.perf_counter()
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.6,
        reasoning_effort=reasoning_effort,
        include_reasoning=include_reasoning,
        max_completion_tokens=max_completion_tokens,
        stream=False,
        response_format={"type": "json_schema", "json_schema": json_schema},
    )
    elapsed = time.perf_counter() - t0
    msg = resp.choices[0].message
    if not msg.content:
        raise ValueError(
            f"{model} exhausted max_completion_tokens ({max_completion_tokens}) "
            "before producing JSON output. Reduce reasoning_effort or raise token budget."
        )
    usage = {
        "prompt": getattr(resp.usage, "prompt_tokens", 0),
        "completion": getattr(resp.usage, "completion_tokens", 0),
    }
    return json.loads(msg.content), getattr(msg, "reasoning", None), usage, elapsed


# -----------------------------------------------------------------------------
# 3-Stage Hybrid RAG Pipeline
# -----------------------------------------------------------------------------
def route_query(client: Groq, question: str) -> tuple[dict, dict, float]:
    system_prompt = (
        "You are a fast RAG query router. Set needs_retrieval=true for any "
        "question seeking facts, concepts, or details from uploaded documents "
        "(false only for casual greetings). Generate 1 to 3 concise, keyword-rich "
        "search queries optimized for dense vector search."
    )
    data, _, usage, dt = call_groq_json(
        client=client,
        model=MODEL_FAST,
        system_prompt=system_prompt,
        user_prompt=f"User question: {question}",
        json_schema=ROUTE_SCHEMA,
        reasoning_effort="low",
        max_completion_tokens=1024,
        include_reasoning=True,
    )
    return data, usage, dt


def retrieve_candidates(queries: list[str], top_k: int) -> list[dict[str, Any]]:
    collection = get_collection()
    total = collection.count()
    if total == 0:
        return []

    results = collection.query(
        query_texts=queries,
        n_results=min(top_k, total),
        include=["documents", "metadatas", "distances"],
    )

    best_by_id: dict[str, dict[str, Any]] = {}
    for q_idx in range(len(queries)):
        for cid, doc, meta, dist in zip(
            results["ids"][q_idx],
            results["documents"][q_idx],
            results["metadatas"][q_idx],
            results["distances"][q_idx],
        ):
            if cid not in best_by_id or dist < best_by_id[cid]["distance"]:
                best_by_id[cid] = {
                    "chunk_id": cid,
                    "text": doc,
                    "source": meta.get("source", "unknown"),
                    "page": str(meta.get("page", "?")),
                    "distance": round(float(dist), 4),
                }

    return sorted(best_by_id.values(), key=lambda x: x["distance"])[: top_k * 2]


def grade_chunks(
    client: Groq, question: str, candidates: list[dict[str, Any]]
) -> tuple[list[dict], list[dict], dict, float]:
    formatted = "\n\n".join(
        f"[{c['chunk_id']} | {c['source']} p.{c['page']}]\n{c['text']}"
        for c in candidates
    )
    system_prompt = (
        "You are a strict RAG relevance grader. Evaluate every chunk and mark "
        "relevant=true ONLY if it provides facts, definitions, formulas, or "
        "direct evidence needed to answer the question."
    )
    data, _, usage, dt = call_groq_json(
        client=client,
        model=MODEL_FAST,
        system_prompt=system_prompt,
        user_prompt=f"Question: {question}\n\nCandidate Chunks:\n{formatted}",
        json_schema=GRADE_SCHEMA,
        reasoning_effort="low",
        max_completion_tokens=1536,
        include_reasoning=True,
    )

    grades = {e["chunk_id"]: e for e in data["evaluations"]}
    kept, dropped = [], []
    for c in candidates:
        ev = grades.get(c["chunk_id"], {"relevant": False, "reason": "Not scored"})
        item = {**c, "grade_reason": ev["reason"]}
        (kept if ev["relevant"] else dropped).append(item)
    return kept, dropped, usage, dt


def synthesize_answer(
    client: Groq,
    model: str,
    question: str,
    evidence: list[dict[str, Any]],
    reasoning_effort: str,
    show_reasoning: bool,
) -> tuple[dict, str | None, dict, float]:
    context_block = "\n\n".join(
        f"CHUNK_ID: {c['chunk_id']}\nSOURCE: {c['source']}\nPAGE: {c['page']}\nTEXT: {c['text']}"
        for c in evidence
    )
    system_prompt = (
        "You are a grounded research synthesizer. Answer strictly from the "
        "provided evidence chunks and cite claims inline as [CHUNK_ID]. "
        "If the context is insufficient, set supported_by_context=false and "
        "state what is missing without inventing facts. Provide short verbatim "
        "quotes in citations and 2 self-check recall questions based only on the evidence."
    )
    return call_groq_json(
        client=client,
        model=model,
        system_prompt=system_prompt,
        user_prompt=f"Question: {question}\n\nEvidence:\n{context_block}",
        json_schema=SYNTHESIS_SCHEMA,
        reasoning_effort=reasoning_effort,
        max_completion_tokens=4096,
        include_reasoning=show_reasoning,
    )


def render_assistant_payload(payload: dict[str, Any]) -> None:
    if payload.get("notice"):
        st.warning(payload["notice"])
    elif payload.get("result"):
        res = payload["result"]
        if res["supported_by_context"]:
            st.success("Grounded in uploaded documents")
        else:
            st.warning("Partial or insufficient support in uploaded documents")

        st.markdown(res["answer"])

        if res["citations"]:
            st.markdown("**Citations**")
            for cit in res["citations"]:
                st.markdown(
                    f"- **[{cit['chunk_id']}]** `{cit['source']}` (p. {cit['page']}): *\"{cit['quote']}\"*"
                )

        if res["self_check_questions"]:
            with st.expander("Self-Check Recall Questions"):
                for q in res["self_check_questions"]:
                    st.markdown(f"- {q}")

    if payload.get("reasoning_trace"):
        with st.expander("Synthesizer Reasoning Trace"):
            st.write(payload["reasoning_trace"])

    if payload.get("telemetry"):
        tel = payload["telemetry"]
        with st.expander("Pipeline Telemetry & Retrieved Evidence"):
            st.write(f"**Rewritten Queries:** `{tel['queries']}`")
            st.write(f"**Router Rationale:** {tel['rationale']}")
            cols = st.columns(len(tel["timings"]) + 1)
            for idx, (label, sec) in enumerate(tel["timings"].items()):
                cols[idx].metric(label, f"{sec:.2f}s")
            cols[-1].metric("Tokens (In/Out)", f"{tel['prompt_tok']}/{tel['comp_tok']}")

            if tel["kept"]:
                st.markdown(f"#### Kept Evidence ({len(tel['kept'])})")
                for c in tel["kept"]:
                    st.markdown(
                        f"**[{c['chunk_id']}] {c['source']} p.{c['page']}** "
                        f"(dist: `{c['distance']}`) — {c.get('grade_reason', 'Direct pass')}"
                    )
                    st.caption(c["text"])

            if tel["dropped"]:
                st.markdown(f"#### Filtered-Out Noise ({len(tel['dropped'])})")
                for c in tel["dropped"]:
                    st.markdown(
                        f"~~[{c['chunk_id']}] {c['source']} p.{c['page']}~~ "
                        f"(dist: `{c['distance']}`) — *{c['grade_reason']}*"
                    )
                    st.caption(c["text"])


# -----------------------------------------------------------------------------
# Streamlit Interface
# -----------------------------------------------------------------------------
st.set_page_config(page_title="Hybrid Two-Stage RAG Implementation", layout="wide")
st.title("Hybrid Two-Stage RAG Implementation")
st.caption(
    "Local SentenceTransformers + ChromaDB | `gpt-oss-20b` Routing & Grading → `gpt-oss-120b` Citation Synthesis"
)

if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    st.header("1. Groq & Pipeline Settings")
    api_key = st.text_input(
        "Groq API Key(Leave blank to use env var)",
        # value=os.getenv("GROQ_API_KEY", ""),
        value = os.environ.get("GROQ_API_KEY"),
        type="password",

    )
    st.markdown(
        """
        <style>
        div[data-testid="stTextInput"] button {
            display: none !important;
        }
        </style>
        """,
        unsafe_allow_html=True
    )
    pipeline_mode = st.radio(
        "Execution Mode",
        [
            "Hybrid (20B Route/Grade → 120B Synthesize)",
            "Fast (20B Only)",
            "Direct (120B Only, Skip Grading)",
        ],
    )
    synth_effort = st.select_slider(
        "Synthesizer Reasoning Effort",
        options=["low", "medium", "high"],
        value="low",
    )
    show_reasoning = st.checkbox("Include Reasoning Trace", value=False)
    top_k = st.slider("Top-K Chunks per Query", 2, 8, 4)

    st.divider()
    st.header("2. Knowledge Base (ChromaDB)")
    uploaded = st.file_uploader(
        "Upload PDF, TXT, or Markdown",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )
    col_a, col_b = st.columns(2)
    chunk_size = col_a.number_input("Chunk chars", 300, 2000, 900, step=100)
    overlap = col_b.number_input("Overlap", 0, 400, 150, step=50)

    if st.button("Index Files", type="primary", use_container_width=True):
        if not uploaded:
            st.warning("Upload at least one file first.")
        else:
            with st.spinner("Chunking and embedding locally..."):
                count = ingest_files(uploaded, int(chunk_size), int(overlap))
            st.success(f"Indexed {count} chunks into ChromaDB.")

    collection = get_collection()
    st.metric("Indexed Chunks", collection.count())

    if st.button("Clear Vector Store", use_container_width=True):
        get_chroma_client().delete_collection(COLLECTION_NAME)
        st.session_state.history = []
        st.rerun()

# Render prior chat turns
for entry in st.session_state.history:
    with st.chat_message(entry["role"]):
        if entry["role"] == "user":
            st.write(entry["content"])
        else:
            render_assistant_payload(entry["payload"])

# Handle new query
question = st.chat_input("Ask a question grounded in your uploaded documents...")

# if not api_key:
#     api_key = os.environ.get("GROQ_API_KEY") # Hardcoded fallback for local dev; remove in production

if question:
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    if collection.count() == 0:
        st.warning("ChromaDB is empty. Upload and index documents first.")
        st.stop()

    groq_client = Groq(api_key=api_key)

    with st.chat_message("assistant"):
        try:
            timings: dict[str, float] = {}
            prompt_tok, comp_tok = 0, 0

            # Stage 1: Query Routing & Rewriting (gpt-oss-20b)
            if pipeline_mode.startswith("Direct"):
                route_info = {
                    "needs_retrieval": True,
                    "search_queries": [question],
                    "rationale": "Direct mode skipped query rewriting.",
                }
            else:
                with st.status("Routing & rewriting query with gpt-oss-20b..."):
                    route_info, u1, dt1 = route_query(groq_client, question)
                    timings["Route (20B)"] = dt1
                    prompt_tok += u1["prompt"]
                    comp_tok += u1["completion"]

            search_queries = route_info["search_queries"] or [question]

            if not route_info["needs_retrieval"]:
                payload = {
                    "notice": "Router marked this as a non-document query. Ask something specific to your uploaded files.",
                    "telemetry": {
                        "queries": search_queries,
                        "rationale": route_info["rationale"],
                        "timings": timings,
                        "prompt_tok": prompt_tok,
                        "comp_tok": comp_tok,
                        "kept": [],
                        "dropped": [],
                    },
                }
                render_assistant_payload(payload)
                st.session_state.history.append({"role": "assistant", "payload": payload})
                st.stop()

            # Stage 2: Local Vector Retrieval (ChromaDB)
            t_ret = time.perf_counter()
            candidates = retrieve_candidates(search_queries, top_k=top_k)
            timings["ChromaDB"] = time.perf_counter() - t_ret

            # Stage 3: Batched Chunk Relevance Grading (gpt-oss-20b)
            if pipeline_mode.startswith("Direct"):
                kept_chunks, dropped_chunks = candidates, []
            else:
                with st.status(
                    f"Grading {len(candidates)} candidate chunks with gpt-oss-20b..."
                ):
                    kept_chunks, dropped_chunks, u2, dt2 = grade_chunks(
                        groq_client, question, candidates
                    )
                    timings["Grade (20B)"] = dt2
                    prompt_tok += u2["prompt"]
                    comp_tok += u2["completion"]

            if not kept_chunks:
                payload = {
                    "notice": "No retrieved chunks passed relevance grading. The answer does not appear in your uploaded documents.",
                    "telemetry": {
                        "queries": search_queries,
                        "rationale": route_info["rationale"],
                        "timings": timings,
                        "prompt_tok": prompt_tok,
                        "comp_tok": comp_tok,
                        "kept": [],
                        "dropped": dropped_chunks,
                    },
                }
                render_assistant_payload(payload)
                st.session_state.history.append({"role": "assistant", "payload": payload})
                st.stop()

            # Stage 4: Citation-Backed Synthesis (gpt-oss-120b or 20b)
            synth_model = MODEL_FAST if pipeline_mode.startswith("Fast") else MODEL_STRONG
            # 
            with st.status(f"Synthesizing cited answer with {synth_model}..."):
                result, reasoning_trace, u3, dt3 = synthesize_answer(
                    client=groq_client,
                    model=synth_model,
                    question=question,
                    evidence=kept_chunks,
                    reasoning_effort=synth_effort,
                    show_reasoning=show_reasoning,
                )
                label = "Synthesize (20B)" if synth_model == MODEL_FAST else "Synthesize (120B)"
                timings[label] = dt3
                prompt_tok += u3["prompt"]
                comp_tok += u3["completion"]

            payload = {
                "result": result,
                "reasoning_trace": reasoning_trace,
                "telemetry": {
                    "queries": search_queries,
                    "rationale": route_info["rationale"],
                    "timings": timings,
                    "prompt_tok": prompt_tok,
                    "comp_tok": comp_tok,
                    "kept": kept_chunks,
                    "dropped": dropped_chunks,
                },
            }
            render_assistant_payload(payload)
            st.session_state.history.append({"role": "assistant", "payload": payload})

        except Exception as exc:
            st.error(f"Pipeline error: {exc}")