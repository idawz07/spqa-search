"""SPQA RAG Search - Streamlit UI with Qdrant + remote embedding server + LLM."""

import os
import requests
import streamlit as st
from datetime import datetime

EMBED_URL = os.environ.get("EMBED_URL", "http://localhost:6000/embed")
QDRANT_URL = os.environ.get("QDRANT_URL", "http://localhost:6333")
LLM_HOST = os.environ.get("LLM_HOST", "localhost")
LLM_PORTS = [int(p) for p in os.environ.get("LLM_PORTS", "8083,8081").split(",")]
COLLECTION = os.environ.get("QDRANT_COLLECTION", "spqa_documents")


def _resolve_llm_url() -> str:
    """Auto-detect which LLM port is responding."""
    for port in LLM_PORTS:
        url = f"http://{LLM_HOST}:{port}"
        try:
            r = requests.get(url, timeout=3)
            if r.status_code < 500:
                return url
        except Exception:
            continue
    return f"http://{LLM_HOST}:{LLM_PORTS[0]}"


LLM_URL = _resolve_llm_url()


def get_embedding(text: str) -> list[float]:
    r = requests.post(EMBED_URL, json={"texts": [text], "normalize": True}, timeout=30)
    r.raise_for_status()
    return r.json()["embeddings"][0]


def search_qdrant(query: str, top_k: int = 15, filters: list[dict] | None = None) -> list[dict]:
    vector = get_embedding(query)
    body = {"vector": vector, "limit": top_k, "with_payload": True}
    if filters:
        body["filter"] = {"must": filters}
    r = requests.post(f"{QDRANT_URL}/collections/{COLLECTION}/points/search", json=body, timeout=30)
    r.raise_for_status()
    return r.json()["result"]


def ask_llm(context: str, question: str) -> str:
    prompt = (
        "You are a technical support assistant for Komatsu SPQA (Service Part Quality Assurance). "
        "Answer the question based only on the provided context. If the context doesn't contain "
        "enough information, say so. Cite Report IDs when referencing specific records.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
    )
    r = requests.post(LLM_URL, json={"prompt": prompt, "stream": False}, timeout=120)
    r.raise_for_status()
    data = r.json()
    return data.get("response") or data.get("choices", [{}])[0].get("message", {}).get("content", str(data))


@st.cache_data(ttl=300)
def get_filter_options():
    """Fetch distinct values for filter fields from Qdrant."""
    try:
        r = requests.post(
            f"{QDRANT_URL}/collections/{COLLECTION}/points/count",
            json={"filter": {"should": [{"key": "full_model", "match": {"value": ""}}]}},
            timeout=10,
        )
        # Get models via a large search with payload
        results = search_qdrant("", top_k=500)
        models = sorted(set(hit["payload"]["full_model"] for hit in results if hit["payload"].get("full_model")))
        urgencies = sorted(set(hit["payload"]["urgency"] for hit in results if hit["payload"].get("urgency")))
        plants = sorted(set(hit["payload"]["plant"] for hit in results if hit["payload"].get("plant")))
        types = sorted(set(hit["payload"]["request_type"] for hit in results if hit["payload"].get("request_type")))
        return models, urgencies, plants, types
    except Exception:
        return [], [], [], []


def build_filters(model, urgency, plant, req_type, reply_only):
    filters = []
    if model and model != "(All)":
        filters.append({"key": "full_model", "match": {"value": model}})
    if urgency and urgency != "(All)":
        filters.append({"key": "urgency", "match": {"value": urgency}})
    if plant and plant != "(All)":
        filters.append({"key": "plant", "match": {"value": plant}})
    if req_type and req_type != "(All)":
        filters.append({"key": "request_type", "match": {"value": req_type}})
    if reply_only:
        filters.append({"key": "reply", "match": {"value": ""}, "must_not": True})
    return filters


st.set_page_config(page_title="SPQA RAG Search", layout="wide")

st.title("SPQA Technical Document Search")
st.caption("Semantic search over 100,000+ Service Part Quality Assurance records")

# Sidebar
with st.sidebar:
    st.header("Filters")
    models, urgencies, plants, types = get_filter_options()

    sel_model = st.selectbox("Model", ["(All)"] + models)
    sel_urgency = st.selectbox("Urgency", ["(All)"] + urgencies)
    sel_plant = st.selectbox("Plant", ["(All)"] + plants)
    sel_type = st.selectbox("Request Type", ["(All)"] + types)
    reply_only = st.checkbox("Only with reply", value=True)
    top_k = st.slider("Results", min_value=5, max_value=50, value=15)

    st.divider()
    use_llm = st.checkbox("RAG: Generate answer with LLM", value=False)

    st.divider()
    try:
        health = requests.get(EMBED_URL.replace("/embed", "/health"), timeout=5).json()
        st.success(f"Embedding: {health.get('model', 'OK')}")
    except Exception:
        st.error("Embedding server unreachable")

    try:
        coll_info = requests.get(f"{QDRANT_URL}/collections/{COLLECTION}", timeout=5).json()
        count = coll_info.get("result", {}).get("points_count", "?")
        st.success(f"Qdrant: {count} points")
    except Exception:
        st.error("Qdrant unreachable")

    try:
        requests.get(LLM_URL, timeout=3)
        st.success(f"LLM: {LLM_URL}")
    except Exception:
        st.error("LLM unreachable")

# Search bar
query = st.text_input("", placeholder="Describe the issue, part number, model, or question...", key="search_query")

if query:
    filters = build_filters(sel_model, sel_urgency, sel_plant, sel_type, reply_only)

    with st.spinner("Searching..."):
        results = search_qdrant(query, top_k=top_k, filters=filters if filters else None)

    st.write(f"**{len(results)}** results found")

    # RAG answer
    if use_llm and results:
        with st.spinner("Generating answer..."):
            context_parts = []
            for hit in results[:10]:
                p = hit["payload"]
                part = f"[Report {p.get('report_id', '?')}] Model: {p.get('full_model', '?')}\n"
                if p.get("question"):
                    part += f"Q: {p['question']}\n"
                if p.get("reply"):
                    part += f"A: {p['reply']}\n"
                context_parts.append(part)
            context = "\n---\n".join(context_parts)
            try:
                answer = ask_llm(context, query)
                with st.expander("Generated Answer", expanded=True):
                    st.markdown(answer)
            except Exception as e:
                st.error(f"LLM error: {e}")

    # Results
    for i, hit in enumerate(results, 1):
        score = hit.get("score", 0)
        p = hit["payload"]
        expanded = i <= 3
        with st.expander(
            f"**{p.get('report_id', '?')}**  "
            f"Model: {p.get('full_model', '-')}  "
            f"Score: {score:.4f}",
            expanded=expanded,
        ):
            c1, c2 = st.columns(2)
            with c1:
                st.write(f"**Serial:** {p.get('serial_number', '-')}")
                st.write(f"**Type:** {p.get('request_type', '-')}")
                st.write(f"**Urgency:** {p.get('urgency', '-')}")
                st.write(f"**Plant:** {p.get('plant', '-')}")
                st.write(f"**Status:** {p.get('status', '-')}")
            with c2:
                if p.get("question"):
                    st.markdown("**Question:**")
                    st.text(p["question"][:500])
                if p.get("reply"):
                    st.markdown("**Reply:**")
                    st.text(p["reply"][:500])

else:
    st.markdown("""
    ### Quick Queries
    """)
    quick = [
        "part number not available",
        "OEM part replacement",
        "SAP master creation",
        "engine kit model",
        "machine down urgent",
        "code 016 correct",
    ]
    cols = st.columns(3)
    for i, q in enumerate(quick):
        if cols[i % 3].button(f":mag: {q}", key=f"quick_{i}"):
            st.session_state.search_query = q
            st.rerun()

st.divider()
st.caption(f"BGE-M3 (1024-dim) | Qdrant | Last updated: {datetime.now():%Y-%m-%d}")
