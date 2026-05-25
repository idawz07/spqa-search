"""SPQA RAG Search - FastAPI Backend."""

import os
from contextlib import asynccontextmanager
from typing import Optional

import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

EMBED_URL = os.environ.get("EMBED_URL", "http://localhost:6000/embed")
QDRANT_URL = os.environ.get("QDRANT_URL", "http://localhost:6333")
LLM_HOST = os.environ.get("LLM_HOST", "localhost")
LLM_PORTS = [int(p) for p in os.environ.get("LLM_PORTS", "8083,8081").split(",")]
COLLECTION = os.environ.get("QDRANT_COLLECTION", "spqa_documents")
LLM_URL = ""


def resolve_llm_url() -> str:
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


@asynccontextmanager
async def lifespan(app: FastAPI):
    global LLM_URL
    LLM_URL = resolve_llm_url()
    yield


app = FastAPI(title="SPQA RAG Search", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Request/Response Models ---

class SearchRequest(BaseModel):
    query: str
    top_k: int = 15
    filters: Optional[dict] = None


class RAGRequest(BaseModel):
    query: str
    context: str


class FilterOption(BaseModel):
    models: list[str]
    urgencies: list[str]
    plants: list[str]
    types: list[str]


class HealthStatus(BaseModel):
    embedding: str
    qdrant: str
    llm: str
    llm_url: str


# --- Helper Functions ---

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


# --- API Endpoints ---

@app.get("/api/health", response_model=HealthStatus)
def health():
    embedding_status = "unreachable"
    try:
        health = requests.get(EMBED_URL.replace("/embed", "/health"), timeout=5).json()
        embedding_status = health.get("model", "OK")
    except Exception:
        pass

    qdrant_status = "unreachable"
    try:
        coll_info = requests.get(f"{QDRANT_URL}/collections/{COLLECTION}", timeout=5).json()
        count = coll_info.get("result", {}).get("points_count", "?")
        qdrant_status = f"{count} points"
    except Exception:
        pass

    llm_status = "unreachable"
    try:
        requests.get(LLM_URL, timeout=3)
        llm_status = "OK"
    except Exception:
        pass

    return HealthStatus(
        embedding=embedding_status,
        qdrant=qdrant_status,
        llm=llm_status,
        llm_url=LLM_URL,
    )


@app.get("/api/filters", response_model=FilterOption)
def get_filter_options():
    try:
        results = search_qdrant("", top_k=500)
        models = sorted(set(hit["payload"]["full_model"] for hit in results if hit["payload"].get("full_model")))
        urgencies = sorted(set(hit["payload"]["urgency"] for hit in results if hit["payload"].get("urgency")))
        plants = sorted(set(hit["payload"]["plant"] for hit in results if hit["payload"].get("plant")))
        types = sorted(set(hit["payload"]["request_type"] for hit in results if hit["payload"].get("request_type")))
        return FilterOption(models=models, urgencies=urgencies, plants=plants, types=types)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/search")
def search(req: SearchRequest):
    try:
        filter_list = None
        if req.filters:
            filter_list = []
            if req.filters.get("model") and req.filters["model"] != "(All)":
                filter_list.append({"key": "full_model", "match": {"value": req.filters["model"]}})
            if req.filters.get("urgency") and req.filters["urgency"] != "(All)":
                filter_list.append({"key": "urgency", "match": {"value": req.filters["urgency"]}})
            if req.filters.get("plant") and req.filters["plant"] != "(All)":
                filter_list.append({"key": "plant", "match": {"value": req.filters["plant"]}})
            if req.filters.get("request_type") and req.filters["request_type"] != "(All)":
                filter_list.append({"key": "request_type", "match": {"value": req.filters["request_type"]}})
            if req.filters.get("reply_only"):
                filter_list.append({"must_not": [{"key": "reply", "match": {"value": ""}}]})

        results = search_qdrant(req.query, top_k=req.top_k, filters=filter_list if filter_list else None)
        return {"results": results, "count": len(results)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/rag")
def rag(req: RAGRequest):
    try:
        answer = ask_llm(req.context, req.query)
        return {"answer": answer}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# --- Serve React Frontend (if built) ---
frontend_dist = os.path.join(os.path.dirname(os.path.dirname(__file__)), "frontend", "dist")
if os.path.isdir(frontend_dist):
    app.mount("/", StaticFiles(directory=frontend_dist, html=True), name="frontend")
