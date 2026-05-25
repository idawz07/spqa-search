# Task Plan: Migrate Streamlit to FastAPI + React

## Goal
Replace Streamlit UI with a FastAPI backend + React frontend featuring Komatsu brand styling.

## Context
- Current: Streamlit app (`app_streamlit.py`) with semantic search over Qdrant
- Services: Embedding server (100.81.110.128:6000), Qdrant (100.81.110.128:6333), LLM (100.81.110.128:8083/8081)
- Komatsu brand colors: Yellow (#FFC62C), Blue (#004B87), Dark (#1A1A1A), Gray (#6B6B6B)

## Phases

### Phase 1: FastAPI Backend [COMPLETE]
- [x] Create `api/main.py` with FastAPI app
- [x] Port all search/LLM/embedding logic from `app_streamlit.py`
- [x] Add CORS middleware for React frontend
- [x] API endpoints:
  - `GET /api/health` - service health status
  - `GET /api/filters` - distinct filter options
  - `POST /api/search` - semantic search
  - `POST /api/rag` - LLM-powered answer generation
- [x] Add `uvicorn` to requirements
- [x] Test endpoints with curl

### Phase 2: React Frontend Setup [COMPLETE]
- [x] Create `frontend/` with Vite + React + TypeScript
- [x] Install dependencies: axios
- [x] Configure API proxy to FastAPI backend
- [x] Set up project structure

### Phase 3: Komatsu Branding & Layout [COMPLETE]
- [x] Global CSS with Komatsu brand colors
- [x] Header with Komatsu-style branding bar
- [x] Sidebar component with filters
- [x] Main content area layout

### Phase 4: Search UI Components [COMPLETE]
- [x] Search bar with placeholder text
- [x] Filter sidebar (Model, Urgency, Plant, Request Type, Reply Only)
- [x] Results list with expandable cards
- [x] Quick queries section (default view)
- [x] Loading states and error handling

### Phase 5: RAG Integration [COMPLETE]
- [x] LLM toggle in sidebar
- [x] Generated answer display component

### Phase 6: Testing & Deployment [COMPLETE]
- [x] End-to-end testing
- [x] Build React frontend
- [x] Configure FastAPI to serve React build
- [x] Kill Streamlit, start FastAPI
- [x] Verify all features work

## Decisions
- React + Vite for fast dev experience
- TypeScript for type safety
- Raw CSS (no Tailwind) for simplicity
- FastAPI serves React static files in production

## Errors Encountered
| Error | Attempt | Resolution |
|-------|---------|------------|
| Port 8000 in use | Tried fuser -k, lsof | Used port 8001 instead |
| Port 5173-5178 in use | Vite auto-increment | Started on 5179 |
