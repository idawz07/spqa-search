## Goal
Migrate SPQA RAG Search app from Streamlit to FastAPI + React with Komatsu brand styling.

## Constraints & Preferences
- Komatsu brand colors: Yellow (#FFC62C), Blue (#004B87), Dark (#1A1A1A), Gray (#6B6B6B)
- Remote services: Embedding server at `100.81.110.128:6000`, Qdrant at `100.81.110.128:6333`, LLM at `100.81.110.128:8083/8081`
- BGE-M3 on CPU, 1024-dim vectors in `spqa_documents` collection
- App must auto-start on WSL boot

## Progress
### Done
- Removed custom CSS from `app_streamlit.py`
- Created FastAPI backend with endpoints: `GET /api/health`, `GET /api/filters`, `POST /api/search`, `POST /api/rag`
- Ported all search/LLM/embedding logic from Streamlit to FastAPI
- Added CORS middleware and static file serving for React build
- Installed FastAPI, uvicorn, pydantic in venv
- Created React frontend with Vite + TypeScript + axios
- Implemented Komatsu-branded global CSS (header, sidebar, cards, quick queries, RAG answer)
- Built full `App.tsx` with search, filters, expandable results, RAG toggle, health status
- Configured Vite proxy to FastAPI backend
- Backend verified working on port 8001 (8000 occupied)
- React build created and served by FastAPI
- Streamlit killed (was PID 3024376)
- User-level systemd service created at `~/.config/systemd/user/spqa-rag.service`
- User linger enabled for WSL autostart
- First 5 results expanded by default (was 3) — fixed to use actual hit IDs, not indices
- Score badges color-coded: green ≥70%, yellow ≥50%, gray <50%
- Reply preview shown in collapsed result cards
- Reply-only filter fixed: Qdrant `must_not` syntax corrected
- Details button on each result card opens modal with full metadata, question and reply

### In Progress
- (none)

### Blocked
- (none)

## Key Decisions
- FastAPI + React over Streamlit: full UI customization with Komatsu branding
- Vite + React + TypeScript for fast dev experience
- Raw CSS (no Tailwind) for simplicity
- FastAPI serves React static files in production
- Backend on port 8001 due to port 8000 conflict
- User-level systemd service for WSL autostart (no sudo needed)

## Next Steps
- End-to-end test all features (search, filters, RAG)
- Polish any remaining UI issues

## Critical Context
- FastAPI backend running on port 8001 via systemd user service `spqa-rag`
- Service auto-restarts on failure (`Restart=always`)
- Planning files at `/home/wdawal/spqa-rag-app/.planning/2026-05-25-fastapi-react-migration/`
- Quick queries: "part number not available", "OEM part replacement", "SAP master creation", "engine kit model", "machine down urgent", "code 016 correct"

## Relevant Files
- `/home/wdawal/spqa-rag-app/api/main.py`: FastAPI backend with search/LLM/embedding endpoints
- `/home/wdawal/spqa-rag-app/frontend/src/App.tsx`: Main React component with full UI
- `/home/wdawal/spqa-rag-app/frontend/src/index.css`: Komatsu brand styling
- `/home/wdawal/spqa-rag-app/frontend/src/api/client.ts`: Axios API client with types
- `/home/wdawal/spqa-rag-app/frontend/vite.config.ts`: Vite config with API proxy to localhost:8001
- `/home/wdawal/spqa-rag-app/requirements.txt`: Updated with fastapi, uvicorn, pydantic
- `/home/wdawal/.config/systemd/user/spqa-rag.service`: User-level systemd service for autostart
