import { useState, useEffect, useCallback } from 'react';
import {
  getHealth,
  getFilterOptions,
  search,
  rag,
  type HealthStatus,
  type FilterOptions,
  type SearchResult,
  type SearchFilters,
} from './api/client';
import './index.css';

const QUICK_QUERIES = [
  'part number not available',
  'OEM part replacement',
  'SAP master creation',
  'engine kit model',
  'machine down urgent',
  'code 016 correct',
];

function App() {
  const [query, setQuery] = useState('');
  const [results, setResults] = useState<SearchResult[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [expanded, setExpanded] = useState<Set<number>>(new Set());
  const [selectedHit, setSelectedHit] = useState<SearchResult | null>(null);
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [filters, setFilters] = useState<FilterOptions>({
    models: [],
    urgencies: [],
    plants: [],
    types: [],
  });
  const [filterValues, setFilterValues] = useState({
    model: '(All)',
    urgency: '(All)',
    plant: '(All)',
    request_type: '(All)',
    reply_only: true,
  });
  const [topK, setTopK] = useState(15);
  const [useRag, setUseRag] = useState(false);
  const [ragAnswer, setRagAnswer] = useState('');
  const [ragLoading, setRagLoading] = useState(false);

  useEffect(() => {
    const loadInitial = async () => {
      try {
        const [healthData, filterData] = await Promise.all([
          getHealth(),
          getFilterOptions(),
        ]);
        setHealth(healthData);
        setFilters(filterData);
      } catch (err) {
        console.error('Failed to load initial data:', err);
      }
    };
    loadInitial();
  }, []);

  const handleSearch = useCallback(async (searchQuery: string) => {
    if (!searchQuery.trim()) return;

    setLoading(true);
    setError(null);
    setRagAnswer('');
    try {
      const searchFilters: SearchFilters = {
        model: filterValues.model,
        urgency: filterValues.urgency,
        plant: filterValues.plant,
        request_type: filterValues.request_type,
        reply_only: filterValues.reply_only,
      };

      const res = await search(searchQuery, topK, searchFilters);
      setResults(res.results);
      setExpanded(new Set(res.results.slice(0, 5).map((h) => h.id)));

      if (useRag && res.results.length > 0) {
        setRagLoading(true);
        const contextParts = res.results.slice(0, 10).map((hit) => {
          const p = hit.payload;
          let part = `[Report ${p.report_id}] Model: ${p.full_model}\n`;
          if (p.question) part += `Q: ${p.question}\n`;
          if (p.reply) part += `A: ${p.reply}\n`;
          return part;
        });
        const context = contextParts.join('\n---\n');

        try {
          const ragRes = await rag(searchQuery, context);
          setRagAnswer(ragRes.answer);
        } catch (err) {
          console.error('RAG error:', err);
        } finally {
          setRagLoading(false);
        }
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Search failed');
    } finally {
      setLoading(false);
    }
  }, [filterValues, topK, useRag]);

  const toggleExpand = (id: number) => {
    setExpanded((prev) => {
      const next = new Set(prev);
      if (next.has(id)) {
        next.delete(id);
      } else {
        next.add(id);
      }
      return next;
    });
  };

  const handleQuickQuery = (q: string) => {
    setQuery(q);
    handleSearch(q);
  };

  return (
    <>
      <header className="header">
        <div className="header-brand">
          <div className="header-logo">K</div>
          <div>
            <div className="header-title">SPQA Technical Document Search</div>
            <div className="header-subtitle">
              Semantic search over 100,000+ Service Part Quality Assurance records
            </div>
          </div>
        </div>
        {health && (
          <div className="header-status">
            <div className="status-item">
              <span className={`status-dot ${health.embedding === 'unreachable' ? 'error' : ''}`} />
              Embedding
            </div>
            <div className="status-item">
              <span className={`status-dot ${health.qdrant === 'unreachable' ? 'error' : ''}`} />
              Qdrant
            </div>
            <div className="status-item">
              <span className={`status-dot ${health.llm === 'unreachable' ? 'error' : ''}`} />
              LLM
            </div>
          </div>
        )}
      </header>

      <div className="layout">
        <aside className="sidebar">
          <div className="sidebar-section">
            <div className="sidebar-title">Filters</div>

            <div className="filter-group">
              <label className="filter-label">Model</label>
              <select
                className="filter-select"
                value={filterValues.model}
                onChange={(e) => setFilterValues({ ...filterValues, model: e.target.value })}
              >
                <option value="(All)">(All)</option>
                {filters.models.map((m) => (
                  <option key={m} value={m}>{m}</option>
                ))}
              </select>
            </div>

            <div className="filter-group">
              <label className="filter-label">Urgency</label>
              <select
                className="filter-select"
                value={filterValues.urgency}
                onChange={(e) => setFilterValues({ ...filterValues, urgency: e.target.value })}
              >
                <option value="(All)">(All)</option>
                {filters.urgencies.map((u) => (
                  <option key={u} value={u}>{u}</option>
                ))}
              </select>
            </div>

            <div className="filter-group">
              <label className="filter-label">Plant</label>
              <select
                className="filter-select"
                value={filterValues.plant}
                onChange={(e) => setFilterValues({ ...filterValues, plant: e.target.value })}
              >
                <option value="(All)">(All)</option>
                {filters.plants.map((p) => (
                  <option key={p} value={p}>{p}</option>
                ))}
              </select>
            </div>

            <div className="filter-group">
              <label className="filter-label">Request Type</label>
              <select
                className="filter-select"
                value={filterValues.request_type}
                onChange={(e) => setFilterValues({ ...filterValues, request_type: e.target.value })}
              >
                <option value="(All)">(All)</option>
                {filters.types.map((t) => (
                  <option key={t} value={t}>{t}</option>
                ))}
              </select>
            </div>

            <label className="filter-checkbox">
              <input
                type="checkbox"
                checked={filterValues.reply_only}
                onChange={(e) => setFilterValues({ ...filterValues, reply_only: e.target.checked })}
              />
              Only with reply
            </label>

            <div className="filter-group" style={{ marginTop: '1rem' }}>
              <label className="filter-label">Results: {topK}</label>
              <input
                type="range"
                className="filter-slider"
                min={5}
                max={50}
                value={topK}
                onChange={(e) => setTopK(parseInt(e.target.value))}
              />
            </div>
          </div>

          <div className="divider" />

          <div className="sidebar-section">
            <label className="filter-checkbox">
              <input
                type="checkbox"
                checked={useRag}
                onChange={(e) => setUseRag(e.target.checked)}
              />
              RAG: Generate answer with LLM
            </label>
          </div>
        </aside>

        <main className="main">
          <div className="search-container">
            <input
              className="search-input"
              type="text"
              placeholder="Describe the issue, part number, model, or question..."
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') handleSearch(query);
              }}
            />
          </div>

          {error && <div className="error-message">{error}</div>}

          {ragLoading && (
            <div className="loading">
              <div className="spinner" />
              Generating answer...
            </div>
          )}

          {ragAnswer && (
            <div className="rag-answer">
              <div className="rag-title">Generated Answer</div>
              <div className="rag-content">{ragAnswer}</div>
            </div>
          )}

          {loading && (
            <div className="loading">
              <div className="spinner" />
              Searching...
            </div>
          )}

          {results.length > 0 && !loading && (
            <>
              <div className="results-header">
                <div className="results-count">
                  <strong>{results.length}</strong> results found
                </div>
              </div>

               {results.map((hit) => {
                 const p = hit.payload;
                 const isExpanded = expanded.has(hit.id);
                 const pct = Math.round(hit.score * 100);
                 const scoreClass = pct >= 70 ? 'score-high' : pct >= 50 ? 'score-mid' : 'score-low';
                 return (
                   <div className="result-card" key={hit.id}>
                     <div
                        className="result-header"
                        onClick={() => toggleExpand(hit.id)}
                      >
                        <div className="result-title">
                          <span className="result-id">{p.report_id}</span>
                          <span className="result-model">{p.full_model}</span>
                        </div>
                        <span className={`result-score ${scoreClass}`}>{pct}%</span>
                        <button
                          className="details-btn"
                          onClick={(e) => { e.stopPropagation(); setSelectedHit(hit); }}
                        >
                          Details
                        </button>
                        <span className={`result-expand ${isExpanded ? 'open' : ''}`}>▼</span>
                      </div>
                     {p.reply && !isExpanded && (
                       <div className="result-reply-preview">
                         <span className="reply-label">Reply:</span>
                         <span className="reply-text">{p.reply.substring(0, 150)}{p.reply.length > 150 ? '...' : ''}</span>
                       </div>
                     )}
                     {isExpanded && (
                       <div className="result-body">
                         <div className="result-meta">
                           <div className="meta-item">
                             <span className="meta-label">Serial: </span>
                             <span className="meta-value">{p.serial_number || '-'}</span>
                           </div>
                           <div className="meta-item">
                             <span className="meta-label">Type: </span>
                             <span className="meta-value">{p.request_type || '-'}</span>
                           </div>
                           <div className="meta-item">
                             <span className="meta-label">Urgency: </span>
                             <span className="meta-value">{p.urgency || '-'}</span>
                           </div>
                           <div className="meta-item">
                             <span className="meta-label">Plant: </span>
                             <span className="meta-value">{p.plant || '-'}</span>
                           </div>
                           <div className="meta-item">
                             <span className="meta-label">Status: </span>
                             <span className="meta-value">{p.status || '-'}</span>
                           </div>
                         </div>
                         {p.question && (
                           <div className="result-text">
                             <div className="result-text-label">Question:</div>
                             <div className="result-text-content">
                               {p.question}
                             </div>
                           </div>
                         )}
                         {p.reply && (
                           <div className="result-text">
                             <div className="result-text-label">Reply:</div>
                             <div className="result-text-content">
                               {p.reply}
                             </div>
                           </div>
                         )}
                       </div>
                     )}
                   </div>
                 );
               })}
            </>
          )}

          {!results.length && !loading && !error && (
            <div className="quick-queries">
              <div className="quick-title">Quick Queries</div>
              <div className="quick-grid">
                {QUICK_QUERIES.map((q, i) => (
                  <button
                    key={i}
                    className="quick-btn"
                    onClick={() => handleQuickQuery(q)}
                  >
                    <span className="quick-icon">🔍</span>
                    {q}
                  </button>
                ))}
              </div>
            </div>
          )}
        </main>
      </div>

      <footer className="footer">
        <span>BGE-M3 (1024-dim) | Qdrant | FastAPI + React</span>
        <span>{new Date().toISOString().split('T')[0]}</span>
      </footer>

      {selectedHit && (
        <div className="modal-overlay" onClick={() => setSelectedHit(null)}>
          <div className="modal-content" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <div className="modal-title">
                <span className="result-id">{selectedHit.payload.report_id}</span>
                <span className="result-model">{selectedHit.payload.full_model}</span>
              </div>
              <button className="modal-close" onClick={() => setSelectedHit(null)}>✕</button>
            </div>
            <div className="modal-body">
              <div className="modal-meta">
                <div className="meta-row">
                  <span className="meta-label">Score:</span>
                  <span className={`result-score ${Math.round(selectedHit.score * 100) >= 70 ? 'score-high' : Math.round(selectedHit.score * 100) >= 50 ? 'score-mid' : 'score-low'}`}>{Math.round(selectedHit.score * 100)}%</span>
                </div>
                <div className="meta-row">
                  <span className="meta-label">Serial:</span>
                  <span>{selectedHit.payload.serial_number || '-'}</span>
                </div>
                <div className="meta-row">
                  <span className="meta-label">Type:</span>
                  <span>{selectedHit.payload.request_type || '-'}</span>
                </div>
                <div className="meta-row">
                  <span className="meta-label">Urgency:</span>
                  <span>{selectedHit.payload.urgency || '-'}</span>
                </div>
                <div className="meta-row">
                  <span className="meta-label">Plant:</span>
                  <span>{selectedHit.payload.plant || '-'}</span>
                </div>
                <div className="meta-row">
                  <span className="meta-label">Status:</span>
                  <span>{selectedHit.payload.status || '-'}</span>
                </div>
              </div>
              {selectedHit.payload.question && (
                <div className="modal-section">
                  <div className="section-label">Question:</div>
                  <div className="section-content">{selectedHit.payload.question}</div>
                </div>
              )}
              {selectedHit.payload.reply && (
                <div className="modal-section">
                  <div className="section-label">Reply:</div>
                  <div className="section-content">{selectedHit.payload.reply}</div>
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </>
  );
}

export default App;
