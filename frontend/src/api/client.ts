import axios from 'axios';

const api = axios.create({
  baseURL: '/api',
  timeout: 120000,
});

export interface SearchFilters {
  model: string;
  urgency: string;
  plant: string;
  request_type: string;
  reply_only: boolean;
}

export interface FilterOptions {
  models: string[];
  urgencies: string[];
  plants: string[];
  types: string[];
}

export interface SearchResult {
  id: number;
  score: number;
  payload: {
    report_id: string;
    full_model: string;
    serial_number: string;
    request_type: string;
    urgency: string;
    plant: string;
    status: string;
    question: string;
    reply: string;
  };
}

export interface HealthStatus {
  embedding: string;
  qdrant: string;
  llm: string;
  llm_url: string;
}

export const getHealth = async (): Promise<HealthStatus> => {
  const { data } = await api.get('/health');
  return data;
};

export const getFilterOptions = async (): Promise<FilterOptions> => {
  const { data } = await api.get('/filters');
  return data;
};

export const search = async (
  query: string,
  topK: number = 15,
  filters?: SearchFilters
): Promise<{ results: SearchResult[]; count: number }> => {
  const { data } = await api.post('/search', {
    query,
    top_k: topK,
    filters: filters || null,
  });
  return data;
};

export const rag = async (
  query: string,
  context: string
): Promise<{ answer: string }> => {
  const { data } = await api.post('/rag', { query, context });
  return data;
};
