// Typed client for the ShelfSense API.
export const API_BASE: string = import.meta.env.VITE_API_URL ?? "";
const PREFIX = `${API_BASE}/api/v1`;

export interface Product {
  id: number;
  sku: string;
  name: string;
  brand: string | null;
  category: string | null;
  image_url: string | null;
  created_at: string;
}
export interface SearchHit {
  product: Product;
  score: number;
  similarity: number;
  classifier_prob: number | null;
}
export interface SearchResponse {
  query_type: "image" | "text";
  model: string;
  latency_ms: number;
  results: SearchHit[];
}
export interface Detection {
  label: "product" | "gap";
  score: number;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  sku: string | null;
  sku_confidence: number | null;
}
export interface ShelfSummary {
  n_products: number;
  n_gaps: number;
  oos_ratio: number;
  unknown_products: number;
  facings: Record<string, number>;
}
export interface ShelfScan {
  id: number;
  store_id: string | null;
  aisle: string | null;
  image_url: string | null;
  width: number;
  height: number;
  latency_ms: number;
  model_version: string;
  summary: ShelfSummary;
  created_at: string;
  detections: Detection[];
}
export interface ShelfScanBrief {
  id: number;
  store_id: string | null;
  aisle: string | null;
  n_products: number;
  n_gaps: number;
  oos_ratio: number;
  latency_ms: number;
  created_at: string;
}
export interface EvalRun {
  id: number;
  task: "detection" | "classification" | "retrieval";
  model_name: string;
  model_version: string;
  dataset: string;
  split: string;
  metrics: Record<string, number>;
  per_class: Record<string, Record<string, number>>;
  curves: { pr?: Record<string, [number, number][]> } & Record<string, unknown>;
  notes: string | null;
  created_at: string;
}
export interface Health {
  status: "ok" | "degraded" | "error";
  version: string;
  models: Record<string, string | null>;
  stub_models: boolean;
  warnings: string[];
  database: boolean;
}

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
  }
}

function apiKeyHeader(): Record<string, string> {
  const key = localStorage.getItem("shelfsense.apiKey");
  return key ? { "X-API-Key": key } : {};
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const res = await fetch(`${PREFIX}${path}`, {
    ...init,
    headers: { ...apiKeyHeader(), ...(init.headers ?? {}) },
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* non-JSON error body */
    }
    throw new ApiError(res.status, detail);
  }
  return res.status === 204 ? (undefined as T) : res.json();
}

function form(fields: Record<string, string | Blob | undefined | null>): FormData {
  const fd = new FormData();
  for (const [k, v] of Object.entries(fields)) if (v !== undefined && v !== null && v !== "") fd.append(k, v);
  return fd;
}

export const mediaUrl = (path: string | null) => (path ? `${API_BASE}${path}` : undefined);

export const api = {
  health: () => request<Health>("/readyz"),
  products: (params: { q?: string; limit?: number; offset?: number } = {}) => {
    const qs = new URLSearchParams(
      Object.entries(params).filter(([, v]) => v !== undefined && v !== "").map(([k, v]) => [k, String(v)]),
    );
    return request<{ items: Product[]; total: number }>(`/products?${qs}`);
  },
  createProduct: (f: { sku: string; name: string; brand?: string; category?: string; image: File }) =>
    request<Product>("/products", { method: "POST", body: form(f) }),
  deleteProduct: (id: number) => request<void>(`/products/${id}`, { method: "DELETE" }),
  searchImage: (image: File, k = 12, category?: string) =>
    request<SearchResponse>("/search/image", { method: "POST", body: form({ image, k: String(k), category }) }),
  searchText: (q: string, k = 12) =>
    request<SearchResponse>(`/search/text?${new URLSearchParams({ q, k: String(k) })}`),
  analyzeShelf: (image: File, store_id?: string, aisle?: string) =>
    request<ShelfScan>("/shelf/analyze", { method: "POST", body: form({ image, store_id, aisle }) }),
  scans: (store_id?: string) =>
    request<ShelfScanBrief[]>(`/shelf/scans?${new URLSearchParams(store_id ? { store_id } : {})}`),
  scan: (id: number) => request<ShelfScan>(`/shelf/scans/${id}`),
  evals: (task?: string) => request<EvalRun[]>(`/evals?${new URLSearchParams(task ? { task } : {})}`),
};
