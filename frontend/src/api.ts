import { HttpError } from "./wake";

const API_BASE = import.meta.env.VITE_API_URL || "http://localhost:8000";

export interface JobCard {
  id: number;
  source: string;
  company: string;
  title: string;
  location: string;
  is_remote: boolean;
  role_level: string;
  url: string;
  summary: string;
  skills: string[];
  match_reasons?: string[];
  score: number;
  score_breakdown: Record<string, number>;
  first_seen_at?: string;
  last_seen_at?: string;
}

export interface SearchResponse {
  query: string;
  mode: string;
  latency_ms: number;
  total_returned: number;
  results: JobCard[];
}

export interface StatsResponse {
  active_jobs: number;
  closed_jobs: number;
  internships: number;
  early_career: number;
  companies: number;
  last_sync: {
    finished_at: string | null;
    total_fetched: number;
    inserted: number;
    updated: number;
    deactivated: number;
    status: string;
  } | null;
}

export interface UserState {
  user_id: string;
  profile: {
    name?: string;
    graduation_year?: number;
    target_roles?: string[];
    skills?: string[];
    experience_summary?: string;
    projects?: string[];
  };
  preferences: {
    preferred_roles?: string[];
    preferred_locations?: string[];
    remote_only?: boolean;
    excluded_companies?: string[];
  };
  saved_jobs: Array<{
    id: number;
    company: string;
    title: string;
    location: string;
    url: string;
  }>;
  memories: Array<{
    id: number;
    fact: string;
    created_at: string;
  }>;
}

const ID_KEY = "internpulse_user_id";
const TOKEN_KEY = "internpulse_token";
let session: { user_id: string; token: string } | null = null;

export async function getSession(signal?: AbortSignal): Promise<{ user_id: string; token: string }> {
  if (session) return session;
  const user_id = localStorage.getItem(ID_KEY);
  const token = localStorage.getItem(TOKEN_KEY);
  if (user_id && token) return (session = { user_id, token });
  const res = await fetch(`${API_BASE}/api/session`, { method: "POST", signal });
  if (!res.ok) throw new HttpError(res.status, "Failed to start session");
  session = (await res.json()) as { user_id: string; token: string };
  localStorage.setItem(ID_KEY, session.user_id);
  localStorage.setItem(TOKEN_KEY, session.token);
  return session;
}

export function currentUserId(): string {
  if (!session) throw new Error("Session not started");
  return session.user_id;
}

async function authFetch(url: string, init: RequestInit = {}): Promise<Response> {
  const { token } = await getSession();
  const headers = new Headers(init.headers);
  headers.set("Authorization", `Bearer ${token}`);
  const res = await fetch(url, { ...init, headers });
  if (res.status === 401) {
    // Server secret changed: drop the stale session and start a new one
    localStorage.removeItem(ID_KEY);
    localStorage.removeItem(TOKEN_KEY);
    window.location.reload();
  }
  return res;
}

export async function fetchStats(): Promise<StatsResponse> {
  const res = await fetch(`${API_BASE}/api/stats`);
  if (!res.ok) throw new Error("Failed to load stats");
  return res.json();
}

export async function fetchUserState(userId: string): Promise<UserState> {
  const res = await authFetch(`${API_BASE}/api/users/${encodeURIComponent(userId)}`);
  if (!res.ok) throw new Error("Failed to load user state");
  return res.json();
}

export async function searchJobsApi(params: {
  query: string;
  user_id: string;
  role_level?: string;
  location?: string;
  remote_only?: boolean;
  mode: "hybrid_rerank" | "hybrid" | "vector" | "bm25";
  limit?: number;
}, signal?: AbortSignal): Promise<SearchResponse> {
  const res = await authFetch(`${API_BASE}/api/search`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
    signal,
  });
  if (!res.ok) throw new HttpError(res.status, await res.text());
  return res.json();
}

export async function recordInteractionApi(
  user_id: string,
  job_id: number,
  action: "save" | "dismiss" | "view" | "apply"
): Promise<void> {
  await authFetch(`${API_BASE}/api/interactions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ user_id, job_id, action }),
  });
}

export async function uploadResumeApi(userId: string, file: File) {
  const form = new FormData();
  form.append("file", file);
  const res = await authFetch(`${API_BASE}/api/users/${encodeURIComponent(userId)}/resume`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: "Upload failed" }));
    throw new Error(err.detail || "Upload failed");
  }
  return res.json();
}

export interface AgentStreamEvent {
  type: "meta" | "tool_call" | "tool_result" | "jobs" | "answer" | "done" | "error";
  conversation_id?: string;
  name?: string;
  args?: Record<string, unknown>;
  ok?: boolean;
  count?: number;
  jobs?: JobCard[];
  content?: string;
  message?: string;
}

export async function streamAgentChat(
  params: { user_id: string; conversation_id: string | null; message: string },
  onEvent: (evt: AgentStreamEvent) => void
): Promise<void> {
  const res = await authFetch(`${API_BASE}/api/agent/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
  });
  if (!res.ok || !res.body) {
    throw new Error("Agent stream failed");
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n\n");
    buffer = lines.pop() || "";

    for (const chunk of lines) {
      const dataLine = chunk
        .split("\n")
        .find((l) => l.startsWith("data: "));
      if (!dataLine) continue;
      try {
        const parsed = JSON.parse(dataLine.slice(6)) as AgentStreamEvent;
        onEvent(parsed);
      } catch {
        // Ignore partial frames
      }
    }
  }
}
