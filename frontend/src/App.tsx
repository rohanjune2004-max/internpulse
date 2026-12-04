import React, { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import {
  Bookmark,
  Brain,
  Briefcase,
  Building2,
  ChevronDown,
  ChevronRight,
  ExternalLink,
  FileText,
  MapPin,
  Search,
  Send,
  Sparkles,
  ThumbsDown,
  X,
  Zap,
} from "lucide-react";
import {
  AgentStreamEvent,
  fetchStats,
  fetchUserState,
  getOrCreateGuestUserId,
  JobCard,
  recordInteractionApi,
  searchJobsApi,
  StatsResponse,
  streamAgentChat,
  uploadResumeApi,
  UserState,
} from "./api";

interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  tools?: Array<{ name: string; args?: Record<string, unknown>; done?: boolean }>;
}

const STARTER_PROMPTS = [
  "Find Python backend or AI engineering internships",
  "Remember that I prefer remote or Bengaluru backend/AI roles",
  "Show me new grad ML or LLM roles at top startups",
  "Compare my uploaded resume to the best AI match",
];

const TOOL_LABELS: Record<string, { running: string; done: string }> = {
  search_jobs: { running: "Searching live jobs…", done: "Searched live jobs" },
  get_job_details: { running: "Reading full job details…", done: "Checked job details" },
  save_or_dismiss_job: { running: "Updating saved list…", done: "Updated saved list" },
  compare_to_resume: { running: "Comparing with your resume…", done: "Compared with resume" },
  remember_preference: { running: "Saving preference…", done: "Saved preference to memory" },
};

function ToolSummary({
  tools,
}: {
  tools: Array<{ name: string; args?: Record<string, unknown>; done?: boolean }>;
}) {
  const [expanded, setExpanded] = useState(false);
  const labelText = tools
    .map((t) => {
      const entry = TOOL_LABELS[t.name];
      if (!entry) return t.name.replace(/_/g, " ");
      return t.done ? entry.done : entry.running;
    })
    .join(" · ");

  return (
    <div className="tool-summary-wrap">
      <button
        type="button"
        className="tool-summary-btn"
        onClick={() => setExpanded((v) => !v)}
      >
        {expanded ? <ChevronDown size={12} /> : <ChevronRight size={12} />}
        <span>{labelText}</span>
      </button>
      {expanded && (
        <div className="tool-details">
          {tools.map((t, idx) => (
            <div key={idx} className="tool-detail-row">
              <strong>{t.name}</strong>
              {t.args && Object.keys(t.args).length > 0 && (
                <code>{JSON.stringify(t.args)}</code>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

function formatRoleLevel(level: string): string | null {
  switch (level) {
    case "internship":
      return "Internship";
    case "new_grad":
      return "New Grad";
    case "junior":
      return "Junior";
    case "mid_senior":
      return "Mid / Senior";
    default:
      return null;
  }
}

function getMatchTier(index: number): { label: string; tierClass: string } {
  if (index < 3) return { label: "Top Match", tierClass: "tier-top" };
  if (index < 8) return { label: "Strong Match", tierClass: "tier-strong" };
  return { label: "Good Match", tierClass: "tier-good" };
}

export default function App() {
  const [userId] = useState<string>(() => getOrCreateGuestUserId());
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [stats, setStats] = useState<StatsResponse | null>(null);
  const [userState, setUserState] = useState<UserState | null>(null);

  // Search panel state (defaults to Internships to match InternPulse's focus)
  const [query, setQuery] = useState("python backend ai internship");
  const [mode, setMode] = useState<"hybrid_rerank" | "hybrid" | "vector" | "bm25">("hybrid");
  const [roleLevel, setRoleLevel] = useState<string>("internship");
  const [locationFilter, setLocationFilter] = useState<string>("all");
  const [remoteOnly, setRemoteOnly] = useState(false);
  const [jobs, setJobs] = useState<JobCard[]>([]);
  const [latencyMs, setLatencyMs] = useState<number | null>(null);
  const [searching, setSearching] = useState(false);
  const [savedIds, setSavedIds] = useState<Set<number>>(new Set());

  // Agent chat state
  const [messages, setMessages] = useState<ChatMessage[]>([
    {
      id: "welcome",
      role: "assistant",
      content:
        "Hi! I'm InternPulse — your live AI internship & startup job agent. I search real Greenhouse, Lever, and Ashby job boards using hybrid BM25 + vector search, remember your preferences across sessions, and compare postings against your resume. Ask me anything or upload your PDF resume!",
    },
  ]);
  const [chatInput, setChatInput] = useState("");
  const [agentBusy, setAgentBusy] = useState(false);
  const chatEndRef = useRef<HTMLDivElement>(null);

  // Mobile/tablet tab switcher (desktop shows both panels side-by-side)
  const [mobileTab, setMobileTab] = useState<"agent" | "search">("agent");

  // Drawers / Upload
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadStatus, setUploadStatus] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const refreshSidebar = async (syncPreferencesToSearch = false): Promise<UserState | null> => {
    try {
      const [s, u] = await Promise.all([fetchStats(), fetchUserState(userId)]);
      setStats(s);
      setUserState(u);
      setSavedIds(new Set(u.saved_jobs.map((j) => j.id)));
      if (syncPreferencesToSearch && typeof u.preferences?.remote_only === "boolean") {
        setRemoteOnly(u.preferences.remote_only);
      }
      return u;
    } catch {
      return null;
    }
  };

  const runSearch = async (
    overrides?: Partial<{
      q: string;
      mode: "hybrid_rerank" | "hybrid" | "vector" | "bm25";
      roleLevel: string;
      locationFilter: string;
      remoteOnly: boolean;
    }>
  ) => {
    const q = (overrides?.q ?? query).trim();
    if (!q) return;
    const activeMode = overrides?.mode ?? mode;
    const activeRole = overrides?.roleLevel ?? roleLevel;
    const activeLocation = overrides?.locationFilter ?? locationFilter;
    const activeRemote = overrides?.remoteOnly ?? remoteOnly;
    setSearching(true);
    try {
      const res = await searchJobsApi({
        query: q,
        user_id: userId,
        role_level: activeRole === "all" ? undefined : activeRole,
        location: activeLocation === "all" ? undefined : activeLocation,
        remote_only: activeRemote,
        mode: activeMode,
        limit: 15,
      });
      setJobs(res.results);
      setLatencyMs(res.latency_ms);
    } catch (err) {
      console.error(err);
    } finally {
      setSearching(false);
    }
  };

  useEffect(() => {
    (async () => {
      const u = await refreshSidebar(true);
      const savedRemote = Boolean(u?.preferences?.remote_only);
      await runSearch({
        q: "python backend ai internship",
        roleLevel: "internship",
        remoteOnly: savedRemote,
      });
    })();
  }, []);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const sendMessage = async (textOverride?: string) => {
    const text = (textOverride ?? chatInput).trim();
    if (!text || agentBusy) return;

    setChatInput("");
    const userMsg: ChatMessage = { id: "u-" + Date.now(), role: "user", content: text };
    const assistantId = "a-" + Date.now();
    setMessages((prev) => [
      ...prev,
      userMsg,
      { id: assistantId, role: "assistant", content: "", tools: [] },
    ]);
    setAgentBusy(true);

    try {
      let prefUpdated = false;
      await streamAgentChat(
        { user_id: userId, conversation_id: conversationId, message: text },
        (evt: AgentStreamEvent) => {
          if (evt.type === "meta" && evt.conversation_id) {
            setConversationId(evt.conversation_id);
          } else if (evt.type === "tool_call" && evt.name) {
            if (evt.name === "remember_preference") {
              prefUpdated = true;
            }
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId
                  ? {
                      ...m,
                      tools: [...(m.tools || []), { name: evt.name!, args: evt.args, done: false }],
                    }
                  : m
              )
            );
          } else if (evt.type === "tool_result" && evt.name) {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId
                  ? {
                      ...m,
                      tools: (m.tools || []).map((t) =>
                        t.name === evt.name && !t.done ? { ...t, done: true } : t
                      ),
                    }
                  : m
              )
            );
          } else if (evt.type === "jobs" && evt.jobs?.length) {
            setJobs(evt.jobs);
          } else if (evt.type === "answer" && evt.content) {
            setMessages((prev) =>
              prev.map((m) => (m.id === assistantId ? { ...m, content: evt.content! } : m))
            );
          } else if (evt.type === "error") {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId
                  ? { ...m, content: `Error: ${evt.message || "Agent failed"}` }
                  : m
              )
            );
          }
        }
      );
      const updatedUser = await refreshSidebar(prefUpdated);
      if (prefUpdated && updatedUser) {
        const nextRemote = Boolean(updatedUser.preferences?.remote_only);
        await runSearch({ remoteOnly: nextRemote });
      }
    } catch (err) {
      setMessages((prev) =>
        prev.map((m) =>
          m.id === assistantId
            ? { ...m, content: `Could not reach backend API (${String(err)}).` }
            : m
        )
      );
    } finally {
      setAgentBusy(false);
    }
  };

  const handleResumeUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploading(true);
    setUploadStatus(null);
    try {
      const res = await uploadResumeApi(userId, file);
      setUploadStatus(
        `Parsed ${res.profile.skills?.length || 0} skills via Pydantic (${res.validation_attempts} attempt). Ranking is now personalized!`
      );
      await refreshSidebar();
      await runSearch();
    } catch (err) {
      setUploadStatus(`Upload error: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setUploading(false);
      e.target.value = "";
    }
  };

  const handleInteraction = async (jobId: number, action: "save" | "dismiss") => {
    await recordInteractionApi(userId, jobId, action);
    if (action === "dismiss") {
      setJobs((prev) => prev.filter((j) => j.id !== jobId));
    } else {
      setSavedIds((prev) => new Set(prev).add(jobId));
    }
    await refreshSidebar();
  };

  return (
    <div className="app-shell">
      {/* Header */}
      <header className="topbar">
        <div className="brand">
          <div className="brand-icon">
            <Zap size={18} />
          </div>
          <div>
            <h1>InternPulse</h1>
            <span className="subtitle">Live Startup Jobs • Hybrid Search + Tool-Calling Agent</span>
          </div>
        </div>

        <div className="header-stats">
          {stats && (
            <div className="stat-pill">
              <span className="dot" />
              <strong>{stats.active_jobs}</strong> active jobs •{" "}
              <strong>{stats.internships}</strong> internships •{" "}
              <strong>{stats.companies}</strong> startups
              {stats.closed_jobs > 0 && ` • ${stats.closed_jobs} closed filtered`}
            </div>
          )}

          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf"
            hidden
            onChange={handleResumeUpload}
          />
          <button
            className="btn btn-secondary"
            onClick={() => fileInputRef.current?.click()}
            disabled={uploading}
          >
            <FileText size={15} />
            {uploading
              ? "Parsing PDF..."
              : userState?.profile?.skills?.length
              ? `Resume (${userState.profile.skills.length} skills)`
              : "Upload Resume PDF"}
          </button>

          <button className="btn btn-primary" onClick={() => setDrawerOpen(true)}>
            <Brain size={15} />
            Memory & Saved ({(userState?.saved_jobs.length || 0) + (userState?.memories.length || 0)})
          </button>
        </div>
      </header>

      {uploadStatus && (
        <div className="banner">
          <span>{uploadStatus}</span>
          <button onClick={() => setUploadStatus(null)}>
            <X size={14} />
          </button>
        </div>
      )}

      {/* Mobile & Tablet Tab Switcher (hidden on desktop) */}
      <nav className="mobile-tabs" aria-label="Workspace sections">
        <button
          type="button"
          className={`mobile-tab ${mobileTab === "agent" ? "active" : ""}`}
          onClick={() => setMobileTab("agent")}
        >
          <Sparkles size={15} />
          <span>AI Agent</span>
        </button>
        <button
          type="button"
          className={`mobile-tab ${mobileTab === "search" ? "active" : ""}`}
          onClick={() => setMobileTab("search")}
        >
          <Search size={15} />
          <span>Live Jobs {jobs.length > 0 ? `(${jobs.length})` : ""}</span>
        </button>
      </nav>

      {/* Main Split Workspace */}
      <main className={`workspace mobile-show-${mobileTab}`}>
        {/* Left: AI Agent Panel */}
        <section className="panel agent-panel">
          <div className="panel-header">
            <div className="panel-title">
              <Sparkles size={16} className="accent" />
              <h2>AI Career Agent</h2>
            </div>
            <span className="badge">Native Tool Calling + Memory</span>
          </div>

          <div className="chat-scroll">
            {messages.map((m) => (
              <div key={m.id} className={`msg msg-${m.role}`}>
                {m.tools && m.tools.length > 0 && <ToolSummary tools={m.tools} />}
                <div className="msg-body">
                  {m.content ? (
                    <ReactMarkdown
                      components={{
                        a: ({ ...props }) => (
                          <a {...props} target="_blank" rel="noreferrer" className="chat-link" />
                        ),
                        code: ({ children }) => <code className="inline-code">{children}</code>,
                      }}
                    >
                      {m.content}
                    </ReactMarkdown>
                  ) : agentBusy && m.role === "assistant" ? (
                    "Thinking & calling tools..."
                  ) : (
                    ""
                  )}
                </div>
              </div>
            ))}
            <div ref={chatEndRef} />
          </div>

          <div className="starter-row">
            {STARTER_PROMPTS.map((p) => (
              <button
                key={p}
                className="starter-chip"
                onClick={() => sendMessage(p)}
                disabled={agentBusy}
              >
                {p}
              </button>
            ))}
          </div>

          <form
            className="chat-form"
            onSubmit={(e) => {
              e.preventDefault();
              sendMessage();
            }}
          >
            <input
              value={chatInput}
              onChange={(e) => setChatInput(e.target.value)}
              placeholder="Ask for internships, save preferences, or compare to your resume..."
              disabled={agentBusy}
            />
            <button type="submit" className="btn btn-primary" disabled={agentBusy || !chatInput.trim()}>
              <Send size={15} />
            </button>
          </form>
        </section>

        {/* Right: Hybrid Search & Ranked Job Feed */}
        <section className="panel search-panel">
          <div className="panel-header">
            <div className="panel-title">
              <Search size={16} className="accent" />
              <h2>Hybrid Semantic Search & Ranking</h2>
            </div>
            {latencyMs !== null && <span className="badge">{latencyMs} ms</span>}
          </div>

          <form
            className="search-controls"
            onSubmit={(e) => {
              e.preventDefault();
              runSearch();
            }}
          >
            <div className="search-row">
              <input
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Search roles, stacks, domains (e.g. python llm backend intern)..."
              />
              <button type="submit" className="btn btn-primary" disabled={searching}>
                {searching ? "..." : "Search"}
              </button>
            </div>

            <div className="filter-row">
              <select
                value={mode}
                onChange={(e) => {
                  const next = e.target.value as typeof mode;
                  setMode(next);
                  runSearch({ mode: next });
                }}
                title="Retrieval Strategy"
              >
                <option value="hybrid_rerank">Mode: Hybrid RRF + Rerank</option>
                <option value="hybrid">Mode: Hybrid (BM25 + Vector RRF)</option>
                <option value="vector">Mode: Vector Only (pgvector)</option>
                <option value="bm25">Mode: BM25 Only (Postgres FTS)</option>
              </select>

              <select
                value={roleLevel}
                onChange={(e) => {
                  const next = e.target.value;
                  setRoleLevel(next);
                  runSearch({ roleLevel: next });
                }}
              >
                <option value="all">Level: All</option>
                <option value="internship">Internships</option>
                <option value="new_grad">New Grad</option>
                <option value="junior">Junior</option>
                <option value="mid_senior">Mid / Senior</option>
              </select>

              <select
                value={locationFilter}
                onChange={(e) => {
                  const next = e.target.value;
                  setLocationFilter(next);
                  runSearch({ locationFilter: next });
                }}
                title="Filter by location"
              >
                <option value="all">Location: Any</option>
                <option value="India">India</option>
                <option value="United States">United States</option>
                <option value="Europe">Europe</option>
                <option value="Canada">Canada</option>
              </select>

              <label className="checkbox-pill">
                <input
                  type="checkbox"
                  checked={remoteOnly}
                  onChange={(e) => {
                    const next = e.target.checked;
                    setRemoteOnly(next);
                    runSearch({ remoteOnly: next });
                  }}
                />
                Remote only
              </label>
            </div>
          </form>

          <div className="job-list">
            {searching && jobs.length === 0 && (
              <div className="empty-state">
                Connecting to live jobs index &amp; ranking matches… (first load can take ~20s if the free backend just woke up)
              </div>
            )}

            {jobs.length === 0 && !searching && (
              <div className="empty-state">
                No active jobs matched these filters. Try broadening the role level or query.
              </div>
            )}

            {jobs.map((job, idx) => {
              const roleLabel = formatRoleLevel(job.role_level);
              const tier = getMatchTier(idx);
              return (
              <article key={job.id} className="job-card">
                <div className="job-top">
                  <div className="job-heading-block">
                    <div className="job-company-row">
                      <span className="company-pill">
                        <Building2 size={12} />
                        {job.company}
                      </span>
                      {roleLabel && (
                        <span className="tag tag-indigo">
                          <Briefcase size={10} />
                          {roleLabel}
                        </span>
                      )}
                      {job.is_remote && <span className="tag tag-sage">Remote</span>}
                      <span className="job-id-ref">#{job.id}</span>
                    </div>
                    <h3 className="job-title">{job.title}</h3>
                    <div className="job-location">
                      <MapPin size={12} />
                      <span>{job.location}</span>
                    </div>
                  </div>

                  <div className={`score-box ${tier.tierClass}`} title={`Rank #${idx + 1} · ${JSON.stringify(job.score_breakdown)}`}>
                    <span className="score-val">#{idx + 1}</span>
                    <span className="score-lbl">{tier.label}</span>
                  </div>
                </div>

                {job.match_reasons && job.match_reasons.length > 0 && (
                  <div className="match-reasons">
                    {job.match_reasons.map((r, idx) => (
                      <span key={idx} className="reason-pill">
                        ✓ {r}
                      </span>
                    ))}
                  </div>
                )}

                {job.summary && <p className="job-summary">{job.summary}</p>}

                {job.skills.length > 0 && (
                  <div className="skills-row">
                    {job.skills.slice(0, 5).map((s) => (
                      <span key={s} className="skill-chip">
                        {s}
                      </span>
                    ))}
                  </div>
                )}

                <div className="job-actions">
                  <button
                    className={`btn-mini ${savedIds.has(job.id) ? "saved" : ""}`}
                    onClick={() => handleInteraction(job.id, "save")}
                  >
                    <Bookmark size={13} /> {savedIds.has(job.id) ? "Saved" : "Save"}
                  </button>
                  <button
                    className="btn-mini"
                    onClick={() => handleInteraction(job.id, "dismiss")}
                  >
                    <ThumbsDown size={13} /> Dismiss
                  </button>
                  <button
                    className="btn-mini btn-fit"
                    onClick={() => {
                      setMobileTab("agent");
                      if (!userState?.profile?.skills?.length) {
                        setMessages((prev) => [
                          ...prev,
                          {
                            id: "fit-no-resume-" + Date.now(),
                            role: "assistant",
                            content: `Please upload your PDF resume first using **Upload Resume PDF** at the top, and I'll compare your exact skills & gaps against **${job.title}** at **${job.company}** (\`#${job.id}\`)!`,
                          },
                        ]);
                        fileInputRef.current?.click();
                        return;
                      }
                      sendMessage(`Compare my resume to job #${job.id} (${job.title} at ${job.company}) and tell me my gaps.`);
                    }}
                  >
                    <Sparkles size={13} /> Fit Check
                  </button>
                  <a
                    className="btn-mini apply-link"
                    href={job.url}
                    target="_blank"
                    rel="noreferrer"
                  >
                    Apply <ExternalLink size={12} />
                  </a>
                </div>
              </article>
              );
            })}
          </div>
        </section>
      </main>

      {/* Memory, Profile & Saved Drawer */}
      {drawerOpen && (
        <div className="drawer-backdrop" onClick={() => setDrawerOpen(false)}>
          <aside className="drawer" onClick={(e) => e.stopPropagation()}>
            <div className="drawer-head">
              <h3>User Profile, Memory & Saved Jobs</h3>
              <button onClick={() => setDrawerOpen(false)}>
                <X size={18} />
              </button>
            </div>

            <div className="drawer-section">
              <h4>Parsed Resume Profile (Pydantic)</h4>
              {userState?.profile?.skills?.length ? (
                <div className="drawer-card">
                  <strong>{userState.profile.name || "Uploaded Candidate"}</strong>
                  {userState.profile.graduation_year && (
                    <span className="muted"> • Class of {userState.profile.graduation_year}</span>
                  )}
                  <p className="muted">{userState.profile.experience_summary}</p>
                  <div className="skills-row">
                    {userState.profile.skills.map((s) => (
                      <span key={s} className="skill-chip">
                        {s}
                      </span>
                    ))}
                  </div>
                </div>
              ) : (
                <p className="muted">No resume uploaded yet. Upload a PDF to personalize search rankings.</p>
              )}
            </div>

            <div className="drawer-section">
              <h4>Episodic Agent Memories (pgvector)</h4>
              {userState?.memories?.length ? (
                <ul className="mem-list">
                  {userState.memories.map((m) => (
                    <li key={m.id}>{m.fact}</li>
                  ))}
                </ul>
              ) : (
                <p className="muted">
                  Tell the agent your preferences (e.g. &ldquo;Remember I want remote Python internships&rdquo;) to persist facts across sessions.
                </p>
              )}
            </div>

            <div className="drawer-section">
              <h4>Saved Jobs ({userState?.saved_jobs.length || 0})</h4>
              {userState?.saved_jobs?.length ? (
                <ul className="saved-list">
                  {userState.saved_jobs.map((j) => (
                    <li key={j.id}>
                      <a href={j.url} target="_blank" rel="noreferrer">
                        <strong>{j.title}</strong> — {j.company} ({j.location})
                      </a>
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="muted">Save jobs to train your personalized affinity ranking.</p>
              )}
            </div>
          </aside>
        </div>
      )}
    </div>
  );
}
