import React, { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import {
  AgentStreamEvent,
  fetchStats,
  fetchUserState,
  currentUserId,
  JobCard,
  recordInteractionApi,
  searchJobsApi,
  StatsResponse,
  streamAgentChat,
  uploadResumeApi,
  UserState,
} from "./api";

function Logo() {
  return (
    <svg className="logo" viewBox="0 0 40 40" aria-hidden="true">
      <rect width="40" height="40" rx="6" fill="#16263f" />
      <path d="M15 12v-2.5A1.5 1.5 0 0 1 16.5 8h7A1.5 1.5 0 0 1 25 9.5V12" fill="none" stroke="#fff" strokeWidth="2.4" />
      <rect x="7" y="12" width="26" height="20" rx="3" fill="#fff" />
      <path d="M7 23h7l3-6 5 10 3-4h8" fill="none" stroke="#e0a100" strokeWidth="2.6" strokeLinejoin="round" />
    </svg>
  );
}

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
  search_jobs: { running: "Searching live jobs...", done: "Searched live jobs" },
  get_job_details: { running: "Reading full job details...", done: "Checked job details" },
  save_or_dismiss_job: { running: "Updating saved list...", done: "Updated saved list" },
  compare_to_resume: { running: "Comparing with your resume...", done: "Compared with resume" },
  remember_preference: { running: "Saving preference...", done: "Saved preference to memory" },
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
    .join(", ");

  return (
    <div className="tool-summary-wrap">
      <button
        type="button"
        className="tool-summary-btn"
        onClick={() => setExpanded((v) => !v)}
      >
        <span>{labelText}</span>
        <span className="tool-toggle">{expanded ? "Hide" : "Details"}</span>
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
      return "New grad";
    case "junior":
      return "Junior";
    case "mid_senior":
      return "Mid and senior";
    default:
      return null;
  }
}

export default function App() {
  const [userId] = useState<string>(() => currentUserId());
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
        "Tell me the role, skills or city you want. I can search current openings, compare them with your resume and remember your preferences. I am an AI assistant, so check each posting before you apply.",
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
        `Resume added. Found ${res.profile.skills?.length || 0} skills, and results now take them into account.`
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
          <Logo />
          <div>
            <h1>InternPulse</h1>
            <span className="subtitle">Internships and early-career jobs</span>
          </div>
        </div>

        <div className="header-stats">
          {stats && (
            <p className="stats">
              <strong>{stats.active_jobs}</strong> open jobs, including{" "}
              <strong>{stats.internships}</strong> internships at <strong>{stats.companies}</strong> companies
            </p>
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
            {uploading
              ? "Reading resume..."
              : userState?.profile?.skills?.length
              ? `Resume (${userState.profile.skills.length} skills)`
              : "Upload resume"}
          </button>

          <button className="btn btn-primary" onClick={() => setDrawerOpen(true)}>
            Saved and notes ({(userState?.saved_jobs.length || 0) + (userState?.memories.length || 0)})
          </button>
        </div>
      </header>

      {uploadStatus && (
        <div className="banner">
          <span>{uploadStatus}</span>
          <button onClick={() => setUploadStatus(null)}>
            Close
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
          <span>Assistant</span>
        </button>
        <button
          type="button"
          className={`mobile-tab ${mobileTab === "search" ? "active" : ""}`}
          onClick={() => setMobileTab("search")}
        >
          <span>Jobs {jobs.length > 0 ? `(${jobs.length})` : ""}</span>
        </button>
      </nav>

      {/* Main Split Workspace */}
      <main className={`workspace mobile-show-${mobileTab}`}>
        {/* Left: AI Agent Panel */}
        <section className="panel agent-panel">
          <div className="panel-header">
            <h2>Career assistant</h2>
            <span className="note">AI</span>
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
                    "Working on it..."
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
              placeholder="Ask about a role, city or skill"
              disabled={agentBusy}
            />
            <button type="submit" className="btn btn-primary" disabled={agentBusy || !chatInput.trim()}>
              Send
            </button>
          </form>
        </section>

        {/* Right: Hybrid Search & Ranked Job Feed */}
        <section className="panel search-panel">
          <div className="panel-header">
            <h2>Open roles</h2>
            {latencyMs !== null && (
              <span className="note">{jobs.length} results in {Math.round(latencyMs)} ms</span>
            )}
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
                placeholder="Try: python backend intern"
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
                title="Search method"
              >
                <option value="hybrid_rerank">Hybrid search with rerank</option>
                <option value="hybrid">Hybrid search</option>
                <option value="vector">Vector search only</option>
                <option value="bm25">Keyword search only</option>
              </select>

              <select
                value={roleLevel}
                onChange={(e) => {
                  const next = e.target.value;
                  setRoleLevel(next);
                  runSearch({ roleLevel: next });
                }}
              >
                <option value="all">All levels</option>
                <option value="internship">Internships</option>
                <option value="new_grad">New grad</option>
                <option value="junior">Junior</option>
                <option value="mid_senior">Mid and senior</option>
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
                <option value="all">Any location</option>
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
                Loading jobs. The first load can take about 20 seconds.
              </div>
            )}

            {jobs.length === 0 && !searching && (
              <div className="empty-state">
                No jobs match these filters. Try another level or search.
              </div>
            )}

            {jobs.map((job, idx) => {
              const roleLabel = formatRoleLevel(job.role_level);
              return (
              <article key={job.id} className="job-card">
                <div className="job-top">
                  <span className="rank" title={`Rank ${idx + 1}: ${JSON.stringify(job.score_breakdown)}`}>{idx + 1}</span>
                  <div className="job-heading-block">
                    <h3 className="job-title">{job.title}</h3>
                    <div className="job-meta">
                      <strong>{job.company}</strong>
                      <span>{job.location}</span>
                      {roleLabel && <span>{roleLabel}</span>}
                      {job.is_remote && !/remote/i.test(job.location) && <span className="remote">Remote</span>}
                      <span className="job-id-ref">#{job.id}</span>
                    </div>
                  </div>
                </div>

                {job.match_reasons && job.match_reasons.length > 0 && (
                  <p className="match-reasons">Why it matches: {job.match_reasons.join("; ")}</p>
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
                    {savedIds.has(job.id) ? "Saved" : "Save"}
                  </button>
                  <button
                    className="btn-mini"
                    onClick={() => handleInteraction(job.id, "dismiss")}
                  >
                    Not for me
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
                            content: `Please upload your PDF resume first using **Upload resume** at the top, and I'll compare your exact skills & gaps against **${job.title}** at **${job.company}** (\`#${job.id}\`)!`,
                          },
                        ]);
                        fileInputRef.current?.click();
                        return;
                      }
                      sendMessage(`Compare my resume to job #${job.id} (${job.title} at ${job.company}) and tell me my gaps.`);
                    }}
                  >
                    Check my fit
                  </button>
                  <a
                    className="btn-mini apply-link"
                    href={job.url}
                    target="_blank"
                    rel="noreferrer"
                  >
                    Apply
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
              <h3>Your profile and saved jobs</h3>
              <button onClick={() => setDrawerOpen(false)}>
                Close
              </button>
            </div>

            <div className="drawer-section">
              <h4>From your resume</h4>
              {userState?.profile?.skills?.length ? (
                <div className="drawer-card">
                  <strong>{userState.profile.name || "Your resume"}</strong>
                  {userState.profile.graduation_year && (
                    <span className="muted">, class of {userState.profile.graduation_year}</span>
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
                <p className="muted">No resume uploaded yet. Upload a PDF to get results suited to you.</p>
              )}
            </div>

            <div className="drawer-section">
              <h4>What the assistant remembers</h4>
              {userState?.memories?.length ? (
                <ul className="mem-list">
                  {userState.memories.map((m) => (
                    <li key={m.id}>{m.fact}</li>
                  ))}
                </ul>
              ) : (
                <p className="muted">
                  Tell the assistant your preferences (e.g. &ldquo;Remember I want remote Python internships&rdquo;) and it will keep that for next time.
                </p>
              )}
            </div>

            <div className="drawer-section">
              <h4>Saved jobs ({userState?.saved_jobs.length || 0})</h4>
              {userState?.saved_jobs?.length ? (
                <ul className="saved-list">
                  {userState.saved_jobs.map((j) => (
                    <li key={j.id}>
                      <a href={j.url} target="_blank" rel="noreferrer">
                        <strong>{j.title}</strong>, {j.company} ({j.location})
                      </a>
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="muted">Saved jobs appear here and improve your results.</p>
              )}
            </div>
          </aside>
        </div>
      )}
    </div>
  );
}
