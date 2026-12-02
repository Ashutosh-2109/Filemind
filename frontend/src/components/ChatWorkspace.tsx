import { FormEvent, useState } from "react";
import {
  Check,
  ChevronLeft,
  ChevronRight,
  ExternalLink,
  Eye,
  MessageSquare,
  RotateCcw,
  Search,
  Send,
  X,
} from "lucide-react";
import { api } from "../api/client";
import type {
  ChatResponse,
  FilePreviewOut,
  PendingActionOut,
  ResultRefOut,
  SearchHitOut,
  SearchResponse,
} from "../types/api";
import { formatBytes, formatMtime } from "../utils/format";

interface ChatTurn {
  id: string;
  role: "user" | "assistant";
  text: string;
  intent?: string;
  usedLlm?: boolean;
  results?: ResultRefOut[];
  previews?: FilePreviewOut[];
  pendingAction?: PendingActionOut | null;
}

interface ChatWorkspaceProps {
  onPreviewFile: (path: string, sectionLabel?: string | null) => void;
  onOpenDocument: (path: string, sectionLabel?: string | null) => void;
}

const STARTER_PROMPTS = [
  "Find my notes about RAG",
  "Show recent files",
  "Open the second document",
  "Compare top matching documents",
];

export function ChatWorkspace({ onPreviewFile, onOpenDocument }: ChatWorkspaceProps) {
  const [subMode, setSubMode] = useState<"chat" | "search">("chat");

  // Conversational state
  const [turns, setTurns] = useState<ChatTurn[]>([
    {
      id: "welcome",
      role: "assistant",
      text: "Ask natural-language questions across your indexed documents, request follow-ups like 'Open the second document', or switch to Direct Search for pagination and score filters.",
      intent: "system",
      usedLlm: false,
    },
  ]);
  const [chatInput, setChatInput] = useState("");
  const [chatBusy, setChatBusy] = useState(false);
  const [chatError, setChatError] = useState<string | null>(null);

  // Direct Search state
  const [searchQuery, setSearchQuery] = useState("");
  const [searchMode, setSearchMode] = useState<"hybrid" | "keyword" | "semantic">("hybrid");
  const [extFilter, setExtFilter] = useState("");
  const [useReranker, setUseReranker] = useState(false);
  const [pageSize, setPageSize] = useState(20);
  const [minScore, setMinScore] = useState("");
  const [offset, setOffset] = useState(0);
  const [searchResp, setSearchResp] = useState<SearchResponse | null>(null);
  const [searchBusy, setSearchBusy] = useState(false);
  const [searchError, setSearchError] = useState<string | null>(null);

  async function submitChat(messageText: string) {
    const trimmed = messageText.trim();
    if (!trimmed || chatBusy) return;
    setChatError(null);
    setChatBusy(true);
    setTurns((prev) => [...prev, { id: `u-${Date.now()}`, role: "user", text: trimmed }]);
    setChatInput("");

    try {
      const resp: ChatResponse = await api.chat(trimmed);
      setTurns((prev) => [
        ...prev,
        {
          id: `a-${Date.now()}`,
          role: "assistant",
          text: resp.reply,
          intent: resp.intent,
          usedLlm: resp.used_llm,
          results: resp.results,
          previews: resp.previews,
          pendingAction: resp.pending_action,
        },
      ]);
    } catch (err) {
      setChatError(err instanceof Error ? err.message : String(err));
    } finally {
      setChatBusy(false);
    }
  }

  async function handleConfirmPending(approve: boolean) {
    if (chatBusy) return;
    setChatBusy(true);
    setChatError(null);
    try {
      const resp = await api.confirmChat(approve);
      setTurns((prev) => [
        ...prev,
        {
          id: `c-${Date.now()}`,
          role: "assistant",
          text: resp.reply,
          intent: resp.intent,
          usedLlm: resp.used_llm,
          results: resp.results,
          previews: resp.previews,
          pendingAction: resp.pending_action,
        },
      ]);
    } catch (err) {
      setChatError(err instanceof Error ? err.message : String(err));
    } finally {
      setChatBusy(false);
    }
  }

  async function handleResetChat() {
    setChatBusy(true);
    setChatError(null);
    try {
      await api.resetChat();
      setTurns([
        {
          id: `reset-${Date.now()}`,
          role: "assistant",
          text: "Conversation memory cleared. Ask a new question about your local files.",
          intent: "system",
          usedLlm: false,
        },
      ]);
    } catch (err) {
      setChatError(err instanceof Error ? err.message : String(err));
    } finally {
      setChatBusy(false);
    }
  }

  async function runDirectSearch(nextOffset: number) {
    const q = searchQuery.trim();
    if (!q || searchBusy) return;
    setSearchBusy(true);
    setSearchError(null);
    const parsedExt = extFilter
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean)
      .map((s) => (s.startsWith(".") ? s : `.${s}`));
    const parsedMin = minScore.trim() ? Number(minScore) : null;

    try {
      const res = await api.search({
        query: q,
        mode: searchMode,
        extensions: parsedExt.length > 0 ? parsedExt : null,
        use_reranker: useReranker,
        limit: pageSize,
        offset: nextOffset,
        min_score: parsedMin !== null && !Number.isNaN(parsedMin) ? parsedMin : null,
      });
      setOffset(nextOffset);
      setSearchResp(res);
    } catch (err) {
      setSearchError(err instanceof Error ? err.message : String(err));
    } finally {
      setSearchBusy(false);
    }
  }

  function onChatFormSubmit(e: FormEvent) {
    e.preventDefault();
    void submitChat(chatInput);
  }

  function onSearchFormSubmit(e: FormEvent) {
    e.preventDefault();
    void runDirectSearch(0);
  }

  return (
    <div className="chat-shell">
      <div className="card">
        <div className="submode-bar">
          <div>
            <h2 className="card-title">Chat &amp; Document Search</h2>
            <p className="card-subtitle">
              Hybrid BM25 + BGE semantic retrieval, follow-up navigation, previews, and local OS opening.
            </p>
          </div>

          <div className="row-gap">
            <div className="segmented" role="tablist" aria-label="Chat interaction mode">
              <button
                type="button"
                role="tab"
                aria-selected={subMode === "chat"}
                className={subMode === "chat" ? "active" : ""}
                onClick={() => setSubMode("chat")}
              >
                <MessageSquare size={14} style={{ verticalAlign: "-2px", marginRight: 5 }} />
                Conversational Assistant
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={subMode === "search"}
                className={subMode === "search" ? "active" : ""}
                onClick={() => setSubMode("search")}
              >
                <Search size={14} style={{ verticalAlign: "-2px", marginRight: 5 }} />
                Direct Search &amp; Filters
              </button>
            </div>

            {subMode === "chat" && (
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => void handleResetChat()}
                disabled={chatBusy}
              >
                <RotateCcw size={13} />
                <span>Clear Context</span>
              </button>
            )}
          </div>
        </div>
      </div>

      {subMode === "chat" ? (
        <div className="card">
          {chatError && <div className="alert alert-danger">{chatError}</div>}

          <div className="prompt-chips" style={{ marginBottom: "0.75rem" }}>
            {STARTER_PROMPTS.map((prompt) => (
              <button
                key={prompt}
                type="button"
                className="prompt-chip"
                onClick={() => void submitChat(prompt)}
                disabled={chatBusy}
              >
                {prompt}
              </button>
            ))}
          </div>

          <div className="chat-feed">
            {turns.map((turn) => (
              <div key={turn.id} className={`chat-bubble ${turn.role}`}>
                <div className="bubble-meta">
                  <strong>{turn.role === "user" ? "You" : "FileMind"}</strong>
                  {turn.intent && turn.role === "assistant" && (
                    <span className="badge badge-accent">{turn.intent}</span>
                  )}
                  {turn.role === "assistant" && turn.intent !== "system" && (
                    <span className={`badge ${turn.usedLlm ? "badge-success" : ""}`}>
                      {turn.usedLlm ? "Local Ollama LLM" : "Retrieval Fallback"}
                    </span>
                  )}
                </div>

                <div className="bubble-text">{turn.text}</div>

                {turn.pendingAction && (
                  <div className="alert alert-warning" style={{ marginTop: "0.75rem", marginBottom: 0 }}>
                    <div>
                      <strong>Approval Required ({turn.pendingAction.operation}):</strong>{" "}
                      <span className="mono">{turn.pendingAction.source_path}</span>
                      {turn.pendingAction.destination_path && (
                        <>
                          {" "}
                          -&gt; <span className="mono">{turn.pendingAction.destination_path}</span>
                        </>
                      )}
                      <div style={{ fontSize: "0.8rem", marginTop: "0.2rem" }}>
                        {turn.pendingAction.reason}
                      </div>
                    </div>
                    <div className="row-gap">
                      <button
                        type="button"
                        className="btn btn-primary btn-sm"
                        disabled={chatBusy}
                        onClick={() => void handleConfirmPending(true)}
                      >
                        <Check size={14} />
                        <span>Confirm</span>
                      </button>
                      <button
                        type="button"
                        className="btn btn-sm"
                        disabled={chatBusy}
                        onClick={() => void handleConfirmPending(false)}
                      >
                        <X size={14} />
                        <span>Cancel</span>
                      </button>
                    </div>
                  </div>
                )}

                {turn.results && turn.results.length > 0 && (
                  <div className="result-grid">
                    {turn.results.map((r) => (
                      <div key={`${turn.id}-${r.rank}-${r.path}`} className="result-card">
                        <div className="result-card-top">
                          <div>
                            <div className="result-title">
                              #{r.rank} {r.filename}
                            </div>
                            <div className="path-text">{r.path}</div>
                          </div>
                          <span className="badge badge-accent">Score {r.score.toFixed(4)}</span>
                        </div>

                        <div className="row-gap">
                          {r.page_or_section && (
                            <span className="badge">{r.page_or_section}</span>
                          )}
                          <span className="badge">{formatBytes(r.size_bytes)}</span>
                          {r.matched_sections.length > 1 && (
                            <span className="badge">{r.matched_sections.length} matching sections</span>
                          )}
                        </div>

                        <div className="result-snippet">{r.snippet}</div>

                        <div className="result-actions">
                          <button
                            type="button"
                            className="btn btn-sm"
                            onClick={() => onPreviewFile(r.path, r.page_or_section)}
                          >
                            <Eye size={13} />
                            <span>Preview Text</span>
                          </button>
                          <button
                            type="button"
                            className="btn btn-primary btn-sm"
                            onClick={() => onOpenDocument(r.path, r.page_or_section)}
                          >
                            <ExternalLink size={13} />
                            <span>Open Document</span>
                          </button>
                        </div>
                      </div>
                    ))}
                  </div>
                )}

                {turn.previews && turn.previews.length > 0 && (
                  <div style={{ marginTop: "0.75rem", display: "flex", flexDirection: "column", gap: "0.5rem" }}>
                    {turn.previews.map((p) => (
                      <div key={`${p.path}-${p.section_label ?? "full"}`} className="result-card">
                        <div className="result-card-top">
                          <strong>
                            {p.filename} {p.section_label ? `(${p.section_label})` : ""}
                          </strong>
                          <span className="badge">{p.truncated ? "Excerpt" : "Full Section"}</span>
                        </div>
                        <pre className="preview-content" style={{ maxHeight: 160 }}>
                          {p.content}
                        </pre>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            ))}
          </div>

          <form onSubmit={onChatFormSubmit} className="chat-composer" style={{ marginTop: "0.9rem" }}>
            <input
              type="text"
              className="input"
              placeholder="Ask about your documents, request top 15 notes, or say 'open the second document'..."
              value={chatInput}
              onChange={(e) => setChatInput(e.target.value)}
              disabled={chatBusy}
              aria-label="Chat prompt input"
            />
            <button type="submit" className="btn btn-primary" disabled={chatBusy || !chatInput.trim()}>
              <Send size={15} />
              <span>{chatBusy ? "Thinking..." : "Send"}</span>
            </button>
          </form>
        </div>
      ) : (
        <div className="card">
          {searchError && <div className="alert alert-danger">{searchError}</div>}

          <form onSubmit={onSearchFormSubmit} style={{ marginBottom: "1rem" }}>
            <div className="row-gap" style={{ marginBottom: "0.75rem" }}>
              <input
                type="text"
                className="input"
                style={{ flex: 1 }}
                placeholder="Search across hybrid FTS5 + BGE semantic vectors..."
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                aria-label="Direct search query"
              />
              <button type="submit" className="btn btn-primary" disabled={searchBusy || !searchQuery.trim()}>
                <Search size={15} />
                <span>{searchBusy ? "Searching..." : "Search"}</span>
              </button>
            </div>

            <div className="form-grid">
              <div>
                <label className="field-label" htmlFor="search-mode">
                  Retrieval Mode
                </label>
                <select
                  id="search-mode"
                  className="select"
                  value={searchMode}
                  onChange={(e) => setSearchMode(e.target.value as "hybrid" | "keyword" | "semantic")}
                >
                  <option value="hybrid">Hybrid (RRF: FTS5 + BGE)</option>
                  <option value="semantic">Semantic Only (BGE Cosine)</option>
                  <option value="keyword">Keyword Only (SQLite FTS5)</option>
                </select>
              </div>
              <div>
                <label className="field-label" htmlFor="search-ext">
                  Extensions (optional)
                </label>
                <input
                  id="search-ext"
                  type="text"
                  className="input"
                  placeholder=".pdf, .md, .docx"
                  value={extFilter}
                  onChange={(e) => setExtFilter(e.target.value)}
                />
              </div>
              <div>
                <label className="field-label" htmlFor="search-limit">
                  Results Per Page
                </label>
                <select
                  id="search-limit"
                  className="select"
                  value={pageSize}
                  onChange={(e) => setPageSize(Number(e.target.value))}
                >
                  <option value={10}>10</option>
                  <option value={20}>20</option>
                  <option value={50}>50</option>
                </select>
              </div>
              <div>
                <label className="field-label" htmlFor="search-min-score">
                  Min Semantic Floor (0-1)
                </label>
                <input
                  id="search-min-score"
                  type="number"
                  min={0}
                  max={1}
                  step="0.02"
                  className="input"
                  placeholder="Default (0.46)"
                  value={minScore}
                  onChange={(e) => setMinScore(e.target.value)}
                />
              </div>
              <div style={{ display: "flex", alignItems: "flex-end", paddingBottom: "0.35rem" }}>
                <label className="checkbox-row">
                  <input
                    type="checkbox"
                    checked={useReranker}
                    onChange={(e) => setUseReranker(e.target.checked)}
                  />
                  <span>CrossEncoder Reranker</span>
                </label>
              </div>
            </div>
          </form>

          {searchResp && (
            <>
              <div className="row-gap" style={{ justifyContent: "space-between", marginBottom: "0.75rem" }}>
                <span className="card-subtitle">
                  Showing {searchResp.results.length} results (offset {searchResp.offset}, fetched pool{" "}
                  {searchResp.total}) in <strong>{searchResp.mode}</strong> mode
                </span>
                <div className="row-gap">
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={searchBusy || offset <= 0}
                    onClick={() => void runDirectSearch(Math.max(0, offset - pageSize))}
                  >
                    <ChevronLeft size={14} />
                    <span>Prev</span>
                  </button>
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={searchBusy || searchResp.results.length < pageSize}
                    onClick={() => void runDirectSearch(offset + pageSize)}
                  >
                    <span>Next</span>
                    <ChevronRight size={14} />
                  </button>
                </div>
              </div>

              {searchResp.results.length === 0 ? (
                <div className="alert alert-info" style={{ marginBottom: 0 }}>
                  No documents met the query and relevance criteria.
                </div>
              ) : (
                <div className="result-grid">
                  {searchResp.results.map((hit: SearchHitOut) => (
                    <div key={`${hit.rank}-${hit.chunk_id}`} className="result-card">
                      <div className="result-card-top">
                        <div>
                          <div className="result-title">
                            #{hit.rank} {hit.filename}
                          </div>
                          <div className="path-text">{hit.path}</div>
                        </div>
                        <span className="badge badge-accent">Score {hit.score.toFixed(4)}</span>
                      </div>

                      <div className="row-gap">
                        {hit.page_or_section && <span className="badge">{hit.page_or_section}</span>}
                        {hit.vector_score !== null && (
                          <span className="badge badge-success">
                            Cosine {hit.vector_score.toFixed(3)}
                          </span>
                        )}
                        {hit.fts_rank !== null && (
                          <span className="badge">FTS #{hit.fts_rank}</span>
                        )}
                        {hit.rerank_score !== null && (
                          <span className="badge badge-warning">
                            Rerank {hit.rerank_score.toFixed(2)}
                          </span>
                        )}
                        <span className="badge">{formatBytes(hit.size_bytes)}</span>
                        <span className="badge">{formatMtime(null, hit.mtime_ns)}</span>
                      </div>

                      <div className="result-snippet">{hit.snippet}</div>

                      <div className="result-actions">
                        <button
                          type="button"
                          className="btn btn-sm"
                          onClick={() => onPreviewFile(hit.path, hit.page_or_section)}
                        >
                          <Eye size={13} />
                          <span>Preview Text</span>
                        </button>
                        <button
                          type="button"
                          className="btn btn-primary btn-sm"
                          onClick={() => onOpenDocument(hit.path, hit.page_or_section)}
                        >
                          <ExternalLink size={13} />
                          <span>Open Document</span>
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </>
          )}
        </div>
      )}
    </div>
  );
}
