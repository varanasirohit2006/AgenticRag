import { ProviderMode } from "../types";

export type ActivePage = "chat" | "metrics";

interface SidebarProps {
  activePage: ActivePage;
  provider: ProviderMode;
  isProviderLocked: boolean;
  onChangePage: (page: ActivePage) => void;
  onChangeProvider: (mode: ProviderMode) => void;
  onOpenUpload: () => void;
}

export function Sidebar({
  activePage,
  provider,
  isProviderLocked,
  onChangePage,
  onChangeProvider,
  onOpenUpload,
}: SidebarProps) {
  return (
    <aside className="sidebar">
      <div>
        <div className="brand-badge">OmniDoc RAG</div>
        <h1>
          OmniDoc
          <br />
          Agentic RAG
        </h1>
        <p className="muted">
          Multimodal PDF knowledge (Tesseract Photo OCR, tables &amp; text)
          first. Live Tavily web search when KB evidence is weak.
        </p>

        <div className="nav-tabs">
          <button
            type="button"
            className={activePage === "chat" ? "nav-btn active" : "nav-btn"}
            onClick={() => onChangePage("chat")}
          >
            Chat Assistant
          </button>
          <button
            type="button"
            className={activePage === "metrics" ? "nav-btn active" : "nav-btn"}
            onClick={() => onChangePage("metrics")}
          >
            Evaluation Metrics
          </button>
        </div>

        <div className="provider-box">
          <label className="provider-label">Model Mode</label>
          <div className="provider-toggle provider-toggle-3">
            <button
              type="button"
              disabled={isProviderLocked}
              className={provider === "api" ? "toggle-btn active" : "toggle-btn"}
              onClick={() => onChangeProvider("api")}
            >
              Groq
            </button>
            <button
              type="button"
              disabled={isProviderLocked}
              className={
                provider === "openrouter" ? "toggle-btn active" : "toggle-btn"
              }
              onClick={() => onChangeProvider("openrouter")}
            >
              OpenRouter
            </button>
            <button
              type="button"
              disabled={isProviderLocked}
              className={provider === "local" ? "toggle-btn active" : "toggle-btn"}
              onClick={() => onChangeProvider("local")}
            >
              Ollama
            </button>
          </div>
          <small className="provider-hint">
            {isProviderLocked
              ? `Locked to ${provider} for current choice`
              : provider === "local"
                ? "Using local Ollama: qwen3-vl:2b-instruct"
                : provider === "openrouter"
                  ? "Using OpenRouter free model (openrouter/free)"
                  : "Using Groq Cloud API"}
          </small>
        </div>

        <div className="workflow-card">
          <h3>LangGraph Workflow</h3>
          <div className="flow-step">1. Route question (KB or Direct)</div>
          <div className="flow-step">2. Fast KB probe (Pinecone + BM25)</div>
          <div className="flow-step">3. Interrupt if matched: Hybrid vs RRF</div>
          <div className="flow-step">4. Grade evidence</div>
          <div className="flow-step">5. Tavily web fallback if weak</div>
          <div className="flow-step">6. Multimodal grounded answer</div>
        </div>
      </div>

      <button type="button" className="secondary-btn" onClick={onOpenUpload}>
        + Upload PDF Document
      </button>
    </aside>
  );
}
