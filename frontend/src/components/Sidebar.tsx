import { ProviderMode } from "../types";

interface SidebarProps {
  provider: ProviderMode;
  isProviderLocked: boolean;
  onChangeProvider: (mode: ProviderMode) => void;
  onOpenUpload: () => void;
}

export function Sidebar({
  provider,
  isProviderLocked,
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

        <div className="provider-box">
          <label className="provider-label">Model Mode</label>
          <div className="provider-toggle">
            <button
              type="button"
              disabled={isProviderLocked}
              className={provider === "api" ? "toggle-btn active" : "toggle-btn"}
              onClick={() => onChangeProvider("api")}
            >
              API (Groq)
            </button>
            <button
              type="button"
              disabled={isProviderLocked}
              className={provider === "local" ? "toggle-btn active" : "toggle-btn"}
              onClick={() => onChangeProvider("local")}
            >
              Local (Ollama)
            </button>
          </div>
          <small className="provider-hint">
            {isProviderLocked
              ? `Locked to ${provider === "local" ? "Local Ollama" : "Groq API"} for current choice`
              : provider === "local"
                ? "Using local Ollama: qwen3-vl:2b-instruct"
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
