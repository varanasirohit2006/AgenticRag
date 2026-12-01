import { FormEvent, useEffect, useRef, useState } from "react";
import { ChatMessage, InterruptPrompt, SearchMode } from "../types";

interface ChatPanelProps {
  messages: ChatMessage[];
  isLoading: boolean;
  pendingInterrupt: InterruptPrompt | null;
  onSendQuestion: (question: string) => void;
  onSelectSearchMode: (mode: SearchMode) => void;
}

const EXAMPLE_QUESTIONS = [
  "Summarize the key findings and tables from the uploaded PDF",
  "What text or details are shown in the PDF images?",
  "What are the latest Python 3.13 highlights?",
];

export function ChatPanel({
  messages,
  isLoading,
  pendingInterrupt,
  onSendQuestion,
  onSelectSearchMode,
}: ChatPanelProps) {
  const [question, setQuestion] = useState("");
  const bottomRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, pendingInterrupt]);

  function handleSubmit(event: FormEvent) {
    event.preventDefault();
    const trimmed = question.trim();
    if (!trimmed || isLoading || pendingInterrupt) return;
    onSendQuestion(trimmed);
    setQuestion("");
  }

  return (
    <main className="main">
      <header className="topbar">
        <div>
          <span className="status-dot" />
          <span>OmniDoc Multimodal Knowledge Assistant</span>
        </div>
        <span className="pill">Multimodal Hybrid RAG</span>
      </header>

      <section className="chat-area">
        {messages.map((msg) => (
          <div key={msg.id} className={`message ${msg.role}`}>
            {msg.role === "assistant" && <div className="avatar">AI</div>}
            <div className="bubble">
              <div className="message-text">{msg.text}</div>

              {msg.sourceUsed && (
                <div className="answer-source">Source: {msg.sourceUsed}</div>
              )}

              {msg.citations && msg.citations.length > 0 && (
                <div className="citations">
                  <strong>Sources</strong>
                  {msg.citations.map((cite, idx) => (
                    <div key={idx}>
                      {cite.url ? (
                        <a href={cite.url} target="_blank" rel="noreferrer">
                          {cite.title}
                        </a>
                      ) : (
                        <span>{cite.title}</span>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        ))}

        {pendingInterrupt && (
          <div className="message assistant">
            <div className="avatar">AI</div>
            <div className="bubble interrupt-card">
              <strong>Choose Knowledge Base Retrieval Mode</strong>
              <p>{pendingInterrupt.message}</p>
              <div className="interrupt-options">
                {pendingInterrupt.options.map((option) => (
                  <button
                    key={option.id}
                    type="button"
                    disabled={isLoading}
                    className="interrupt-btn"
                    onClick={() => onSelectSearchMode(option.id)}
                  >
                    <span className="opt-title">{option.label}</span>
                    <span className="opt-desc">{option.description}</span>
                  </button>
                ))}
              </div>
            </div>
          </div>
        )}
        <div ref={bottomRef} />
      </section>

      <section className="composer-wrap">
        <div className="examples">
          {EXAMPLE_QUESTIONS.map((example) => (
            <button
              key={example}
              type="button"
              className="example"
              disabled={isLoading || Boolean(pendingInterrupt)}
              onClick={() => onSendQuestion(example)}
            >
              {example}
            </button>
          ))}
        </div>

        <form className="composer" onSubmit={handleSubmit}>
          <textarea
            rows={2}
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder={
              pendingInterrupt
                ? "Please choose Hybrid Search or Hybrid + RRF Reranking above..."
                : "Ask a question about your uploaded PDFs or any topic..."
            }
            disabled={isLoading || Boolean(pendingInterrupt)}
            required
          />
          <button
            type="submit"
            className="send-btn"
            disabled={isLoading || Boolean(pendingInterrupt)}
          >
            {isLoading ? "Thinking..." : "Ask Agent"}
          </button>
        </form>
      </section>
    </main>
  );
}
