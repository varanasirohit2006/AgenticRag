import { FormEvent, useEffect, useState } from "react";
import { fetchMetrics, runEvaluation, saveEvalDataset } from "../api";
import {
  AuditSummary,
  EvalCase,
  EvalModeSummary,
  EvalResultsPayload,
  ProviderMode,
} from "../types";

interface MetricsPageProps {
  provider: ProviderMode;
}

function pct(score: number): string {
  return `${Math.round(score * 100)}%`;
}

export function MetricsPage({ provider }: MetricsPageProps) {
  const [audit, setAudit] = useState<AuditSummary>({
    total_queries: 0,
    by_source: {},
  });
  const [evalResults, setEvalResults] = useState<EvalResultsPayload | null>(null);
  const [dataset, setDataset] = useState<EvalCase[]>([]);
  const [selectedMode, setSelectedMode] = useState<"hybrid" | "hybrid_rrf" | "both">("both");
  const [isRunning, setIsRunning] = useState(false);
  const [error, setError] = useState("");

  // Simple form state to add a custom test Q&A pair
  const [newQuestion, setNewQuestion] = useState("");
  const [newTruth, setNewTruth] = useState("");

  useEffect(() => {
    fetchMetrics()
      .then((data) => {
        setAudit(data.audit_summary);
        setEvalResults(data.eval_results);
        setDataset(data.dataset || []);
      })
      .catch((err) => {
        setError(err instanceof Error ? err.message : "Failed to load metrics");
      });
  }, []);

  async function handleRunEval() {
    setIsRunning(true);
    setError("");
    try {
      const data = await runEvaluation(selectedMode, provider);
      setAudit(data.audit_summary);
      setEvalResults(data.eval_results);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Evaluation failed");
    } finally {
      setIsRunning(false);
    }
  }

  async function handleAddCase(event: FormEvent) {
    event.preventDefault();
    if (!newQuestion.trim() || !newTruth.trim()) return;
    const updated = [
      ...dataset,
      { question: newQuestion.trim(), ground_truth: newTruth.trim() },
    ];
    try {
      const res = await saveEvalDataset(updated);
      setDataset(res.dataset);
      setNewQuestion("");
      setNewTruth("");
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save test case");
    }
  }

  async function handleDeleteCase(index: number) {
    const updated = dataset.filter((_, i) => i !== index);
    try {
      const res = await saveEvalDataset(updated);
      setDataset(res.dataset);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete test case");
    }
  }

  const runsList: EvalModeSummary[] = evalResults
    ? Object.values(evalResults.runs)
    : [];
  const primaryRun: EvalModeSummary | null =
    evalResults?.runs?.hybrid_rrf || runsList[0] || null;

  return (
    <main className="main">
      <header className="topbar">
        <div>
          <span className="status-dot" />
          <span>RAG Evaluation &amp; Metrics</span>
        </div>
        <div className="eval-controls">
          <select
            className="eval-select"
            value={selectedMode}
            onChange={(e) =>
              setSelectedMode(e.target.value as "hybrid" | "hybrid_rrf" | "both")
            }
            disabled={isRunning}
          >
            <option value="both">Compare Both (Hybrid vs RRF)</option>
            <option value="hybrid">Hybrid Search Only</option>
            <option value="hybrid_rrf">Hybrid + RRF Only</option>
          </select>
          <button
            type="button"
            className="send-btn eval-run-btn"
            disabled={isRunning || dataset.length === 0}
            onClick={handleRunEval}
          >
            {isRunning ? "Evaluating..." : "Run Evaluation"}
          </button>
        </div>
      </header>

      <section className="metrics-scroll">
        {error && <div className="metrics-error">{error}</div>}

        {/* 1. Core 5 RAG Evaluation Cards */}
        <div className="metrics-grid metrics-grid-5">
          {[
            {
              label: "Faithfulness",
              value: primaryRun?.avg_faithfulness ?? 0,
              desc: "Answer facts grounded in retrieved context",
              isDanger: false,
            },
            {
              label: "Hallucination Rate",
              value: primaryRun?.avg_hallucination_rate ?? 0,
              desc: "Ungrounded claims or false premises (lower is better)",
              isDanger: true,
            },
            {
              label: "Answer Relevance",
              value: primaryRun?.avg_answer_relevance ?? 0,
              desc: "Semantic alignment between question & answer",
              isDanger: false,
            },
            {
              label: "Context Precision",
              value: primaryRun?.avg_context_precision ?? 0,
              desc: "Relevance of top retrieved chunks",
              isDanger: false,
            },
            {
              label: "Context Recall",
              value: primaryRun?.avg_context_recall ?? 0,
              desc: "Coverage of ground-truth facts in chunks",
              isDanger: false,
            },
          ].map((metric) => (
            <div key={metric.label} className="metric-card">
              <div className="metric-head">
                <span>{metric.label}</span>
                <strong className={metric.isDanger ? "danger-text" : ""}>
                  {primaryRun ? pct(metric.value) : "—"}
                </strong>
              </div>
              <div className="progress-track">
                <div
                  className={metric.isDanger ? "progress-fill progress-danger" : "progress-fill"}
                  style={{ width: primaryRun ? pct(metric.value) : "0%" }}
                />
              </div>
              <small className="muted">{metric.desc}</small>
            </div>
          ))}
        </div>

        {/* 2. Hybrid vs Hybrid + RRF Comparison */}
        {runsList.length > 0 && (
          <div className="metrics-panel">
            <h3>
              Search Mode Comparison{" "}
              <span className="muted">
                (Last run: {evalResults?.provider.toUpperCase()})
              </span>
            </h3>
            <table className="metrics-table">
              <thead>
                <tr>
                  <th>Search Mode</th>
                  <th>Faithfulness</th>
                  <th>Hallucination</th>
                  <th>Answer Relevance</th>
                  <th>Context Precision</th>
                  <th>Context Recall</th>
                  <th>Avg Latency</th>
                </tr>
              </thead>
              <tbody>
                {runsList.map((run) => (
                  <tr key={run.search_mode}>
                    <td>
                      <strong>
                        {run.search_mode === "hybrid_rrf"
                          ? "Hybrid + RRF Reranking"
                          : "Hybrid Search (Fast)"}
                      </strong>
                    </td>
                    <td>{pct(run.avg_faithfulness)}</td>
                    <td className="danger-text">{pct(run.avg_hallucination_rate ?? 0)}</td>
                    <td>{pct(run.avg_answer_relevance)}</td>
                    <td>{pct(run.avg_context_precision)}</td>
                    <td>{pct(run.avg_context_recall)}</td>
                    <td>{run.avg_latency_ms} ms</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {/* 3. Live Routing & Audit Stats */}
        <div className="metrics-panel">
          <h3>Live Agentic Routing Summary (from SQLite Audit Log)</h3>
          <div className="audit-pills">
            <div className="audit-stat">
              <span>Total Queries</span>
              <strong>{audit.total_queries}</strong>
            </div>
            <div className="audit-stat">
              <span>Private KB</span>
              <strong>{audit.by_source.private_kb || 0}</strong>
            </div>
            <div className="audit-stat">
              <span>Web Search</span>
              <strong>{audit.by_source.web_search || 0}</strong>
            </div>
            <div className="audit-stat">
              <span>Direct Chat</span>
              <strong>{audit.by_source.direct || 0}</strong>
            </div>
          </div>
        </div>

        {/* 4. Per-Question Evaluation Breakdown */}
        {primaryRun && primaryRun.results.length > 0 && (
          <div className="metrics-panel">
            <h3>Per-Question Breakdown ({primaryRun.search_mode})</h3>
            <table className="metrics-table">
              <thead>
                <tr>
                  <th>Question</th>
                  <th>Source</th>
                  <th>Faithfulness</th>
                  <th>Hallucination</th>
                  <th>Relevance</th>
                  <th>Precision</th>
                  <th>Recall</th>
                  <th>Latency</th>
                </tr>
              </thead>
              <tbody>
                {primaryRun.results.map((row, idx) => (
                  <tr key={idx}>
                    <td>{row.question}</td>
                    <td>{row.source_used}</td>
                    <td>{pct(row.faithfulness)}</td>
                    <td className="danger-text">{pct(row.hallucination_rate ?? 0)}</td>
                    <td>{pct(row.answer_relevance)}</td>
                    <td>{pct(row.context_precision)}</td>
                    <td>{pct(row.context_recall)}</td>
                    <td>{row.latency_ms} ms</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {/* 5. Evaluation Dataset Editor */}
        <div className="metrics-panel">
          <h3>Evaluation Dataset ({dataset.length} test cases)</h3>
          <form className="eval-form" onSubmit={handleAddCase}>
            <input
              type="text"
              placeholder="Test question from your uploaded PDF..."
              value={newQuestion}
              onChange={(e) => setNewQuestion(e.target.value)}
              required
            />
            <input
              type="text"
              placeholder="Expected ground truth answer..."
              value={newTruth}
              onChange={(e) => setNewTruth(e.target.value)}
              required
            />
            <button type="submit" className="secondary-btn">
              + Add Case
            </button>
          </form>

          <div className="dataset-list">
            {dataset.map((item, idx) => (
              <div key={idx} className="dataset-item">
                <div>
                  <strong>Q: {item.question}</strong>
                  <div className="muted">Expected: {item.ground_truth}</div>
                </div>
                <button
                  type="button"
                  className="delete-case-btn"
                  onClick={() => handleDeleteCase(idx)}
                >
                  Remove
                </button>
              </div>
            ))}
          </div>
        </div>
      </section>
    </main>
  );
}
