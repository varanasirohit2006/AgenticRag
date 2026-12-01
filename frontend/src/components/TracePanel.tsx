interface TracePanelProps {
  trace: string[];
  sourceUsed: string;
}

export function TracePanel({ trace, sourceUsed }: TracePanelProps) {
  return (
    <aside className="trace-panel">
      <h2>Agent Trace</h2>
      <p className="muted">Watch LangGraph decisions while the request runs.</p>

      <div className="trace-list">
        {trace.length === 0 ? (
          <div className="empty">No request yet.</div>
        ) : (
          trace.map((item, index) => (
            <div key={index} className="trace-item">
              {item}
            </div>
          ))
        )}
      </div>

      <div className="source-box">
        <span>Final Source</span>
        <strong>{sourceUsed || "—"}</strong>
      </div>
    </aside>
  );
}
