import {
  ChatApiResponse,
  EvalCase,
  MetricsApiResponse,
  ProviderMode,
  SearchMode,
  UploadResponse,
} from "./types";

export async function sendChat(
  question: string,
  provider: ProviderMode
): Promise<ChatApiResponse> {
  const response = await fetch("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, provider }),
  });

  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.detail || "Chat request failed");
  }
  return data;
}

export async function resumeChat(
  threadId: string,
  searchMode: SearchMode,
  provider: ProviderMode
): Promise<ChatApiResponse> {
  const response = await fetch("/api/chat/resume", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      thread_id: threadId,
      search_mode: searchMode,
      provider,
    }),
  });

  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.detail || "Resume request failed");
  }
  return data;
}

export async function uploadPdf(
  file: File,
  adminKey: string,
  provider: ProviderMode
): Promise<UploadResponse> {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("provider", provider);

  const response = await fetch("/api/ingest", {
    method: "POST",
    headers: { "X-Admin-Key": adminKey },
    body: formData,
  });

  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.detail || "Upload failed");
  }
  return data;
}

export async function fetchMetrics(): Promise<MetricsApiResponse> {
  const response = await fetch("/api/metrics");
  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.detail || "Failed to load metrics");
  }
  return data;
}

export async function runEvaluation(
  searchMode: "hybrid" | "hybrid_rrf" | "both",
  provider: ProviderMode
): Promise<MetricsApiResponse> {
  const response = await fetch("/api/evaluate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ search_mode: searchMode, provider }),
  });

  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.detail || "Evaluation failed");
  }
  return data;
}

export async function saveEvalDataset(
  cases: EvalCase[]
): Promise<{ dataset: EvalCase[] }> {
  const response = await fetch("/api/metrics/dataset", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(cases),
  });

  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.detail || "Failed to save test cases");
  }
  return data;
}
