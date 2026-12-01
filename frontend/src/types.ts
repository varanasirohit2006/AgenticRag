export type ProviderMode = "api" | "openrouter" | "local";
export type SearchMode = "hybrid" | "hybrid_rrf";

export interface Citation {
  title: string;
  url: string;
  type: string;
}

export interface SearchOption {
  id: SearchMode;
  label: string;
  description: string;
}

export interface InterruptPrompt {
  type: string;
  question: string;
  message: string;
  options: SearchOption[];
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  text: string;
  sourceUsed?: string;
  citations?: Citation[];
}

export interface ChatApiResponse {
  status: "completed" | "interrupted";
  thread_id: string;
  provider?: ProviderMode;
  answer?: string;
  source_used?: string;
  trace?: string[];
  citations?: Citation[];
  rewritten_query?: string;
  interrupt?: InterruptPrompt;
}

export interface UploadResponse {
  message: string;
  file: string;
  chunks: number;
  ids_created: number;
}

export interface EvalCase {
  question: string;
  ground_truth: string;
}

export interface EvalQuestionResult {
  question: string;
  ground_truth: string;
  answer: string;
  source_used: string;
  latency_ms: number;
  faithfulness: number;
  hallucination_rate: number;
  answer_relevance: number;
  context_precision: number;
  context_recall: number;
}

export interface EvalModeSummary {
  search_mode: string;
  cases_count: number;
  avg_faithfulness: number;
  avg_hallucination_rate: number;
  avg_answer_relevance: number;
  avg_context_precision: number;
  avg_context_recall: number;
  avg_latency_ms: number;
  results: EvalQuestionResult[];
}

export interface EvalResultsPayload {
  evaluated_at: string;
  provider: ProviderMode;
  runs: Record<string, EvalModeSummary>;
}

export interface AuditSummary {
  total_queries: number;
  by_source: Record<string, number>;
}

export interface MetricsApiResponse {
  audit_summary: AuditSummary;
  eval_results: EvalResultsPayload | null;
  dataset: EvalCase[];
}
