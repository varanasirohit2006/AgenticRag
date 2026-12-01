export type ProviderMode = "api" | "local";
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
