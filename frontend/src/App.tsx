import { useState } from "react";
import { resumeChat, sendChat } from "./api";
import { ChatPanel } from "./components/ChatPanel";
import { MetricsPage } from "./components/MetricsPage";
import { ActivePage, Sidebar } from "./components/Sidebar";
import { TracePanel } from "./components/TracePanel";
import { UploadModal } from "./components/UploadModal";
import {
  ChatMessage,
  InterruptPrompt,
  ProviderMode,
  SearchMode,
} from "./types";

const INITIAL_MESSAGE: ChatMessage = {
  id: "welcome",
  role: "assistant",
  text: "Welcome to OmniDoc Agentic RAG! Upload any PDF (with text, tables, or scanned photos) and ask a question, or ask anything that needs live web search.",
};

export default function App() {
  const [activePage, setActivePage] = useState<ActivePage>("chat");
  const [provider, setProvider] = useState<ProviderMode>("api");
  const [messages, setMessages] = useState<ChatMessage[]>([INITIAL_MESSAGE]);
  const [trace, setTrace] = useState<string[]>([]);
  const [sourceUsed, setSourceUsed] = useState<string>("—");
  const [isLoading, setIsLoading] = useState(false);
  const [isUploadOpen, setIsUploadOpen] = useState(false);

  // LangGraph human-in-the-loop interrupt state
  const [threadId, setThreadId] = useState<string | null>(null);
  const [lockedProvider, setLockedProvider] = useState<ProviderMode | null>(null);
  const [pendingInterrupt, setPendingInterrupt] =
    useState<InterruptPrompt | null>(null);

  async function handleSendQuestion(question: string) {
    const userMessage: ChatMessage = {
      id: `${Date.now()}-user`,
      role: "user",
      text: question,
    };

    setMessages((prev) => [...prev, userMessage]);
    setTrace(["Running LangGraph workflow..."]);
    setSourceUsed("Running");
    setIsLoading(true);

    try {
      const data = await sendChat(question, provider);

      if (data.status === "interrupted" && data.interrupt) {
        setThreadId(data.thread_id);
        setLockedProvider(data.provider || provider);
        setPendingInterrupt(data.interrupt);
        setTrace(data.trace || ["Waiting for search mode choice..."]);
        setSourceUsed("Waiting for user choice");
        return;
      }

      const assistantMessage: ChatMessage = {
        id: `${Date.now()}-ai`,
        role: "assistant",
        text: data.answer || "",
        sourceUsed: data.source_used,
        citations: data.citations || [],
      };
      setMessages((prev) => [...prev, assistantMessage]);
      setTrace(data.trace || []);
      setSourceUsed(data.source_used || "completed");
    } catch (error) {
      const msg = error instanceof Error ? error.message : "Request failed";
      setMessages((prev) => [
        ...prev,
        { id: `${Date.now()}-err`, role: "assistant", text: `Error: ${msg}` },
      ]);
      setTrace(["Request failed"]);
      setSourceUsed("Error");
    } finally {
      setIsLoading(false);
    }
  }

  async function handleSelectSearchMode(mode: SearchMode) {
    if (!threadId) return;

    const turnProvider = lockedProvider || provider;
    setIsLoading(true);
    setTrace((prev) => [
      ...prev,
      mode === "hybrid_rrf"
        ? "Resuming with Hybrid Search + RRF Reranking..."
        : "Resuming with Hybrid Search...",
    ]);

    try {
      const data = await resumeChat(threadId, mode, turnProvider);
      setPendingInterrupt(null);
      setThreadId(null);
      setLockedProvider(null);

      const assistantMessage: ChatMessage = {
        id: `${Date.now()}-ai`,
        role: "assistant",
        text: data.answer || "",
        sourceUsed: data.source_used,
        citations: data.citations || [],
      };
      setMessages((prev) => [...prev, assistantMessage]);
      setTrace(data.trace || []);
      setSourceUsed(data.source_used || "completed");
    } catch (error) {
      const msg = error instanceof Error ? error.message : "Resume failed";
      setPendingInterrupt(null);
      setThreadId(null);
      setLockedProvider(null);
      setMessages((prev) => [
        ...prev,
        { id: `${Date.now()}-err`, role: "assistant", text: `Error: ${msg}` },
      ]);
      setTrace(["Resume failed"]);
      setSourceUsed("Error");
    } finally {
      setIsLoading(false);
    }
  }

  return (
    <div className={activePage === "metrics" ? "shell shell-wide" : "shell"}>
      <Sidebar
        activePage={activePage}
        provider={lockedProvider || provider}
        isProviderLocked={Boolean(pendingInterrupt) || isLoading}
        onChangePage={setActivePage}
        onChangeProvider={setProvider}
        onOpenUpload={() => setIsUploadOpen(true)}
      />

      {activePage === "chat" ? (
        <>
          <ChatPanel
            messages={messages}
            isLoading={isLoading}
            pendingInterrupt={pendingInterrupt}
            onSendQuestion={handleSendQuestion}
            onSelectSearchMode={handleSelectSearchMode}
          />
          <TracePanel trace={trace} sourceUsed={sourceUsed} />
        </>
      ) : (
        <MetricsPage provider={provider} />
      )}

      <UploadModal
        isOpen={isUploadOpen}
        provider={provider}
        onClose={() => setIsUploadOpen(false)}
      />
    </div>
  );
}
