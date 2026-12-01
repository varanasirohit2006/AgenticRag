import json
import logging
import re
import threading
import time
import uuid
from typing import Literal

from langchain_tavily import TavilySearch
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from app.core.config import get_settings
from app.rag.llm_factory import get_llm, invoke_multimodal
from app.rag.state import AgentState, EvidenceGrade, QueryVariations, RouteDecision
from app.rag.vectorstore import (
    get_hybrid_retriever,
    hydrate_documents,
    reciprocal_rank_fusion,
)

logger = logging.getLogger(__name__)
settings = get_settings()

_web_search = None
_THREAD_LOCK = threading.Lock()
_THREADS: dict[str, dict] = {}


class ThreadNotFoundError(Exception):
    pass


class ThreadExpiredError(Exception):
    pass


class ThreadAlreadyResumedError(Exception):
    pass


class ProviderMismatchError(Exception):
    pass


def llm(provider: str = "api", vision: bool = False):
    return get_llm(provider=provider, vision=vision)


def web_search_tool():
    global _web_search
    if _web_search is None:
        if not settings.tavily_api_key:
            raise RuntimeError("TAVILY_API_KEY is missing")
        _web_search = TavilySearch(
            tavily_api_key=settings.tavily_api_key,
            max_results=5,
            topic="general",
            include_answer=True,
            include_raw_content=False,
        )
    return _web_search


def add_trace(state: AgentState, message: str):
    return [*state.get("trace", []), message]


def _is_casual_greeting(text: str) -> bool:
    cleaned = re.sub(r"[^a-z\s]", "", text.lower()).strip()
    casual = {
        "hi",
        "hello",
        "hey",
        "hello good morning",
        "good morning",
        "good afternoon",
        "good evening",
        "thanks",
        "thank you",
        "thanks a lot",
        "how are you",
        "bye",
        "goodbye",
    }
    if cleaned in casual:
        return True
    return any(cleaned.startswith(prefix) and len(cleaned.split()) <= 5 for prefix in ("hi ", "hello ", "hey ", "good morning", "thanks"))


def _is_rate_limit_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "429" in msg or "rate_limit" in msg or "too many requests" in msg


def _structured_invoke(provider: str, schema_cls, prompt: str, fallback):
    try:
        structured = llm(provider).with_structured_output(schema_cls, method="json_mode")
        result = structured.invoke(prompt)
        if result is not None:
            return result
    except Exception as exc:
        if _is_rate_limit_error(exc):
            logger.warning("Rate limit hit (%s); using fallback without retry storm.", schema_cls.__name__)
            return fallback

    try:
        structured = llm(provider).with_structured_output(schema_cls)
        result = structured.invoke(prompt)
        if result is not None:
            return result
    except Exception as exc:
        if _is_rate_limit_error(exc):
            logger.warning("Rate limit hit (%s); using fallback without retry storm.", schema_cls.__name__)
            return fallback

    # Parse raw JSON response as a last resort before using fail-safe fallback
    try:
        raw = llm(provider).invoke(prompt).content
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            return schema_cls.model_validate(json.loads(match.group(0)))
    except Exception as exc:
        logger.warning("Structured output fallback used (%s): %s", schema_cls.__name__, exc)

    return fallback


def route_question(state: AgentState):
    provider = state.get("provider", "api")
    if _is_casual_greeting(state["question"]):
        return {
            "source_used": "direct",
            "trace": add_trace(state, f"Router ({provider.upper()}) → DIRECT"),
        }

    decision = _structured_invoke(
        provider,
        RouteDecision,
        f"""You route messages for OmniDoc, a multimodal PDF knowledge assistant.
Use kb for questions about uploaded PDFs, documents, diagrams, tables, technical topics, or factual queries.
Use direct ONLY for greetings, thanks, or casual chat that needs no knowledge base.
Question: {state['question']}
Return ONLY valid JSON: {{"route":"kb"}} or {{"route":"direct"}}.""",
        RouteDecision(route="kb"),
    )
    return {
        "source_used": decision.route,
        "trace": add_trace(state, f"Router ({provider.upper()}) → {decision.route.upper()}"),
    }


def route_after_router(state: AgentState) -> Literal["probe_kb", "direct_answer"]:
    return "probe_kb" if state["source_used"] == "kb" else "direct_answer"


def _grade_kb_docs(provider: str, question: str, docs) -> str:
    context = "\n\n".join(
        f"Source: {d.metadata.get('source', 'unknown')}\n{d.page_content[:900]}"
        for d in docs
    )
    if not context.strip():
        return "weak"

    grade = _structured_invoke(
        provider,
        EvidenceGrade,
        f"""You grade evidence for OmniDoc, a multimodal PDF knowledge assistant.
Question: {question}
Private KB evidence:
{context}
Return good if the evidence directly answers the question OR directly refutes/corrects a false premise in the question (for example, if the question assumes 0% overhead while the KB reports 20% overhead, or asks about experiments the KB states were not run).
Otherwise return weak. JSON: {{"grade":"good"}} or {{"grade":"weak"}}.""",
        EvidenceGrade(grade="weak"),  # Fail closed to weak on grader error
    )
    return grade.grade


def probe_kb(state: AgentState):
    """Run fast Hybrid Search first so search-mode picker only shows when KB has good evidence."""
    provider = state.get("provider", "api")
    docs = hydrate_documents(get_hybrid_retriever().invoke(state["current_query"])[: settings.top_k])

    if not docs:
        return {
            "fast_kb_docs": [],
            "kb_docs": [],
            "kb_grade": "weak",
            "trace": add_trace(state, "KB probe → 0 matching documents"),
        }

    grade = _grade_kb_docs(provider, state["question"], docs)
    return {
        "fast_kb_docs": docs if grade == "good" else [],
        "kb_docs": docs,
        "kb_grade": grade,
        "trace": add_trace(
            state,
            f"KB probe (Hybrid) → {len(docs)} chunks, grade {grade.upper()}",
        ),
    }


def after_probe(state: AgentState) -> Literal["choose_search_mode", "search_web"]:
    return "choose_search_mode" if state["kb_grade"] == "good" else "search_web"


def choose_search_mode(state: AgentState):
    """Pause with LangGraph interrupt once KB relevance is confirmed."""
    choice = interrupt(
        {
            "type": "search_mode",
            "question": state["question"],
            "message": (
                "Matching Knowledge Base documents were found. "
                "Is fast Hybrid Search okay, or do you want Hybrid Search + RRF Reranking for higher accuracy (takes more time)?"
            ),
            "options": [
                {
                    "id": "hybrid",
                    "label": "Hybrid Search (Fast)",
                    "description": "Vector + BM25 search — quick answer",
                },
                {
                    "id": "hybrid_rrf",
                    "label": "Hybrid Search + RRF Reranking (Accurate)",
                    "description": "Multi-query variations + Reciprocal Rank Fusion — takes longer",
                },
            ],
        }
    )

    if isinstance(choice, dict):
        mode = choice.get("search_mode", "hybrid")
    else:
        mode = choice if choice in ("hybrid", "hybrid_rrf") else "hybrid"

    label = "Hybrid + RRF Rerank" if mode == "hybrid_rrf" else "Hybrid Search"
    return {
        "search_mode": mode,
        "trace": add_trace(state, f"User selection → {label}"),
    }


def after_choose_search_mode(state: AgentState) -> Literal["generate_from_kb", "retrieve_kb"]:
    if state.get("search_mode") == "hybrid" and state.get("fast_kb_docs"):
        return "generate_from_kb"
    return "retrieve_kb"


def retrieve_kb(state: AgentState):
    provider = state.get("provider", "api")
    mode = state.get("search_mode") or "hybrid"
    query = state["current_query"]
    hybrid_retriever = get_hybrid_retriever()

    if mode == "hybrid_rrf":
        # 11_reciprocal_rank_fusion.py: generate query variations + RRF
        prompt = f"""Generate 3 different variations of this query that would help retrieve relevant documents:

Original query: {query}

Return valid JSON matching {{"queries": ["...", "...", "..."]}}."""
        response = _structured_invoke(
            provider,
            QueryVariations,
            prompt,
            QueryVariations(queries=[query]),
        )
        query_variations = response.queries[:3] if response.queries else [query]

        all_retrieval_results = []
        for q in query_variations:
            all_retrieval_results.append(hybrid_retriever.invoke(q))

        fused_results = reciprocal_rank_fusion(all_retrieval_results, k=60, verbose=False)
        docs = hydrate_documents([doc for doc, _score in fused_results[: settings.top_k]])
        return {
            "kb_docs": docs,
            "query_variations": query_variations,
            "trace": add_trace(
                state,
                f"Hybrid + RRF retrieval ({len(query_variations)} queries) → {len(docs)} chunks",
            ),
        }

    # 12_hybrid_search.ipynb: standard Hybrid Search (Vector + BM25)
    docs = hydrate_documents(hybrid_retriever.invoke(query)[: settings.top_k])
    return {
        "kb_docs": docs,
        "trace": add_trace(state, f"Hybrid KB retrieval → {len(docs)} chunks"),
    }


def grade_kb(state: AgentState):
    provider = state.get("provider", "api")
    grade = _grade_kb_docs(provider, state["question"], state["kb_docs"])

    # Never drop to Tavily if fast hybrid search already verified good KB evidence
    if grade == "weak" and state.get("fast_kb_docs"):
        return {
            "kb_docs": state["fast_kb_docs"],
            "kb_grade": "good",
            "trace": add_trace(state, "RRF evidence weak → kept verified Hybrid KB chunks"),
        }

    return {
        "kb_grade": grade,
        "trace": add_trace(state, f"KB evidence grade → {grade.upper()}"),
    }


def after_kb(state: AgentState) -> Literal["generate_from_kb", "search_web"]:
    return "generate_from_kb" if state["kb_grade"] == "good" else "search_web"


def search_web(state: AgentState):
    result = web_search_tool().invoke({"query": state["current_query"]})
    lines, citations = [], []
    if isinstance(result, dict):
        if result.get("answer"):
            lines.append("Search answer: " + result["answer"])
        for item in result.get("results", []):
            title, url, content = item.get("title", ""), item.get("url", ""), item.get("content", "")
            lines.append(f"Title: {title}\nURL: {url}\nContent: {content}")
            citations.append({"title": title or url, "url": url, "type": "web"})
    else:
        lines.append(str(result))
    return {
        "web_results": "\n\n".join(lines),
        "citations": citations,
        "source_used": "web",
        "trace": add_trace(state, "Web fallback → Tavily search"),
    }


def grade_web(state: AgentState):
    provider = state.get("provider", "api")
    if not (state.get("web_results") or "").strip():
        return {"web_grade": "weak", "trace": add_trace(state, "Web evidence grade → WEAK (empty)")}

    grade = _structured_invoke(
        provider,
        EvidenceGrade,
        f"""Question: {state['question']}
Web evidence:
{state['web_results']}
Return good ONLY if the web evidence explicitly discusses the exact topic or entity asked (not just generic keywords) and directly supports an answer; otherwise weak.
Return valid JSON like {{"grade":"good"}}.""",
        EvidenceGrade(grade="weak"),  # Fail closed to weak on grader error
    )
    return {
        "web_grade": grade.grade,
        "trace": add_trace(state, f"Web evidence grade → {grade.grade.upper()}"),
    }


def after_web(state: AgentState) -> Literal["generate_from_web", "rewrite_query", "insufficient"]:
    if state["web_grade"] == "good":
        return "generate_from_web"
    if state["retry_count"] < settings.max_retries:
        return "rewrite_query"
    return "insufficient"


def rewrite_query(state: AgentState):
    provider = state.get("provider", "api")
    rewritten = llm(provider).invoke(
        f"""Rewrite this question for better document knowledge retrieval and web search.
Preserve intent, add useful keywords, do not answer, return only the query.
Question: {state['question']}"""
    ).content.strip()
    return {
        "current_query": rewritten,
        "retry_count": state["retry_count"] + 1,
        "trace": add_trace(state, f"Query rewrite → {rewritten}"),
    }


def generate_final_answer(chunks, query: str, provider: str = "api") -> str:
    """Generate final answer using multimodal content + Tesseract OCR text."""
    prompt_text = f"""Based on the following documents, please answer this question: {query}

CONTENT TO ANALYZE:
"""
    has_images = False
    for i, chunk in enumerate(chunks):
        prompt_text += f"--- Document {i + 1} ---\n"
        if "original_content" in chunk.metadata and chunk.metadata["original_content"]:
            original_data = json.loads(chunk.metadata["original_content"])
            raw_text = original_data.get("raw_text", "")
            ocr_text = original_data.get("ocr_text", "")
            if raw_text:
                prompt_text += f"TEXT:\n{raw_text}\n\n"
            if ocr_text:
                prompt_text += f"IMAGE OCR TEXT:\n{ocr_text}\n\n"
            tables_html = original_data.get("tables_html", [])
            if tables_html:
                prompt_text += "TABLES:\n"
                for j, table in enumerate(tables_html):
                    prompt_text += f"Table {j + 1}:\n{table}\n\n"
        else:
            prompt_text += f"TEXT:\n{chunk.page_content}\n\n"
        prompt_text += "\n"

    prompt_text += """
Please provide a clear, comprehensive answer using ONLY the text, OCR text, tables, and images above.
- If the question contains a false premise or asks about results/work that the documents say was NOT performed, explicitly correct the premise using the documents.
- Do not invent numbers, mechanisms, or claims not present in the documents. Mention that the answer is based on the private knowledge base.
- If the documents don't contain sufficient information, say "I don't have enough information to answer that question based on the provided documents."

ANSWER:"""

    if provider == "local":
        message_content = [{"type": "text", "text": prompt_text}]
        for chunk in chunks:
            if "original_content" in chunk.metadata and chunk.metadata["original_content"]:
                original_data = json.loads(chunk.metadata["original_content"])
                for image_base64 in original_data.get("images_base64", []):
                    has_images = True
                    message_content.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"},
                        }
                    )
        if has_images:
            return invoke_multimodal(message_content, provider="local")

    return llm(provider).invoke(prompt_text).content


def _format_source_citation(doc) -> tuple[str, dict]:
    src = str(doc.metadata.get("source", "Private KB"))
    name = src.replace("\\", "/").split("/")[-1]
    raw_pages = doc.metadata.get("page_numbers") or []
    pages = [int(p) for p in raw_pages if str(p).isdigit()]

    if pages:
        page_label = f"p. {pages[0]}" if len(pages) == 1 else f"pp. {', '.join(str(p) for p in pages)}"
        title = f"{name} ({page_label})"
    else:
        title = name

    key = f"{name}:{','.join(str(p) for p in pages)}"
    return key, {"title": title, "url": "", "type": "private_kb", "page_numbers": pages}


def generate_from_kb(state: AgentState):
    provider = state.get("provider", "api")
    answer = generate_final_answer(state["kb_docs"], state["question"], provider=provider)
    citations = []
    seen = set()
    for d in state["kb_docs"]:
        key, cite = _format_source_citation(d)
        if key not in seen:
            seen.add(key)
            citations.append(cite)
    return {
        "answer": answer,
        "source_used": "private_kb",
        "citations": citations,
        "trace": add_trace(state, f"Answer generation → PRIVATE KB ({provider.upper()})"),
    }


def generate_from_web(state: AgentState):
    provider = state.get("provider", "api")
    answer = llm(provider).invoke(
        f"""You are OmniDoc, a multimodal knowledge assistant. The private knowledge base was insufficient.
Answer ONLY from the web evidence below.
- Clearly mention that this answer comes from external web search.
- Do NOT attribute findings from generic web pages to a specific named system/protocol unless the web evidence explicitly mentions that exact system/protocol.
- If a premise in the question is unconfirmed or contradicted by the evidence, say so clearly instead of guessing.
Question: {state['question']}

Web evidence:
{state['web_results']}"""
    ).content
    return {
        "answer": answer,
        "source_used": "web_search",
        "trace": add_trace(state, f"Answer generation → WEB SEARCH ({provider.upper()})"),
    }


def direct_answer(state: AgentState):
    provider = state.get("provider", "api")
    answer = llm(provider).invoke(f"Respond briefly and naturally to: {state['question']}").content
    return {
        "answer": answer,
        "source_used": "direct",
        "trace": add_trace(state, f"Direct response → no retrieval ({provider.upper()})"),
    }


def insufficient(state: AgentState):
    return {
        "answer": "I couldn't find enough reliable evidence in the uploaded knowledge base or external search to answer confidently. Please try rephrasing or uploading a relevant PDF.",
        "source_used": "insufficient_evidence",
        "trace": add_trace(state, "Stopped → insufficient reliable evidence"),
    }


def build_graph():
    graph = StateGraph(AgentState)
    for name, fn in {
        "route_question": route_question,
        "probe_kb": probe_kb,
        "choose_search_mode": choose_search_mode,
        "retrieve_kb": retrieve_kb,
        "grade_kb": grade_kb,
        "search_web": search_web,
        "grade_web": grade_web,
        "rewrite_query": rewrite_query,
        "generate_from_kb": generate_from_kb,
        "generate_from_web": generate_from_web,
        "direct_answer": direct_answer,
        "insufficient": insufficient,
    }.items():
        graph.add_node(name, fn)

    graph.add_edge(START, "route_question")
    graph.add_conditional_edges(
        "route_question",
        route_after_router,
        {"probe_kb": "probe_kb", "direct_answer": "direct_answer"},
    )
    graph.add_conditional_edges(
        "probe_kb",
        after_probe,
        {"choose_search_mode": "choose_search_mode", "search_web": "search_web"},
    )
    graph.add_conditional_edges(
        "choose_search_mode",
        after_choose_search_mode,
        {"generate_from_kb": "generate_from_kb", "retrieve_kb": "retrieve_kb"},
    )
    graph.add_edge("retrieve_kb", "grade_kb")
    graph.add_conditional_edges(
        "grade_kb",
        after_kb,
        {"generate_from_kb": "generate_from_kb", "search_web": "search_web"},
    )
    graph.add_edge("search_web", "grade_web")
    graph.add_conditional_edges(
        "grade_web",
        after_web,
        {
            "generate_from_web": "generate_from_web",
            "rewrite_query": "rewrite_query",
            "insufficient": "insufficient",
        },
    )
    graph.add_edge("rewrite_query", "retrieve_kb")
    graph.add_edge("generate_from_kb", END)
    graph.add_edge("generate_from_web", END)
    graph.add_edge("direct_answer", END)
    graph.add_edge("insufficient", END)
    return graph.compile(checkpointer=MemorySaver())


agent_graph = build_graph()


def _prune_expired_threads(now: float) -> None:
    ttl = settings.interrupt_ttl_seconds
    expired = [tid for tid, meta in _THREADS.items() if now - meta["created_at"] > ttl and meta["status"] != "pending"]
    for tid in expired:
        _THREADS.pop(tid, None)


def _normalize_provider(provider: str | None) -> Literal["api", "openrouter", "local"]:
    if provider == "local":
        return "local"
    if provider == "openrouter":
        return "openrouter"
    return "api"


def ask(question: str, provider: str = "api", thread_id: str | None = None) -> dict:
    tid = thread_id or str(uuid.uuid4())
    locked_provider = _normalize_provider(provider)
    config = {"configurable": {"thread_id": tid}}
    initial: AgentState = {
        "question": question,
        "current_query": question,
        "provider": locked_provider,
        "search_mode": "",
        "query_variations": [],
        "fast_kb_docs": [],
        "kb_docs": [],
        "web_results": "",
        "kb_grade": "",
        "web_grade": "",
        "answer": "",
        "source_used": "",
        "retry_count": 0,
        "trace": [],
        "citations": [],
    }
    result = agent_graph.invoke(initial, config=config)

    if "__interrupt__" in result and result["__interrupt__"]:
        interrupt_data = result["__interrupt__"][0].value
        snapshot = agent_graph.get_state(config)
        trace = snapshot.values.get("trace", []) if snapshot and snapshot.values else []
        with _THREAD_LOCK:
            now = time.time()
            _prune_expired_threads(now)
            _THREADS[tid] = {
                "created_at": now,
                "provider": locked_provider,
                "status": "pending",
            }
        return {
            "status": "interrupted",
            "thread_id": tid,
            "provider": locked_provider,
            "interrupt": interrupt_data,
            "trace": trace,
        }

    return {"status": "completed", "thread_id": tid, **result}


def resume_ask(
    thread_id: str,
    search_mode: str = "hybrid",
    provider: str | None = None,
) -> dict:
    with _THREAD_LOCK:
        now = time.time()
        _prune_expired_threads(now)
        entry = _THREADS.get(thread_id)
        if entry is None:
            raise ThreadNotFoundError("Unknown or expired conversation thread.")

        if entry["status"] == "completed":
            raise ThreadAlreadyResumedError("This interrupted turn was already resumed.")
        if entry["status"] == "in_flight":
            raise ThreadAlreadyResumedError("This interrupted turn is currently executing.")

        if now - entry["created_at"] > settings.interrupt_ttl_seconds:
            _THREADS.pop(thread_id, None)
            raise ThreadExpiredError("This search choice expired. Please ask your question again.")

        locked_provider = entry["provider"]
        if provider is not None and provider != locked_provider:
            raise ProviderMismatchError(
                f"Cannot switch provider from '{locked_provider}' to '{provider}' mid-turn."
            )

        entry["status"] = "in_flight"

    config = {"configurable": {"thread_id": thread_id}}
    try:
        result = agent_graph.invoke(
            Command(
                resume={
                    "search_mode": "hybrid_rrf" if search_mode == "hybrid_rrf" else "hybrid",
                }
            ),
            config=config,
        )
    except Exception:
        with _THREAD_LOCK:
            if thread_id in _THREADS:
                _THREADS[thread_id]["status"] = "pending"
        raise

    with _THREAD_LOCK:
        if thread_id in _THREADS:
            _THREADS[thread_id]["status"] = "completed"

    return {"status": "completed", "thread_id": thread_id, **result}
