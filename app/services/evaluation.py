import json
import math
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import List

from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.rag.llm_factory import get_llm
from app.rag.vectorstore import get_embeddings
from app.rag.workflow import ask, resume_ask

settings = get_settings()


class JudgeScores(BaseModel):
    faithfulness: float = Field(ge=0.0, le=1.0)
    hallucination_rate: float = Field(ge=0.0, le=1.0)
    context_precision: float = Field(ge=0.0, le=1.0)
    context_recall: float = Field(ge=0.0, le=1.0)


def load_eval_dataset() -> List[dict]:
    path = Path(settings.eval_dataset_path)
    if not path.exists():
        return []
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []


def save_eval_dataset(cases: List[dict]) -> List[dict]:
    path = Path(settings.eval_dataset_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cleaned = [
        {
            "question": str(c.get("question", "")).strip(),
            "ground_truth": str(c.get("ground_truth", "")).strip(),
        }
        for c in cases
        if str(c.get("question", "")).strip() and str(c.get("ground_truth", "")).strip()
    ]
    path.write_text(json.dumps(cleaned, indent=2, ensure_ascii=False), encoding="utf-8")
    return cleaned


def load_eval_results() -> dict | None:
    path = Path(settings.eval_results_path)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _save_eval_results(data: dict) -> None:
    path = Path(settings.eval_results_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _clamp(value: float) -> float:
    return round(max(0.0, min(1.0, float(value))), 3)


def _cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return _clamp(dot / (norm_a * norm_b))


def _token_overlap(text_a: str, text_b: str) -> float:
    words_a = set(re.findall(r"[a-z0-9]+", text_a.lower()))
    words_b = set(re.findall(r"[a-z0-9]+", text_b.lower()))
    if not words_a or not words_b:
        return 0.0
    return _clamp(len(words_a & words_b) / len(words_a))


def _judge_rag_scores(
    question: str,
    answer: str,
    contexts: List[str],
    ground_truth: str,
    provider: str,
) -> JudgeScores:
    joined_contexts = "\n\n".join(f"[Chunk {i + 1}] {c[:700]}" for i, c in enumerate(contexts))
    if not joined_contexts.strip():
        return JudgeScores(
            faithfulness=0.0,
            hallucination_rate=1.0 if answer.strip() else 0.0,
            context_precision=0.0,
            context_recall=0.0,
        )

    prompt = f"""You are a strict RAG evaluator. Score the following from 0.0 to 1.0:
1. faithfulness: Fraction of facts in Answer that are directly supported by Retrieved Contexts.
2. hallucination_rate: Fraction of Answer containing fabricated claims, ungrounded numbers, or agreeing with a false premise unsupported by Retrieved Contexts (0.0 = no hallucination, 1.0 = completely hallucinated).
3. context_precision: Fraction of Retrieved Contexts that are relevant to Question and Ground Truth.
4. context_recall: Fraction of facts in Ground Truth present in Retrieved Contexts.

Question: {question}
Ground Truth: {ground_truth}
Answer: {answer}
Retrieved Contexts:
{joined_contexts}

Return ONLY valid JSON: {{"faithfulness": 0.9, "hallucination_rate": 0.1, "context_precision": 0.85, "context_recall": 0.9}}"""

    llm = get_llm(provider=provider, vision=False)
    for attempt in ("json_mode", "default", "raw"):
        try:
            if attempt == "json_mode":
                return llm.with_structured_output(JudgeScores, method="json_mode").invoke(prompt)
            if attempt == "default":
                return llm.with_structured_output(JudgeScores).invoke(prompt)
            raw = llm.invoke(prompt).content
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if match:
                return JudgeScores.model_validate(json.loads(match.group(0)))
        except Exception as exc:
            msg = str(exc).lower()
            if "429" in msg or "rate_limit" in msg or "too many requests" in msg:
                break
            continue

    # Deterministic fallback if judge LLM fails
    faith = _token_overlap(answer, joined_contexts)
    return JudgeScores(
        faithfulness=faith,
        hallucination_rate=_clamp(1.0 - faith),
        context_precision=_token_overlap(ground_truth, joined_contexts),
        context_recall=_token_overlap(ground_truth, joined_contexts),
    )


def _compute_answer_relevance(question: str, answer: str) -> float:
    if not answer.strip():
        return 0.0
    try:
        emb = get_embeddings()
        return _cosine_similarity(emb.embed_query(question), emb.embed_query(answer))
    except Exception:
        return _token_overlap(question, answer)


def _run_single_mode(cases: List[dict], search_mode: str, provider: str) -> dict:
    rows = []
    for idx, item in enumerate(cases):
        if provider != "local" and idx > 0:
            time.sleep(1.5)

        question = item["question"]
        ground_truth = item["ground_truth"]

        start = time.perf_counter()
        result = ask(question, provider=provider)
        if result["status"] == "interrupted":
            result = resume_ask(result["thread_id"], search_mode=search_mode, provider=provider)
        latency_ms = round((time.perf_counter() - start) * 1000)

        answer = result.get("answer", "")
        source_used = result.get("source_used", "unknown")
        kb_docs = result.get("kb_docs") or []
        if kb_docs:
            contexts = [d.page_content for d in kb_docs]
        elif result.get("web_results"):
            contexts = [result["web_results"]]
        else:
            contexts = []

        judge = _judge_rag_scores(question, answer, contexts, ground_truth, provider)
        answer_relevance = _compute_answer_relevance(question, answer)

        rows.append(
            {
                "question": question,
                "ground_truth": ground_truth,
                "answer": answer,
                "source_used": source_used,
                "latency_ms": latency_ms,
                "faithfulness": _clamp(judge.faithfulness),
                "hallucination_rate": _clamp(judge.hallucination_rate),
                "answer_relevance": _clamp(answer_relevance),
                "context_precision": _clamp(judge.context_precision),
                "context_recall": _clamp(judge.context_recall),
            }
        )

    count = len(rows) or 1
    summary = {
        "search_mode": search_mode,
        "cases_count": len(rows),
        "avg_faithfulness": _clamp(sum(r["faithfulness"] for r in rows) / count),
        "avg_hallucination_rate": _clamp(sum(r["hallucination_rate"] for r in rows) / count),
        "avg_answer_relevance": _clamp(sum(r["answer_relevance"] for r in rows) / count),
        "avg_context_precision": _clamp(sum(r["context_precision"] for r in rows) / count),
        "avg_context_recall": _clamp(sum(r["context_recall"] for r in rows) / count),
        "avg_latency_ms": round(sum(r["latency_ms"] for r in rows) / count),
        "results": rows,
    }
    return summary


def run_evaluation(
    search_mode: str = "both",
    provider: str = "api",
    cases: List[dict] | None = None,
) -> dict:
    eval_cases = cases if cases is not None else load_eval_dataset()
    if not eval_cases:
        raise ValueError("Evaluation dataset is empty. Add at least one question and ground truth.")

    modes = ["hybrid", "hybrid_rrf"] if search_mode == "both" else [search_mode]
    runs = {mode: _run_single_mode(eval_cases, mode, provider) for mode in modes}

    payload = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "provider": provider,
        "runs": runs,
    }
    _save_eval_results(payload)
    return payload
