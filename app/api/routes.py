import os
import uuid
from pathlib import Path
from typing import Literal
from fastapi import APIRouter, File, Form, Header, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.rag.vectorstore import add_documents
from app.rag.workflow import (
    ProviderMismatchError,
    ThreadAlreadyResumedError,
    ThreadExpiredError,
    ThreadNotFoundError,
    ask,
    resume_ask,
)
from app.services.audit import get_audit_summary, write_audit
from app.services.evaluation import load_eval_dataset, load_eval_results, run_evaluation, save_eval_dataset
from app.services.ingestion import SUPPORTED, ingest_pdf

router = APIRouter(prefix="/api")
settings = get_settings()


class ChatRequest(BaseModel):
    question: str = Field(min_length=2, max_length=3000)
    provider: Literal["api", "openrouter", "local"] = "api"
    thread_id: str | None = None


class ResumeRequest(BaseModel):
    thread_id: str = Field(min_length=1)
    search_mode: Literal["hybrid", "hybrid_rrf"] = "hybrid"
    provider: Literal["api", "openrouter", "local"] | None = None


class EvalCaseItem(BaseModel):
    question: str = Field(min_length=2, max_length=1000)
    ground_truth: str = Field(min_length=2, max_length=2000)


class EvaluateRequest(BaseModel):
    search_mode: Literal["hybrid", "hybrid_rrf", "both"] = "both"
    provider: Literal["api", "openrouter", "local"] = "api"
    cases: list[EvalCaseItem] | None = None


@router.get("/health")
def health():
    return {
        "status": "ok",
        "service": settings.app_name,
        "ollama_model": settings.ollama_model,
        "groq_model": settings.groq_model,
        "openrouter_model": settings.openrouter_model,
    }


@router.post("/chat")
def chat(payload: ChatRequest):
    try:
        result = ask(payload.question, provider=payload.provider, thread_id=payload.thread_id)
        if result["status"] == "interrupted":
            return {
                "status": "interrupted",
                "thread_id": result["thread_id"],
                "provider": result["provider"],
                "interrupt": result["interrupt"],
                "trace": result.get("trace", []),
            }

        write_audit(payload.question, result["source_used"], result.get("trace", []))
        return {
            "status": "completed",
            "thread_id": result["thread_id"],
            "answer": result["answer"],
            "source_used": result["source_used"],
            "trace": result.get("trace", []),
            "citations": result.get("citations", []),
            "rewritten_query": result.get("current_query", payload.question),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/chat/resume")
def chat_resume(payload: ResumeRequest):
    try:
        result = resume_ask(
            thread_id=payload.thread_id,
            search_mode=payload.search_mode,
            provider=payload.provider,
        )
        write_audit(result["question"], result["source_used"], result.get("trace", []))
        return {
            "status": "completed",
            "thread_id": result["thread_id"],
            "answer": result["answer"],
            "source_used": result["source_used"],
            "trace": result.get("trace", []),
            "citations": result.get("citations", []),
            "rewritten_query": result.get("current_query", result["question"]),
        }
    except ThreadNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ThreadAlreadyResumedError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ThreadExpiredError as exc:
        raise HTTPException(status_code=410, detail=str(exc)) from exc
    except ProviderMismatchError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/ingest")
async def ingest(
    file: UploadFile = File(...),
    provider: Literal["api", "openrouter", "local"] = Form("api"),
    x_admin_key: str = Header(default=""),
):
    if x_admin_key != settings.admin_api_key:
        raise HTTPException(status_code=401, detail="Invalid admin key")

    safe_name = Path(file.filename or "").name
    suffix = Path(safe_name).suffix.lower()
    if suffix not in SUPPORTED:
        raise HTTPException(status_code=400, detail="Only PDF (.pdf) files are supported.")

    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    dest = upload_dir / safe_name
    tmp_path = upload_dir / f".tmp_{uuid.uuid4().hex}_{safe_name}"

    try:
        tmp_path.write_bytes(await file.read())
        chunks = ingest_pdf(tmp_path, provider=provider, source_name=safe_name)
        if not chunks:
            raise HTTPException(
                status_code=422,
                detail="Could not extract any text, tables, or OCR content from this PDF.",
            )
        ids = add_documents(chunks)
        os.replace(tmp_path, dest)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"PDF ingestion failed: {exc}") from exc
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    return {
        "message": "PDF indexed with Multimodal RAG",
        "file": dest.name,
        "chunks": len(chunks),
        "ids_created": len(ids),
    }


@router.get("/metrics")
def metrics():
    return {
        "audit_summary": get_audit_summary(),
        "eval_results": load_eval_results(),
        "dataset": load_eval_dataset(),
    }


@router.post("/metrics/dataset")
def update_eval_dataset(cases: list[EvalCaseItem]):
    saved = save_eval_dataset([c.model_dump() for c in cases])
    return {"dataset": saved}


@router.post("/evaluate")
def evaluate_rag(payload: EvaluateRequest):
    try:
        cases = [c.model_dump() for c in payload.cases] if payload.cases else None
        eval_results = run_evaluation(
            search_mode=payload.search_mode,
            provider=payload.provider,
            cases=cases,
        )
        return {
            "audit_summary": get_audit_summary(),
            "eval_results": eval_results,
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Evaluation failed: {exc}") from exc
