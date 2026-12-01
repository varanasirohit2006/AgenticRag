import json
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from app.main import app
from app.rag import llm_factory, vectorstore, workflow
from app.services import audit, evaluation, ingestion


def test_reciprocal_rank_fusion():
    d1 = Document(page_content="VPN setup requires NovaSecure client.")
    d2 = Document(page_content="Passwords must be at least 14 characters.")
    d3 = Document(page_content="MFA is mandatory for VPN and email.")

    fused = vectorstore.reciprocal_rank_fusion([[d1, d2], [d2, d3]], k=60, verbose=False)
    assert fused[0][0].page_content == d2.page_content
    assert len(fused) == 3


def test_ensure_index_never_deletes_existing_index_on_dimension_mismatch(monkeypatch):
    deleted = []

    class FakePinecone:
        def __init__(self, api_key):
            self.api_key = api_key

        def list_indexes(self):
            return [{"name": "existing-index"}]

        def describe_index(self, _name):
            return {"dimension": 1536, "status": {"ready": True}}

        def delete_index(self, name):
            deleted.append(name)

    monkeypatch.setattr(vectorstore, "Pinecone", FakePinecone)
    monkeypatch.setattr(vectorstore.settings, "pinecone_api_key", "test-key")
    monkeypatch.setattr(vectorstore.settings, "pinecone_index_name", "existing-index")
    monkeypatch.setattr(vectorstore.settings, "embedding_model", "sentence-transformers/all-MiniLM-L6-v2")

    with pytest.raises(RuntimeError, match="dimension 1536"):
        vectorstore.ensure_index()

    assert deleted == []


def test_hybrid_retriever_uses_notebook12_k_counts_and_weights(monkeypatch, tmp_path):
    store_file = tmp_path / "store.json"
    store_file.write_text(
        json.dumps({"doc.pdf::chunk_1": {"page_content": "VPN instructions", "source": "doc.pdf"}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(vectorstore.settings, "multimodal_store_path", str(store_file))

    captured = {}

    class FakeVectorStore:
        def as_retriever(self, search_kwargs):
            captured["vector_search_kwargs"] = search_kwargs
            from langchain_core.retrievers import BaseRetriever

            class DummyRetriever(BaseRetriever):
                def _get_relevant_documents(self, query, *, run_manager):
                    return []

            return DummyRetriever()

    monkeypatch.setattr(vectorstore, "get_vectorstore", lambda: FakeVectorStore())
    hybrid = vectorstore.get_hybrid_retriever()

    assert captured["vector_search_kwargs"] == {"k": 2}
    assert hybrid.retrievers[1].k == 3
    assert hybrid.weights == [0.7, 0.3]


def test_add_documents_keeps_indexes_synced_and_atomic(monkeypatch, tmp_path):
    store_file = tmp_path / "store.json"
    monkeypatch.setattr(vectorstore.settings, "multimodal_store_path", str(store_file))

    # 1. Failed Pinecone write must NOT pollute local BM25 store
    class FailingStore:
        def add_documents(self, docs, ids=None):
            raise RuntimeError("Pinecone unavailable")

    monkeypatch.setattr(vectorstore, "get_vectorstore", lambda: FailingStore())
    with pytest.raises(RuntimeError, match="Pinecone unavailable"):
        vectorstore.add_documents([Document(page_content="chunk A", metadata={"source": "a.pdf"})])
    assert not store_file.exists()

    # 2. Re-uploading same source replaces old chunks and deletes stale Pinecone IDs
    deleted_calls = []

    class FakeIndex:
        def delete(self, ids, namespace):
            deleted_calls.append((ids, namespace))

    class WorkingStore:
        _index = FakeIndex()

        def add_documents(self, docs, ids=None):
            return ids

    monkeypatch.setattr(vectorstore, "get_vectorstore", lambda: WorkingStore())

    first_ids = vectorstore.add_documents(
        [
            Document(page_content="old 1", metadata={"source": "a.pdf", "chunk_id": "a.pdf::chunk_1"}),
            Document(page_content="old 2", metadata={"source": "a.pdf", "chunk_id": "a.pdf::chunk_2"}),
        ]
    )
    assert first_ids == ["a.pdf::chunk_1", "a.pdf::chunk_2"]

    second_ids = vectorstore.add_documents(
        [Document(page_content="new 1", metadata={"source": "a.pdf", "chunk_id": "a.pdf::chunk_1"})]
    )
    assert second_ids == ["a.pdf::chunk_1"]
    saved = json.loads(store_file.read_text(encoding="utf-8"))
    assert list(saved.keys()) == ["a.pdf::chunk_1"]
    assert deleted_calls == [(["a.pdf::chunk_2"], vectorstore.settings.pinecone_namespace)]


def test_tesseract_ocr_fallback_and_page_citations(monkeypatch):
    class Table:
        def __init__(self, text, html):
            self.text = text
            self.metadata = SimpleNamespace(text_as_html=html, page_number=4)

    class Image:
        def __init__(self, b64):
            self.metadata = SimpleNamespace(image_base64=b64, page_number=4)

    chunk = SimpleNamespace(
        text="Figure caption text",
        metadata=SimpleNamespace(page_number=4, orig_elements=[Table("t", "<table></table>"), Image("imgb64")]),
    )

    content = ingestion.separate_content_types(chunk)
    assert content["page_numbers"] == [4]
    assert content["images"] == ["imgb64"]

    monkeypatch.setattr(ingestion, "extract_ocr_from_images", lambda _imgs: "[Image 1 OCR]\nError code E-402")
    monkeypatch.setattr(ingestion, "get_llm", lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("offline")))

    docs = ingestion.summarise_chunks([chunk], source_name="guide.pdf", provider="api")
    assert len(docs) == 1
    assert "Error code E-402" in docs[0].page_content
    assert "[Contains 1 image(s)]" not in docs[0].page_content
    assert docs[0].metadata["page_numbers"] == [4]


def test_grader_fails_closed_on_error(monkeypatch):
    class BrokenLLM:
        def with_structured_output(self, *_args, **_kwargs):
            raise RuntimeError("structured failed")

        def invoke(self, _prompt):
            raise RuntimeError("llm failed")

    monkeypatch.setattr(workflow, "llm", lambda *_args, **_kwargs: BrokenLLM())

    unrelated_doc = Document(page_content="VPN setup requires NovaSecure.", metadata={"source": "it.pdf"})
    assert workflow._grade_kb_docs("local", "What is the password policy?", [unrelated_doc]) == "weak"


def test_greeting_skips_interrupt_and_zero_kb_goes_to_web(monkeypatch, tmp_path):
    monkeypatch.setattr(vectorstore.settings, "audit_db_path", str(tmp_path / "audit.db"))
    audit.init_db()

    class GreetingAndWebLLM:
        def with_structured_output(self, schema_cls, **_kwargs):
            class FakeStruct:
                def invoke(self, _prompt):
                    if schema_cls.__name__ == "RouteDecision":
                        return workflow.RouteDecision(route="kb")
                    if schema_cls.__name__ == "EvidenceGrade":
                        return workflow.EvidenceGrade(grade="good")
                    return None

            return FakeStruct()

        def invoke(self, prompt):
            if "Respond briefly" in str(prompt):
                return SimpleNamespace(content="Good morning! How can I help?")
            return SimpleNamespace(content="External Teams outage answer.")

    class EmptyRetriever:
        def invoke(self, _query):
            return []

    class FakeTavily:
        def invoke(self, _payload):
            return {"answer": "No outage", "results": [{"title": "Status", "url": "https://example.com", "content": "OK"}]}

    monkeypatch.setattr(workflow, "llm", lambda *_args, **_kwargs: GreetingAndWebLLM())
    monkeypatch.setattr(workflow, "get_hybrid_retriever", lambda: EmptyRetriever())
    monkeypatch.setattr(workflow, "web_search_tool", lambda: FakeTavily())

    client = TestClient(app)

    # 1. Greeting must NOT trigger interrupt picker
    res_greet = client.post("/api/chat", json={"question": "Hello, good morning!", "provider": "local"})
    assert res_greet.status_code == 200
    assert res_greet.json()["status"] == "completed"
    assert res_greet.json()["source_used"] == "direct"

    # 2. Zero matching KB docs must NOT show search picker; goes straight to web
    res_web = client.post("/api/chat", json={"question": "Latest Teams outage guidance?", "provider": "local"})
    assert res_web.status_code == 200
    assert res_web.json()["status"] == "completed"
    assert res_web.json()["source_used"] == "web_search"


def test_interrupt_rrf_fallback_provider_lock_and_resume_errors(monkeypatch, tmp_path):
    db_path = tmp_path / "audit.db"
    store_file = tmp_path / "store.json"
    monkeypatch.setattr(vectorstore.settings, "multimodal_store_path", str(store_file))
    monkeypatch.setattr(vectorstore.settings, "audit_db_path", str(db_path))
    monkeypatch.setattr(workflow.settings, "audit_db_path", str(db_path))
    audit.init_db()
    workflow._THREADS.clear()

    good_doc = Document(
        page_content="Company passwords must be at least 14 characters.",
        metadata={"source": "handbook.pdf", "chunk_id": "c1", "page_numbers": [2]},
    )

    class ProbeGoodRrfWeakLLM:
        def with_structured_output(self, schema_cls, **_kwargs):
            class FakeStruct:
                def invoke(self, prompt):
                    if schema_cls.__name__ == "RouteDecision":
                        return workflow.RouteDecision(route="kb")
                    if schema_cls.__name__ == "QueryVariations":
                        return workflow.QueryVariations(queries=["password rules", "password length"])
                    if schema_cls.__name__ == "EvidenceGrade":
                        if "14 characters" in str(prompt):
                            return workflow.EvidenceGrade(grade="good")
                        return workflow.EvidenceGrade(grade="weak")
                    return None

            return FakeStruct()

        def invoke(self, _prompt):
            return SimpleNamespace(content="Passwords must be at least 14 characters.")

    class FlipFlopRetriever:
        def __init__(self):
            self.calls = 0

        def invoke(self, _query):
            self.calls += 1
            if self.calls == 1:
                return [good_doc]
            return [Document(page_content="Unrelated cafeteria menu", metadata={"source": "menu.pdf"})]

    monkeypatch.setattr(workflow, "llm", lambda *_args, **_kwargs: ProbeGoodRrfWeakLLM())
    monkeypatch.setattr(workflow, "get_hybrid_retriever", lambda: FlipFlopRetriever())

    client = TestClient(app)

    # Unknown thread returns 404
    assert client.post("/api/chat/resume", json={"thread_id": "missing", "search_mode": "hybrid"}).status_code == 404

    res1 = client.post("/api/chat", json={"question": "What is the password policy?", "provider": "local"})
    assert res1.status_code == 200
    body1 = res1.json()
    assert body1["status"] == "interrupted"
    tid = body1["thread_id"]

    # Switching provider mid-turn returns 400
    mismatch = client.post(
        "/api/chat/resume",
        json={"thread_id": tid, "search_mode": "hybrid_rrf", "provider": "api"},
    )
    assert mismatch.status_code == 400

    # Valid resume with RRF falls back to verified fast Hybrid doc instead of going to Tavily
    res2 = client.post(
        "/api/chat/resume",
        json={"thread_id": tid, "search_mode": "hybrid_rrf", "provider": "local"},
    )
    assert res2.status_code == 200
    body2 = res2.json()
    assert body2["source_used"] == "private_kb"
    assert body2["citations"][0]["title"] == "handbook.pdf (p. 2)"

    # Repeating resume returns 409 and does NOT add a second audit entry
    dup = client.post(
        "/api/chat/resume",
        json={"thread_id": tid, "search_mode": "hybrid_rrf", "provider": "local"},
    )
    assert dup.status_code == 409

    con = sqlite3.connect(db_path)
    count = con.execute("SELECT COUNT(*) FROM query_audit").fetchone()[0]
    con.close()
    assert count == 1

    # Expired thread returns 410
    workflow._THREADS["expired-tid"] = {
        "created_at": time.time() - 5000,
        "provider": "local",
        "status": "pending",
    }
    expired_res = client.post(
        "/api/chat/resume",
        json={"thread_id": "expired-tid", "search_mode": "hybrid", "provider": "local"},
    )
    assert expired_res.status_code == 410


def test_ingest_rejects_non_pdf_and_preserves_existing_file_on_failure(monkeypatch, tmp_path):
    monkeypatch.setattr("app.api.routes.settings.upload_dir", str(tmp_path))
    monkeypatch.setattr("app.api.routes.settings.admin_api_key", "test-admin-key")
    existing = tmp_path / "policy.pdf"
    existing.write_bytes(b"%PDF-1.4 valid original")

    monkeypatch.setattr("app.api.routes.ingest_pdf", lambda *_args, **_kwargs: (_ for _ in ()).throw(ValueError("corrupt pdf")))

    client = TestClient(app)

    res_txt = client.post(
        "/api/ingest",
        headers={"X-Admin-Key": "test-admin-key"},
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert res_txt.status_code == 400

    res_bad_pdf = client.post(
        "/api/ingest",
        headers={"X-Admin-Key": "test-admin-key"},
        files={"file": ("policy.pdf", b"not-a-real-pdf", "application/pdf")},
    )
    assert res_bad_pdf.status_code == 500
    assert existing.read_bytes() == b"%PDF-1.4 valid original"

    monkeypatch.setattr("app.api.routes.ingest_pdf", lambda *_args, **_kwargs: [])
    res_empty = client.post(
        "/api/ingest",
        headers={"X-Admin-Key": "test-admin-key"},
        files={"file": ("policy.pdf", b"%PDF-1.4 empty", "application/pdf")},
    )
    assert res_empty.status_code == 422
    assert existing.read_bytes() == b"%PDF-1.4 valid original"
    assert not any(p.name.startswith(".tmp_") for p in tmp_path.iterdir())


def test_metrics_and_evaluation_endpoints(monkeypatch, tmp_path):
    db_path = tmp_path / "audit.db"
    dataset_path = tmp_path / "eval_dataset.json"
    results_path = tmp_path / "eval_results.json"

    monkeypatch.setattr(audit.settings, "audit_db_path", str(db_path))
    monkeypatch.setattr(evaluation.settings, "eval_dataset_path", str(dataset_path))
    monkeypatch.setattr(evaluation.settings, "eval_results_path", str(results_path))
    audit.init_db()
    audit.write_audit("Hello", "direct", ["Router -> DIRECT"])

    client = TestClient(app)

    # Save custom dataset
    save_res = client.post(
        "/api/metrics/dataset",
        json=[{"question": "Where is NovaCore HQ?", "ground_truth": "Bengaluru, India"}],
    )
    assert save_res.status_code == 200
    assert len(save_res.json()["dataset"]) == 1

    # Mock ask, resume_ask, judge LLM, and embeddings for evaluation run
    monkeypatch.setattr(
        evaluation,
        "ask",
        lambda q, provider="api": {"status": "interrupted", "thread_id": "t-eval"},
    )
    monkeypatch.setattr(
        evaluation,
        "resume_ask",
        lambda tid, search_mode="hybrid", provider="api": {
            "status": "completed",
            "answer": "NovaCore is headquartered in Bengaluru, India.",
            "source_used": "private_kb",
            "kb_docs": [Document(page_content="Headquarters: Bengaluru, India")],
        },
    )
    monkeypatch.setattr(
        evaluation,
        "_judge_rag_scores",
        lambda *_args, **_kwargs: evaluation.JudgeScores(
            faithfulness=0.95,
            hallucination_rate=0.05,
            context_precision=0.9,
            context_recall=1.0,
        ),
    )
    monkeypatch.setattr(evaluation, "_compute_answer_relevance", lambda *_args: 0.92)

    eval_res = client.post("/api/evaluate", json={"search_mode": "both", "provider": "api"})
    assert eval_res.status_code == 200
    body = eval_res.json()
    assert body["audit_summary"]["total_queries"] == 1
    assert "hybrid" in body["eval_results"]["runs"]
    assert "hybrid_rrf" in body["eval_results"]["runs"]
    assert body["eval_results"]["runs"]["hybrid_rrf"]["avg_faithfulness"] == 0.95
    assert body["eval_results"]["runs"]["hybrid_rrf"]["avg_hallucination_rate"] == 0.05

    # GET /api/metrics returns saved results
    get_res = client.get("/api/metrics")
    assert get_res.status_code == 200
    assert get_res.json()["eval_results"] is not None


def test_openrouter_llm_factory(monkeypatch):
    monkeypatch.setattr(llm_factory.settings, "openrouter_api_key", "sk-or-test")
    monkeypatch.setattr(llm_factory.settings, "openrouter_model", "openrouter/free")

    captured = {}

    class FakeChatOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(llm_factory, "ChatOpenAI", FakeChatOpenAI)
    llm_factory.get_llm(provider="openrouter")
    assert captured["model"] == "openrouter/free"
    assert captured["base_url"] == "https://openrouter.ai/api/v1"
    assert captured["api_key"] == "sk-or-test"
