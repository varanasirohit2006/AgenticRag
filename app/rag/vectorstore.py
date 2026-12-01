import json
import time
from collections import defaultdict
from pathlib import Path
from typing import List

from langchain_core.documents import Document
from pinecone import Pinecone, ServerlessSpec

from app.core.config import get_settings

settings = get_settings()

_embeddings = None
_vectorstore = None

EMBEDDING_DIMENSIONS = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
    "all-minilm-l6-v2": 384,
    "sentence-transformers/all-minilm-l6-v2": 384,
}


def get_embedding_dimension(model_name: str | None = None) -> int:
    name = (model_name or settings.embedding_model or "").strip()
    if not name:
        raise RuntimeError("Embedding model is not configured")

    normalized = name.lower()
    if normalized in EMBEDDING_DIMENSIONS:
        return EMBEDDING_DIMENSIONS[normalized]
    if "all-minilm" in normalized:
        return 384

    raise ValueError(
        f"Unsupported embedding model '{model_name or settings.embedding_model}' for Pinecone. "
        "Add the matching dimension to EMBEDDING_DIMENSIONS."
    )


def get_embeddings():
    global _embeddings
    if _embeddings is None:
        from langchain_huggingface import HuggingFaceEmbeddings

        _embeddings = HuggingFaceEmbeddings(model_name=settings.embedding_model)
    return _embeddings


def ensure_index():
    if not settings.pinecone_api_key:
        raise RuntimeError("PINECONE_API_KEY is missing")

    desired_dimension = get_embedding_dimension()
    pc = Pinecone(api_key=settings.pinecone_api_key)
    names = [x["name"] for x in pc.list_indexes()]

    if settings.pinecone_index_name in names:
        index_info = pc.describe_index(settings.pinecone_index_name)
        current_dimension = getattr(index_info, "dimension", None)
        if current_dimension is None and isinstance(index_info, dict):
            current_dimension = index_info.get("dimension")

        if current_dimension is not None and current_dimension != desired_dimension:
            raise RuntimeError(
                f"Existing Pinecone index '{settings.pinecone_index_name}' has dimension "
                f"{current_dimension}, but '{settings.embedding_model}' requires {desired_dimension}. "
                "Use a new PINECONE_INDEX_NAME in .env or recreate the index manually."
            )

    if settings.pinecone_index_name not in names:
        pc.create_index(
            name=settings.pinecone_index_name,
            dimension=desired_dimension,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        while not pc.describe_index(settings.pinecone_index_name).status["ready"]:
            time.sleep(1)

    return pc.Index(settings.pinecone_index_name)


def get_vectorstore():
    global _vectorstore
    if _vectorstore is None:
        from langchain_pinecone import PineconeVectorStore

        index = ensure_index()
        _vectorstore = PineconeVectorStore(
            index=index,
            embedding=get_embeddings(),
            namespace=settings.pinecone_namespace,
        )
    return _vectorstore


def get_retriever():
    return get_vectorstore().as_retriever(search_kwargs={"k": settings.vector_k})


def _load_store_dict() -> dict:
    store_path = Path(settings.multimodal_store_path)
    if not store_path.exists():
        return {}
    try:
        return json.loads(store_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_store_dict(data: dict) -> None:
    store_path = Path(settings.multimodal_store_path)
    store_path.parent.mkdir(parents=True, exist_ok=True)
    store_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def load_stored_documents() -> List[Document]:
    """Load stored chunks as LangChain Documents for BM25Retriever."""
    store = _load_store_dict()
    docs: List[Document] = []
    for chunk_id, item in store.items():
        metadata = {"chunk_id": chunk_id, "source": item.get("source", "unknown")}
        if item.get("page_numbers"):
            metadata["page_numbers"] = item["page_numbers"]
        if item.get("original_content"):
            metadata["original_content"] = item["original_content"]
        docs.append(Document(page_content=item.get("page_content", ""), metadata=metadata))
    return docs


def has_indexed_documents() -> bool:
    """Quickly check whether the local BM25/multimodal corpus has any chunks."""
    return len(_load_store_dict()) > 0


def hydrate_documents(docs: List[Document]) -> List[Document]:
    """Attach stored original_content and page numbers back to retrieved docs."""
    store = _load_store_dict()
    hydrated: List[Document] = []
    for doc in docs:
        chunk_id = doc.metadata.get("chunk_id")
        if chunk_id and chunk_id in store:
            item = store[chunk_id]
            new_meta = {**doc.metadata}
            if item.get("original_content") and "original_content" not in new_meta:
                new_meta["original_content"] = item["original_content"]
            if item.get("page_numbers") and "page_numbers" not in new_meta:
                new_meta["page_numbers"] = item["page_numbers"]
            hydrated.append(Document(page_content=doc.page_content, metadata=new_meta))
        else:
            hydrated.append(doc)
    return hydrated


def add_documents(chunks: List[Document]):
    """Upsert compact chunks into Pinecone first, then persist local BM25 + multimodal payloads."""
    if not chunks:
        return []

    existing_store = _load_store_dict()
    updated_store = dict(existing_store)
    incoming_sources = {str(doc.metadata.get("source", "unknown")) for doc in chunks}

    old_ids = [
        cid for cid, item in existing_store.items() if item.get("source") in incoming_sources
    ]
    for cid in old_ids:
        updated_store.pop(cid, None)

    pinecone_docs: List[Document] = []
    chunk_ids: List[str] = []

    for i, doc in enumerate(chunks):
        source = str(doc.metadata.get("source", "unknown"))
        chunk_id = str(doc.metadata.get("chunk_id") or f"{source}::chunk_{i + 1}")
        page_numbers = doc.metadata.get("page_numbers", [])

        updated_store[chunk_id] = {
            "page_content": doc.page_content,
            "source": source,
            "page_numbers": page_numbers,
            "original_content": doc.metadata.get("original_content", ""),
        }

        compact_meta = {"chunk_id": chunk_id, "source": source}
        if page_numbers:
            compact_meta["page_numbers"] = [str(p) for p in page_numbers]

        pinecone_docs.append(Document(page_content=doc.page_content, metadata=compact_meta))
        chunk_ids.append(chunk_id)

    # Write to Pinecone BEFORE mutating local BM25 store so failures never desync them
    store = get_vectorstore()
    result_ids = store.add_documents(pinecone_docs, ids=chunk_ids)

    stale_ids = [cid for cid in old_ids if cid not in set(chunk_ids)]
    if stale_ids:
        index = getattr(store, "_index", None)
        if index is not None:
            index.delete(ids=stale_ids, namespace=settings.pinecone_namespace)

    _save_store_dict(updated_store)
    return result_ids


def get_hybrid_retriever():
    """Hybrid Retriever (Vector k=2 + BM25 k=3, weights=[0.7, 0.3]) matching 12_hybrid_search.ipynb."""
    from langchain_classic.retrievers import EnsembleRetriever
    from langchain_community.retrievers import BM25Retriever

    vector_retriever = get_vectorstore().as_retriever(search_kwargs={"k": settings.vector_k})
    bm25_docs = load_stored_documents()
    if not bm25_docs:
        return vector_retriever

    bm25_retriever = BM25Retriever.from_documents(bm25_docs)
    bm25_retriever.k = settings.bm25_k

    hybrid_retriever = EnsembleRetriever(
        retrievers=[vector_retriever, bm25_retriever],
        weights=[0.7, 0.3],
    )
    return hybrid_retriever


def reciprocal_rank_fusion(chunk_lists, k=60, verbose=False):
    """Apply Reciprocal Rank Fusion (RRF) matching 11_reciprocal_rank_fusion.py."""
    rrf_scores = defaultdict(float)
    all_unique_chunks = {}

    for query_idx, chunks in enumerate(chunk_lists, 1):
        for position, chunk in enumerate(chunks, 1):
            chunk_content = chunk.page_content
            all_unique_chunks[chunk_content] = chunk
            position_score = 1 / (k + position)
            rrf_scores[chunk_content] += position_score
            if verbose:
                print(f"Query {query_idx} pos {position}: +{position_score:.4f}")

    sorted_chunks = sorted(
        [(all_unique_chunks[chunk_content], score) for chunk_content, score in rrf_scores.items()],
        key=lambda x: x[1],
        reverse=True,
    )
    return sorted_chunks
