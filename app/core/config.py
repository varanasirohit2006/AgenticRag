from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    app_name: str = "OmniDoc Agentic RAG"
    app_env: str = "development"
    groq_api_key: str = ""
    groq_model: str = "llama-3.1-8b-instant"
    groq_vision_model: str = "meta-llama/llama-4-scout-17b-16e-instruct"
    openrouter_api_key: str = ""
    openrouter_model: str = "openrouter/free"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3-vl:2b-instruct"
    tavily_api_key: str = ""
    pinecone_api_key: str = ""
    pinecone_index_name: str = "multimodal-agentic-rag-kb"
    pinecone_namespace: str = "company-it-kb"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    vector_k: int = 2
    bm25_k: int = 3
    top_k: int = 4
    max_retries: int = 1
    interrupt_ttl_seconds: int = 900
    admin_api_key: str = "change-me"
    audit_db_path: str = str(BASE_DIR / "data" / "audit.db")
    multimodal_store_path: str = str(BASE_DIR / "data" / "multimodal_store.json")
    eval_dataset_path: str = str(BASE_DIR / "data" / "eval_dataset.json")
    eval_results_path: str = str(BASE_DIR / "data" / "eval_results.json")
    upload_dir: str = str(BASE_DIR / "uploads")
    sample_kb_dir: str = str(BASE_DIR / "data" / "sample_kb")

    model_config = SettingsConfigDict(env_file=str(BASE_DIR / ".env"), extra="ignore")


@lru_cache
def get_settings() -> Settings:
    return Settings()
