from typing import Literal
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage
from app.core.config import get_settings

settings = get_settings()

ProviderMode = Literal["api", "local"]


def get_llm(provider: str = "api", vision: bool = False):
    """Return either Groq (API) or Ollama qwen3-vl:2b-instruct (Local) chat model."""
    if provider == "local":
        return ChatOllama(
            model=settings.ollama_model,
            base_url=settings.ollama_base_url,
            temperature=0,
        )

    if not settings.groq_api_key:
        raise RuntimeError("GROQ_API_KEY is missing")

    model_name = settings.groq_vision_model if vision else settings.groq_model
    return ChatGroq(
        model=model_name,
        temperature=0,
        api_key=settings.groq_api_key,
    )


def invoke_multimodal(message_content: list[dict], provider: str = "api") -> str:
    """Send text + image_url payload to selected vision LLM, with local Ollama fallback."""
    message = HumanMessage(content=message_content)
    try:
        model = get_llm(provider=provider, vision=True)
        return model.invoke([message]).content
    except Exception:
        if provider != "local":
            # Fallback to local qwen3-vl:2b-instruct if API vision fails
            local_model = get_llm(provider="local", vision=True)
            return local_model.invoke([message]).content
        raise
