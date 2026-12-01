from typing import Literal
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from app.core.config import get_settings

settings = get_settings()

ProviderMode = Literal["api", "openrouter", "local"]


def get_llm(provider: str = "api", vision: bool = False):
    """Return Groq, OpenRouter (free), or local Ollama qwen3-vl:2b-instruct chat model."""
    if provider == "local":
        return ChatOllama(
            model=settings.ollama_model,
            base_url=settings.ollama_base_url,
            temperature=0,
        )

    if provider == "openrouter":
        if not settings.openrouter_api_key:
            raise RuntimeError("OPENROUTER_API_KEY is missing")
        return ChatOpenAI(
            model=settings.openrouter_model,
            api_key=settings.openrouter_api_key,
            base_url="https://openrouter.ai/api/v1",
            temperature=0,
            max_retries=4,
        )

    if not settings.groq_api_key:
        raise RuntimeError("GROQ_API_KEY is missing")

    model_name = settings.groq_vision_model if vision else settings.groq_model
    return ChatGroq(
        model=model_name,
        temperature=0,
        api_key=settings.groq_api_key,
        max_retries=4,
    )


def invoke_multimodal(message_content: list[dict], provider: str = "api") -> str:
    """Send text + image_url payload to selected vision LLM, with local Ollama fallback."""
    message = HumanMessage(content=message_content)
    try:
        model = get_llm(provider=provider, vision=True)
        return model.invoke([message]).content
    except Exception:
        if provider != "local":
            local_model = get_llm(provider="local", vision=True)
            return local_model.invoke([message]).content
        raise
