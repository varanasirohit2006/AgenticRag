from typing import List, Literal
from typing_extensions import TypedDict
from pydantic import BaseModel, Field
from langchain_core.documents import Document


class RouteDecision(BaseModel):
    route: Literal["kb", "direct"] = Field(
        description="kb for questions answerable from uploaded PDFs or factual topics; direct for greetings/simple chat"
    )


class EvidenceGrade(BaseModel):
    grade: Literal["good", "weak"] = Field(description="Whether evidence is sufficient to answer")


class QueryVariations(BaseModel):
    queries: List[str]


class AgentState(TypedDict):
    question: str
    current_query: str
    provider: Literal["api", "openrouter", "local"]
    search_mode: Literal["hybrid", "hybrid_rrf", ""]
    query_variations: List[str]
    fast_kb_docs: List[Document]
    kb_docs: List[Document]
    web_results: str
    kb_grade: str
    web_grade: str
    answer: str
    source_used: str
    retry_count: int
    trace: List[str]
    citations: List[dict]
