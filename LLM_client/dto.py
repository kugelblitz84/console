from pydantic import BaseModel, Field


class RAGResponse(BaseModel):
    answer: str
    source_ids: list[str] = Field(default_factory=list, description="Supporting source IDs, e.g. S1")
    evidence_found: bool
