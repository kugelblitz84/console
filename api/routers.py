from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, StringConstraints

from api.documents import require_document
from api.session import question_session
from data.vector_store import API_COLLECTION
from LLM_client.dto import RAGResponse
from services.pdf_qa import NoDocumentsError, ask_question

router = APIRouter()
NonEmptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class QuestionRequest(BaseModel):
    question: NonEmptyText
    document_id: NonEmptyText | None = None


class QuestionResponse(RAGResponse):
    references: dict[str, str]
    request_id: str


@router.post(
    "/ask",
    summary="Ask about one PDF or all indexed PDFs",
    responses={
        404: {"description": "Document not found"},
        409: {"description": "No PDFs indexed or session busy"},
        503: {"description": "Question capacity reached"},
    },
)
def ask(body: QuestionRequest, request: Request, response: Response) -> QuestionResponse:
    if body.document_id:
        require_document(body.document_id)
    with question_session(request, response) as session_id:
        try:
            answer, references = ask_question(
                body.question,
                body.document_id,
                session_id=session_id,
                collection_name=API_COLLECTION,
            )
        except NoDocumentsError as error:
            raise HTTPException(409, str(error)) from error
        return QuestionResponse(
            **answer.model_dump(), references=references, request_id=str(uuid4())
        )
