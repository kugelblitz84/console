from typing import Annotated

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, StringConstraints

from api.session import question_session
from LLM_client.dto import RAGResponse
from services.pdf_qa import NoDocumentsError, ask_question

router = APIRouter()
NonEmptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class QuestionRequest(BaseModel):
    question: NonEmptyText
    document_id: NonEmptyText | None = None


class QuestionResponse(RAGResponse):
    references: dict[str, str]


@router.post("/ask")
def ask(body: QuestionRequest, request: Request, response: Response) -> QuestionResponse:
    with question_session(request, response) as session_id:
        try:
            answer, references = ask_question(
                body.question, body.document_id, session_id=session_id
            )
        except NoDocumentsError as error:
            raise HTTPException(409, str(error)) from error
        return QuestionResponse(**answer.model_dump(), references=references)
