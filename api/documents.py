from hashlib import sha256
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Annotated

from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel

from data.vector_store import API_COLLECTION, delete_document, document_exists, list_documents
from services.pdf_ingestion import IngestionResult, NoIndexableTextError, ingest_pdf

MAX_BYTES = 10 * 1024 * 1024
_write_lock = Lock()
router = APIRouter(prefix="/documents", tags=["Documents"])


class DocumentSummary(BaseModel):
    document_id: str
    filename: str


class DocumentResponse(DocumentSummary):
    page_count: int
    chunk_count: int
    message: str


class DeleteResponse(BaseModel):
    document_id: str
    message: str


def require_document(document_id: str):
    if not document_exists(document_id, collection_name=API_COLLECTION):
        raise HTTPException(404, "Document not found.")


def validate_pdf(content: bytes):
    import pymupdf
    from pymupdf.mupdf import FzErrorBase

    try:
        with pymupdf.open(stream=content, filetype="pdf") as pdf:
            if not pdf.is_pdf or pdf.needs_pass or not pdf.page_count:
                raise HTTPException(422, "Provide a readable, unprotected PDF with pages.")
            if not any(page.get_textpage().extractText().strip() for page in pdf):
                raise HTTPException(422, "No extractable text. OCR is unavailable.")
    except (pymupdf.FileDataError, FzErrorBase) as error:
        raise HTTPException(422, "Unreadable PDF.") from error


def validate_and_ingest(file: UploadFile) -> IngestionResult:
    try:
        raw_name = file.filename or ""
        name = raw_name.strip()
        if (
            not name
            or not raw_name.isprintable()
            or PureWindowsPath(name).name != name
            or ":" in name
        ):
            raise HTTPException(422, "Invalid filename.")
        if Path(name).suffix.lower() != ".pdf" or file.content_type != "application/pdf":
            raise HTTPException(415, "Upload a PDF with media type application/pdf.")

        content = file.file.read(MAX_BYTES + 1)
        if not content:
            raise HTTPException(422, "The PDF is empty.")
        if len(content) > MAX_BYTES:
            raise HTTPException(413, "PDF exceeds 10 MiB.")

        with TemporaryDirectory() as directory:
            path = Path(directory) / "input.pdf"
            path.write_bytes(content)
            document_id = sha256(content).hexdigest()
            with _write_lock:
                validate_pdf(content)
                if document_exists(document_id, collection_name=API_COLLECTION):
                    raise HTTPException(409, "This PDF is already indexed.")
                try:
                    return ingest_pdf(
                        path,
                        collection_name=API_COLLECTION,
                        display_filename=name,
                        use_ocr=False,
                    )
                except NoIndexableTextError as error:
                    raise HTTPException(422, str(error)) from error
    finally:
        file.file.close()


@router.get("", summary="List indexed PDFs")
def get_documents() -> list[DocumentSummary]:
    return [
        DocumentSummary.model_validate(row)
        for row in list_documents(collection_name=API_COLLECTION)
    ]


@router.post(
    "",
    status_code=201,
    summary="Index a text PDF up to 10 MiB",
    responses={
        409: {"description": "PDF already indexed"},
        413: {"description": "PDF exceeds 10 MiB"},
        415: {"description": "Unsupported extension or media type"},
        422: {"description": "Missing, unreadable, protected or textless PDF"},
    },
)
def upload_document(file: Annotated[UploadFile, File()]) -> DocumentResponse:
    result = validate_and_ingest(file)
    return DocumentResponse(
        document_id=result.document_id,
        filename=result.filename,
        page_count=result.page_count,
        chunk_count=result.chunk_count,
        message="Document indexed successfully.",
    )


@router.delete(
    "/{document_id}",
    summary="Delete a PDF index and all its chunks",
    responses={404: {"description": "Document not found"}},
)
def remove_document(document_id: str) -> DeleteResponse:
    with _write_lock:
        require_document(document_id)
        delete_document(document_id, collection_name=API_COLLECTION)
    return DeleteResponse(document_id=document_id, message="Document deleted.")
