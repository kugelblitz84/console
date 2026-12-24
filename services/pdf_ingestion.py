from dataclasses import dataclass
from pathlib import Path

from data.vector_store import CONSOLE_COLLECTION, store_chunks


class NoIndexableTextError(ValueError):
    pass


@dataclass(frozen=True)
class IngestionResult:
    document_id: str
    filename: str
    page_count: int
    chunk_count: int


def ingest_pdf(
    file_path: str | Path,
    *,
    collection_name: str = CONSOLE_COLLECTION,
    display_filename: str | None = None,
    use_ocr: bool = True,
) -> IngestionResult:
    """Index a PDF and return its summary after storage succeeds."""
    path = Path(file_path).expanduser()
    if path.suffix.lower() != ".pdf":
        raise ValueError("Select a PDF file.")
    if not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")

    # Keep the console startup independent of the PDF and ML libraries.
    from services.pdf_service import extract_pdf
    from services.chunking_service import create_chunks

    pages = extract_pdf(path, use_ocr=use_ocr) 
    if display_filename is not None:
        for page in pages:
            page["filename"] = display_filename
    chunks = create_chunks(pages)
    if not chunks:
        raise NoIndexableTextError("The PDF contains no indexable text.")

    from services.embedding_services import generate_chunk_embeddings

    embeddings = generate_chunk_embeddings(chunks)
    store_chunks(chunks, embeddings, collection_name=collection_name)
    return IngestionResult(
        document_id=pages[0]["document_id"],
        filename=pages[0]["filename"],
        page_count=len(pages),
        chunk_count=len(chunks),
    )
