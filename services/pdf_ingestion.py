from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class IngestionResult:
    document_id: str
    filename: str
    page_count: int
    chunk_count: int


def ingest_pdf(file_path: str | Path) -> IngestionResult:
    """Index a PDF and return its summary after storage succeeds."""
    path = Path(file_path).expanduser()
    if path.suffix.lower() != ".pdf":
        raise ValueError("Select a PDF file.")
    if not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")

    # Keep the console startup independent of the PDF and ML libraries.
    from services.pdf_service import extract_pdf
    from services.chunking_service import create_chunks

    pages = extract_pdf(path)
    chunks = create_chunks(pages)
    if not chunks:
        raise ValueError("The PDF contains no indexable text.")

    from services.embedding_services import generate_chunk_embeddings
    from data.vector_store import store_chunks

    embeddings = generate_chunk_embeddings(chunks)
    store_chunks(chunks, embeddings)
    return IngestionResult(
        document_id=pages[0]["document_id"],
        filename=pages[0]["filename"],
        page_count=len(pages),
        chunk_count=len(chunks),
    )
