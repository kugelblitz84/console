
import hashlib
from pathlib import Path

import pymupdf4llm


def extract_pdf(file_path, *, use_ocr=True):
    path = Path(file_path)
    document_id = hashlib.sha256(path.read_bytes()).hexdigest()
    filename = path.name

    pages = pymupdf4llm.to_markdown(
        str(file_path),
        page_chunks=True,
        write_images=False,
        use_ocr=use_ocr,
    )
    if not isinstance(pages, list):
        raise TypeError("Expected a list of page chunks from PyMuPDF4LLM")

    return [
        {
            "document_id": document_id,
            "filename": filename,
            "page_number": i + 1,
            "text": page["text"]
        }
        for i, page in enumerate(pages)
    ]
