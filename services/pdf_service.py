
from pathlib import Path
from uuid import uuid4
import hashlib
import pymupdf4llm


def extract_pdf(file_path):
    document_id = hashlib.sha256(
        Path(file_path).read_bytes()
    ).hexdigest()
    filename = Path(file_path).name

    pages = pymupdf4llm.to_markdown(
        str(file_path),
        page_chunks=True,
        write_images=False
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

if __name__ == "__main__":
    sample_pdf = Path(
        r"D:\Docs\[sazzad]_Cross-Backbone Consensus and Selective Referral for Dermoscopic Skin Lesion Classification.pdf"
    )
    for page in extract_pdf(sample_pdf):
        print(f"Document ID: {page['document_id']}")
        print(f"Filename: {page['filename']}")
        print(f"Page Number: {page['page_number']}")
        print(f"Text: {page['text'][:100]}...")
        print("-" * 40)
