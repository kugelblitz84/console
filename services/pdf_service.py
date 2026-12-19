from pathlib import Path
from uuid import uuid4

import pymupdf


def extract_pdf(file_path):
    document_id = str(uuid4())
    filename = Path(file_path).name
    pages = []

    with pymupdf.open(file_path) as doc:
        for page_index in range(doc.page_count):
            page = doc.load_page(page_index)
            pages.append({
                "document_id": document_id,
                "filename": filename,
                "page_number": page_index + 1,
                "text": page.get_text(),
            })
    return pages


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
