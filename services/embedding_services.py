from pathlib import Path
from services.pdf_service import extract_pdf
from services.chunking_service import create_chunks


def construct_embedding_text(chunk):
    return (
        f"Section: {chunk['section']}\n\n"
        f"{chunk['text']}"
    )
    
sample_pdf = Path(
        r"D:\Docs\[sazzad]_Cross-Backbone Consensus and Selective Referral for Dermoscopic Skin Lesion Classification.pdf"
)    
pages = extract_pdf(sample_pdf)
chunks = create_chunks(pages)

for chunk in chunks:
    embedding_text = construct_embedding_text(chunk)

    print(embedding_text)
    print("-" * 40)