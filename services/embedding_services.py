from functools import cache
from pathlib import Path
from services.pdf_service import extract_pdf
from services.chunking_service import create_chunks
from sentence_transformers import SentenceTransformer

def construct_embedding_text(chunk):
    return (
        f"Section: {chunk['section']}\n\n"
        f"{chunk['text']}"
    )
    


    


def generate_embeddings(texts, batch_size=16):
    if not texts:
        return []

    model = SentenceTransformer("BAAI/bge-m3")
    for index, text in enumerate(texts):
        tokens = model.tokenizer.encode(text, truncation=False)
        if len(tokens) > model.max_seq_length if model.max_seq_length is not None else 4096:
            raise ValueError(
                f"Input {index} has {len(tokens)} tokens, exceeding "
                f"the model limit of {model.max_seq_length}."
            )

    return model.encode(
        texts, batch_size=batch_size, normalize_embeddings=True
    ).tolist()


def generate_chunk_embeddings(chunks, batch_size=16):
    texts = [construct_embedding_text(chunk) for chunk in chunks]
    return generate_embeddings(texts, batch_size)


def generate_query_embedding(question):
    return generate_embeddings([question])[0]


sample_pdf = Path(
        r"D:\Docs\[sazzad]_Cross-Backbone Consensus and Selective Referral for Dermoscopic Skin Lesion Classification.pdf"
)    
pages = extract_pdf(sample_pdf)
chunks = create_chunks(pages)

for chunk in chunks:
    embedding_text = construct_embedding_text(chunk)

    print(embedding_text)
    print("-" * 40)
