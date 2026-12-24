from functools import cache


@cache
def get_embedding_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("BAAI/bge-m3")


def construct_embedding_text(chunk):
    return (
        f"Section: {chunk['section']}\n\n"
        f"{chunk['text']}"
    )


def generate_embeddings(texts, batch_size=16):
    if not texts:
        return []

    model = get_embedding_model()
    for index, text in enumerate(texts):
        tokens = model.tokenizer.encode(text, truncation=False)
        max_len = model.max_seq_length or 4096
        if len(tokens) > max_len:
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
