from functools import cache
from pathlib import Path


CONSOLE_COLLECTION = "pdf_chunks_bge_m3"
API_COLLECTION = "pdf_chunks_bge_m3_api"


@cache
def get_collection(collection_name=CONSOLE_COLLECTION):
    import chromadb

    client = chromadb.PersistentClient(path=str(Path(__file__).parent / "chroma"))
    return client.get_or_create_collection(
        name=collection_name,
        embedding_function=None,
        configuration={"hnsw": {"space": "cosine"}},
    )


def store_chunks(chunks, embeddings, *, collection_name=CONSOLE_COLLECTION):
    """Store original texts alongside vectors generated in the same order."""
    if len(chunks) != len(embeddings):
        raise ValueError("Each chunk requires one embedding.")
    if not chunks:
        return

    get_collection(collection_name).upsert(
        ids=[chunk["chunk_id"] for chunk in chunks],
        embeddings=embeddings,
        documents=[chunk["text"] for chunk in chunks],
        metadatas=[
            {key: value for key, value in chunk.items() if key not in ("text", "chunk_id")}
            for chunk in chunks
        ],
    )


def search_chunks(query_embedding, top_k=8, document_id=None, *, collection_name=CONSOLE_COLLECTION):
    results = get_collection(collection_name).query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        where={"document_id": document_id} if document_id else None,
        include=["documents", "metadatas"],
    )
    documents = results["documents"]
    metadatas = results["metadatas"]
    if documents is None or metadatas is None:
        raise RuntimeError("ChromaDB omitted requested documents or metadata.")
    return [
        {"chunk_id": chunk_id, "text": text, **metadata}
        for chunk_id, text, metadata in zip(
            results["ids"][0], documents[0], metadatas[0]
        )
    ]


def get_neighbors(hits, *, collection_name=CONSOLE_COLLECTION):
    ids = {
        f"{hit['document_id']}_{index}"
        for hit in hits
        for index in (hit["chunk_index"] - 1, hit["chunk_index"] + 1)
        if index >= 0
    }
    ids.difference_update(hit["chunk_id"] for hit in hits)
    if not ids:
        return []
    records = get_collection(collection_name).get(ids=list(ids), include=["documents", "metadatas"])
    documents = records["documents"]
    metadatas = records["metadatas"]
    if documents is None or metadatas is None:
        raise RuntimeError("ChromaDB omitted requested documents or metadata.")
    return [
        {"chunk_id": chunk_id, "text": text, **metadata}
        for chunk_id, text, metadata in zip(
            records["ids"], documents, metadatas
        )
    ]


def list_documents(*, collection_name=CONSOLE_COLLECTION):
    records = get_collection(collection_name).get(include=["metadatas"])
    if records["metadatas"] is None:
        raise RuntimeError("ChromaDB omitted requested metadata.")
    documents = {
        metadata["document_id"]: metadata["filename"]
        for metadata in records["metadatas"]
    }
    return [
        {"document_id": document_id, "filename": filename}
        for document_id, filename in documents.items()
    ]


def document_exists(document_id, *, collection_name=CONSOLE_COLLECTION):
    records = get_collection(collection_name).get(
        where={"document_id": document_id}, limit=1, include=[]
    )
    return bool(records["ids"])


def delete_document(document_id, *, collection_name=CONSOLE_COLLECTION):
    get_collection(collection_name).delete(where={"document_id": document_id})
