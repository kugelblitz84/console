from data.vector_store import CONSOLE_COLLECTION, get_collection, get_neighbors, search_chunks
from LLM_client.dto import RAGResponse
from LLM_client.history_cache import CONSOLE_SESSION, append_turn, get_history


class NoDocumentsError(ValueError):
    """No indexed PDFs are available for retrieval."""


def build_sources(hits, neighbors):
    """Group consecutive chunks on the same page and retain retrieval order."""
    chunks = hits + neighbors
    ranks = {chunk["chunk_id"]: rank for rank, chunk in enumerate(chunks)}
    groups = []
    for chunk in sorted(chunks, key=lambda c: (c["document_id"], c["chunk_index"])):
        if groups:
            previous = groups[-1][-1]
            if (chunk["chunk_index"] == previous["chunk_index"] + 1
                    and all(chunk[k] == previous[k]
                            for k in ("document_id", "page_number", "section"))):
                groups[-1].append(chunk)
                continue
        groups.append([chunk])

    groups.sort(key=lambda group: min(ranks[c["chunk_id"]] for c in group))
    sources = {}
    for number, group in enumerate(groups, 1):
        first = group[0]
        text = first["text"]
        for chunk in group[1:]:
            part = chunk["text"]
            for size in range(min(100, len(part)), 7, -1):
                if text.endswith(part[:size]):
                    text += part[size:]
                    break
            else:
                text += "\n" + part
        label = f"{first['filename']}, page {first['page_number']}"
        if first["section"]:
            label += f", {first['section']}"
        sources[f"S{number}"] = (label, text)
    return sources


def ask_question(
    question: str,
    document_id: str | None = None,
    *,
    session_id: str = CONSOLE_SESSION,
    collection_name: str = CONSOLE_COLLECTION,
):
    """Search all indexed PDFs or restrict retrieval to an IngestionResult ID."""
    question = question.strip()
    if not question:
        raise ValueError("Please enter a question.")

    from services.embedding_services import generate_query_embedding
    from LLM_client.services import generate_response

    if not get_collection(collection_name).count():
        raise NoDocumentsError("Add a PDF before asking a question.")

    history = get_history(session_id)
    hits = search_chunks(
        generate_query_embedding(question), document_id=document_id, collection_name=collection_name
    )
    if history:
        recent = "\n".join(str(message.content)[:500] for message in history[-2:])
        related = search_chunks(
            generate_query_embedding(f"{recent}\n{question}"), top_k=3,
            document_id=document_id, collection_name=collection_name,
        )
        seen = {hit["chunk_id"] for hit in hits}
        hits.extend(hit for hit in related if hit["chunk_id"] not in seen)

    sources = build_sources(hits, get_neighbors(hits, collection_name=collection_name))
    response = RAGResponse(
        answer="I couldn't find a supported answer in the indexed PDFs.",
        evidence_found=False,
    )
    references = {}
    if sources:
        context = "\n\n".join(
            f"[Source {key}]\n{label}\n{text}"
            for key, (label, text) in sources.items()
        )
        candidate = generate_response(question, context, history)
        if candidate.evidence_found:
            references = {key: sources[key][0] for key in candidate.source_ids if key in sources}
            if references:
                response = candidate.model_copy(update={"source_ids": list(references)})

    append_turn(session_id, question, response.answer)
    return response, references
