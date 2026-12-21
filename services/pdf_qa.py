from LLM_client.dto import RAGResponse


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


def ask_question(question: str, document_id: str | None = None):
    """Search all indexed PDFs or restrict retrieval to an IngestionResult ID."""
    question = question.strip()
    if not question:
        raise ValueError("Please enter a question.")

    from data.vector_store import get_collection, get_neighbors, search_chunks
    from services.embedding_services import generate_query_embedding
    from LLM_client.services import generate_response

    if not get_collection().count():
        raise ValueError("Add a PDF before asking a question.")

    hits = search_chunks(generate_query_embedding(question), document_id=document_id)
    sources = build_sources(hits, get_neighbors(hits))
    if sources:
        context = "\n\n".join(
            f"[Source {key}]\n{label}\n{text}"
            for key, (label, text) in sources.items()
        )
        response = generate_response(question, context)
        references = {key: sources[key][0] for key in response.source_ids if key in sources}
        if response.evidence_found and references:
            return response.model_copy(update={"source_ids": list(references)}), references

    return RAGResponse(
        answer="I couldn't find a supported answer in the indexed PDFs.",
        evidence_found=False,
    ), {}
