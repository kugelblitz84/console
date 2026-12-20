import re
from langchain_text_splitters import RecursiveCharacterTextSplitter


def create_chunks(pages):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, 
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = []
    headings = []

    for page in pages:

        sections = re.split(
            r"(?m)(^#{1,6}[ \t]+[^\n]+$)",
            page["text"]
        )

        for section in sections:
            section = section.strip()

            if not section:
                continue

            heading = re.match(r"^(#{1,6})\s+(.+)$", section)

            if heading:
                level = len(heading.group(1))
                title = heading.group(2)

                while headings and headings[-1][0] >= level:
                    headings.pop()

                headings.append((level, title))
                continue

            for text in splitter.split_text(section):
                chunks.append({
                    "chunk_id": f"{page['document_id']}_{len(chunks)}",
                    "chunk_index": len(chunks),
                    "document_id": page["document_id"],
                    "filename": page["filename"],
                    "page_number": page["page_number"],
                    "section": " > ".join(h[1] for h in headings),
                    "text": text
                })

    return chunks

