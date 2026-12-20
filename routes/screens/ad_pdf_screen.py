from routes.navigator import pop
from services.pdf_ingestion import ingest_pdf


def add_pdf_screen(ingest=ingest_pdf):
    path = input("PDF path (Enter to cancel): ").strip().strip('"')
    if not path:
        pop()
        return

    print("Indexing PDF...")
    try:
        result = ingest(path)
    except Exception as error:
        print(f"Could not index PDF: {error}")
    else:
        print(f"Indexed {result.filename} "
              f"({result.page_count} pages, {result.chunk_count} chunks).")
    input("Press Enter to return to the menu: ")
    pop()
