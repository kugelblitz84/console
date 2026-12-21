from routes.navigator import pop


def show_documents():
    print("===== INDEXED DOCUMENTS =====")
    try:
        from data.vector_store import list_documents

        documents = list_documents()
    except Exception as error:
        print(f"Could not list documents: {error}")
        return []

    if not documents:
        print("No documents indexed yet. Choose Add PDF from the menu to get started.")
    for number, document in enumerate(documents, start=1):
        print(f"{number}. {document['filename']} (ID: {document['document_id']})")
    return documents


def list_documents_screen():
    show_documents()
    input("Press Enter to return to the menu: ")
    pop()
