from routes.navigator import pop


def list_documents_screen():
    print("===== INDEXED DOCUMENTS =====")
    try:
        from data.vector_store import list_documents

        documents = list_documents()
    except Exception as error:
        print(f"Could not list documents: {error}")
    else:
        if not documents:
            print("No documents indexed yet. Choose Add PDF from the menu to get started.")
        for number, document in enumerate(documents, start=1):
            print(f"{number}. {document['filename']} (ID: {document['document_id']})")

    input("Press Enter to return to the menu: ")
    pop()
