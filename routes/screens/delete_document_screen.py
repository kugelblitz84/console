from routes.navigator import pop

from .list_documents_screen import show_documents


def delete_document_screen():
    documents = show_documents()
    if documents:
        delete_selected_document(documents)
    input("Press Enter to return to the menu: ")
    pop()


def delete_selected_document(documents):
    while choice := input("Document number to delete (Enter to cancel): ").strip():
        if not choice.isdecimal() or not 1 <= int(choice) <= len(documents):
            print(f"Choose a number from 1 to {len(documents)}.")
            continue

        document = documents[int(choice) - 1]
        filename = document["filename"]
        confirm = input(f'Remove "{filename}" from the index? [y/N] ')
        if confirm.strip().lower() not in ("y", "yes"):
            print("Deletion cancelled.")
            return

        try:
            from data.vector_store import delete_document

            delete_document(document["document_id"])
        except Exception as error:
            print(f"Could not delete document: {error}")
        else:
            print(f'Removed "{filename}" from the index.')
        return
