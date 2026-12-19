from routes.navigator import exit_app, push

from .ad_pdf_screen import add_pdf_screen
from .ask_question_screen import ask_question_screen
from .delete_document_screen import delete_document_screen
from .list_documents_screen import list_documents_screen


def main_menu():
    print("\n===== PDF KNOWLEDGE ASSISTANT =====")
    print("1. Add PDF")
    print("2. List documents")
    print("3. Ask a question")
    print("4. Delete document")
    print("5. Exit")

    choice = input("Select an option: ")

    match choice:
        case "1":
            push(add_pdf_screen)
        case "2":
            push(list_documents_screen)
        case "3":
            push(ask_question_screen)
        case "4":
            push(delete_document_screen)
        case "5":
            exit_app()
        case _:
            print("Invalid option.")
