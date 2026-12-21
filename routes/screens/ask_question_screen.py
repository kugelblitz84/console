from routes.navigator import pop
from services.pdf_qa import ask_question


def ask_question_screen(ask=ask_question):
    question = input("Question (Enter to cancel): ").strip()
    if question:
        try:
            response, references = ask(question)
        except Exception as error:
            print(f"Could not answer question: {error}")
        else:
            print(response.answer)
            for source_id, label in references.items():
                print(f"[{source_id}] {label}")
        input("Press Enter to return to the menu: ")
    pop()
