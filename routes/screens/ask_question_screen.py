from LLM_client.history_cache import CONSOLE_SESSION, clear_history
from routes.navigator import pop
from services.pdf_qa import ask_question


def ask_question_screen(ask=ask_question):
    while question := input("Question (/reset to clear chat, Enter for menu): ").strip():
        if question.lower() in ("/reset", "/resetcommand"):
            print(clear_history(CONSOLE_SESSION))
            continue
        try:
            response, references = ask(question)
        except Exception as error:
            print(f"Could not answer question: {error}")
        else:
            print(response.answer)
            for source_id, label in references.items():
                print(f"[{source_id}] {label}")
    pop()
