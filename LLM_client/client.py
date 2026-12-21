import os
from functools import cache
from pathlib import Path

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

from LLM_client.dto import RAGResponse


@cache
def get_rag_model():
    load_dotenv(Path(__file__).resolve().parents[1] / ".env.local")
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise ValueError("Set GEMINI_API_KEY in your environment or .env.local.")

    model = ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        temperature=0.1,
        api_key=key,
    )
    return model.with_structured_output(RAGResponse)
