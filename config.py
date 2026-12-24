from functools import cache
from pathlib import Path

from dotenv import load_dotenv


@cache
def load_settings():
    root = Path(__file__).resolve().parent
    load_dotenv(root / ".env.local")
    load_dotenv(root / ".env")
