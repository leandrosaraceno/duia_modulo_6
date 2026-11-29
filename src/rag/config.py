from os import getenv
from pathlib import Path

from dotenv import dotenv_values

BASE_DIR = Path(__file__).resolve().parents[2]
_DOTENV = dotenv_values(BASE_DIR / ".env")


def _setting(name: str, default: str) -> str:
    return getenv(name) or _DOTENV.get(name) or default


DOCUMENTS_DIR = BASE_DIR / Path(_setting("RAG_DOCUMENTS_DIR", "datos/docs_rag")).expanduser()
CHROMA_DIR = BASE_DIR / Path(_setting("RAG_CHROMA_DIR", "datos/chroma_db")).expanduser()
COLLECTION_NAME = _setting("RAG_COLLECTION_NAME", "diabetes_knowledge")

DEFAULT_EMBEDDING_MODEL = "bge-m3"
OLLAMA_BASE_URL = _setting("RAG_OLLAMA_BASE_URL", "http://127.0.0.1:11434")
EMBEDDING_MODEL = _setting("RAG_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
EMBEDDING_BATCH_SIZE = 32

TOP_K = 5
