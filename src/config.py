"""Configuración compartida por la aplicación y los índices RAG."""

from os import getenv
from pathlib import Path

from dotenv import dotenv_values

BASE_DIR = Path(__file__).resolve().parents[1]
_DOTENV = dotenv_values(BASE_DIR / ".env")


def setting(name: str, default: str) -> str:
    return getenv(name) or _DOTENV.get(name) or default


OLLAMA_BASE_URL = setting("RAG_OLLAMA_BASE_URL", "http://127.0.0.1:11434")
LLM_MODEL = setting("RAG_LLM_MODEL", "qwen3:4b")
