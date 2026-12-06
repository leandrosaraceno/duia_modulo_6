"""Configuración compartida por la aplicación y los índices RAG."""

import logging
from os import getenv
from pathlib import Path

from dotenv import dotenv_values

BASE_DIR = Path(__file__).resolve().parents[1]
_DOTENV = dotenv_values(BASE_DIR / ".env")


def setting(name: str, default: str) -> str:
    """Lee un ajuste del entorno, del archivo .env o del valor predeterminado, en ese orden."""
    return getenv(name) or _DOTENV.get(name) or default


def configurar_logs_consola() -> None:
    """Configura el formato de consola y el nivel INFO para los mensajes de la aplicación."""
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger(__package__).setLevel(logging.INFO)


OLLAMA_BASE_URL = setting("RAG_OLLAMA_BASE_URL", "http://127.0.0.1:11434")
LLM_MODEL = setting("RAG_LLM_MODEL", "qwen3:4b")
