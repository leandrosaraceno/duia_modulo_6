from langchain_ollama import OllamaEmbeddings

from ..config import EMBEDDING_MODEL, OLLAMA_BASE_URL


def get_embeddings() -> OllamaEmbeddings:
    """Crea el cliente de embeddings con el modelo y la URL de Ollama configurados."""
    return OllamaEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=OLLAMA_BASE_URL,
        client_kwargs={"timeout": 120, "trust_env": False},
    )
