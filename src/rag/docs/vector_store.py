from chromadb import ClientAPI
from langchain_chroma import Chroma

from ..config import (
    COLLECTION_NAME,
    DEFAULT_EMBEDDING_MODEL,
    EMBEDDING_MODEL,
)
from .embeddings import get_embeddings


def get_vector_store(
    client: ClientAPI,
    *,
    create: bool = True,
) -> Chroma:
    """Abre o crea la colección documental y comprueba su modelo de embeddings."""
    store = Chroma(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        collection_metadata={"embedding_model": EMBEDDING_MODEL},
        collection_configuration={"hnsw": {"space": "cosine"}},
        create_collection_if_not_exists=create,
    )
    metadata = client.get_collection(COLLECTION_NAME).metadata or {}
    model = metadata.get("embedding_model", DEFAULT_EMBEDDING_MODEL)
    if model != EMBEDDING_MODEL:
        raise ValueError(
            f"La colección {COLLECTION_NAME} usa {model}. "
            "Elegí otra colección con RAG_COLLECTION_NAME y ejecutá la ingesta."
        )
    return store
