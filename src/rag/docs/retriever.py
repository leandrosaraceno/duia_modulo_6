import logging
from pathlib import Path
from time import perf_counter

from chromadb import PersistentClient
from chromadb.errors import NotFoundError
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever

from ..config import DOCUMENTS_CHROMA_DIR, COLLECTION_NAME, EMBEDDING_MODEL, TOP_K
from .vector_store import get_vector_store

logger = logging.getLogger(__name__)


def get_retriever(chroma_dir: Path = DOCUMENTS_CHROMA_DIR) -> VectorStoreRetriever:
    """Configura la búsqueda por similitud sobre el corpus documental activo en Chroma."""
    logger.info("Buscando el índice en %s (colección %s)", chroma_dir, COLLECTION_NAME)
    message = f"No hay una ingesta completa en {chroma_dir}. Ejecutá primero ingest_documents."
    if not (chroma_dir / "chroma.sqlite3").is_file():
        raise FileNotFoundError(message)

    client = PersistentClient(path=chroma_dir)
    try:
        collection = client.get_collection(COLLECTION_NAME)
    except NotFoundError as exc:
        raise FileNotFoundError(message) from exc

    corpus_id = (collection.metadata or {}).get("active_corpus_id")
    if not corpus_id:
        raise FileNotFoundError(message)

    logger.debug("Versión activa del índice: %s", corpus_id)
    vector_store = get_vector_store(client, create=False)
    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={
            "k": TOP_K,
            "filter": {"corpus_id": corpus_id},
        },
    )


def retrieve_documents(query: str, chroma_dir: Path = DOCUMENTS_CHROMA_DIR) -> list[Document]:
    """Devuelve los fragmentos de las guías más similares a una consulta."""
    query = query.strip()
    if not query:
        raise ValueError("La consulta está vacía.")
    started_at = perf_counter()
    retriever = get_retriever(chroma_dir)
    logger.info(
        "Generando el embedding de la consulta con %s y buscando hasta %d coincidencias en Chroma",
        EMBEDDING_MODEL, TOP_K,
    )
    documents = retriever.invoke(query)
    logger.info(
        "Consulta completada en %.2f s (fragmentos recuperados: %d)",
        perf_counter() - started_at, len(documents),
    )
    return documents
