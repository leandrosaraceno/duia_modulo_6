import json
import logging
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from chromadb import PersistentClient
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from ..config import (
    DOCUMENTS_CHROMA_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION_NAME,
    DOCUMENTS_DIR,
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_MODEL,
)
from .vector_store import get_vector_store

logger = logging.getLogger(__name__)


def load_chunks(documents_dir: Path) -> list[Document]:
    """Extrae y divide el texto de los PDFs en fragmentos con su fuente y número de página."""
    logger.info("Buscando PDFs en %s", documents_dir)
    pdfs = sorted(
        path for path in documents_dir.rglob("*")
        if path.is_file() and path.suffix.lower() == ".pdf"
    )
    if not pdfs:
        raise FileNotFoundError(f"No se encontraron PDFs en {documents_dir}.")

    logger.info(
        "Extrayendo texto y dividiéndolo en fragmentos de hasta %d caracteres (PDFs: %d)",
        CHUNK_SIZE, len(pdfs),
    )
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = []
    for path in pdfs:
        source = path.relative_to(documents_dir).as_posix()
        start = len(chunks)
        with path.open("rb") as pdf:
            pages = PdfReader(pdf).pages
            logger.info("Procesando %s (páginas: %d)", source, len(pages))
            for page_number, page in enumerate(pages, start=1):
                text = (page.extract_text() or "").strip()
                chunks.extend(splitter.create_documents(
                    [text], [{"source": source, "page_number": page_number}]
                ))
        if len(chunks) == start:
            raise ValueError(f"{source} no contiene texto extraíble. Revisá si necesita OCR.")
        logger.info("PDF procesado: %s (fragmentos: %d)", source, len(chunks) - start)
    return chunks


def ingest_documents(
    documents_dir: Path = DOCUMENTS_DIR,
    chroma_dir: Path = DOCUMENTS_CHROMA_DIR,
) -> int:
    """Indexa los PDFs y devuelve la cantidad de fragmentos consultables."""
    started_at = perf_counter()
    chunks = load_chunks(documents_dir)
    payload = [EMBEDDING_MODEL, [(doc.page_content, doc.metadata) for doc in chunks]]
    corpus_id = sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    logger.info("Abriendo Chroma en %s (colección %s)", chroma_dir, COLLECTION_NAME)
    client = PersistentClient(path=chroma_dir)
    store = get_vector_store(client)
    batch_starts = range(0, len(chunks), EMBEDDING_BATCH_SIZE)
    logger.info(
        "Indexando con el modelo %s (fragmentos: %d, lotes: %d)",
        EMBEDDING_MODEL, len(chunks), len(batch_starts),
    )
    indexed = 0
    for batch_number, start in enumerate(batch_starts, start=1):
        batch = chunks[start:start + EMBEDDING_BATCH_SIZE]
        ids = [f"{corpus_id}:{index}" for index in range(start, start + len(batch))]
        existing = set(store.get(ids=ids, include=[])["ids"])
        pending = [
            (chunk_id, doc) for chunk_id, doc in zip(ids, batch)
            if chunk_id not in existing
        ]
        logger.debug(
            "Lote %d/%d (fragmentos reutilizados: %d, pendientes: %d)",
            batch_number, len(batch_starts), len(existing), len(pending),
        )
        if not pending:
            continue
        logger.info(
            "Lote %d/%d: generando y guardando embeddings (fragmentos: %d)",
            batch_number, len(batch_starts), len(pending),
        )
        batch_started_at = perf_counter()
        for _, doc in pending:
            doc.metadata["corpus_id"] = corpus_id
        store.add_documents(
            [doc for _, doc in pending],
            ids=[chunk_id for chunk_id, _ in pending],
        )
        indexed += len(pending)
        logger.debug(
            "Lote %d/%d guardado en %.2f s",
            batch_number, len(batch_starts), perf_counter() - batch_started_at,
        )

    # Solo publicar el corpus una vez que todos sus fragmentos estén indexados.
    collection = client.get_collection(COLLECTION_NAME)
    collection.modify(metadata={**(collection.metadata or {}), "active_corpus_id": corpus_id})
    logger.info(
        "Índice disponible en %.2f s (fragmentos nuevos: %d, reutilizados: %d)",
        perf_counter() - started_at, indexed, len(chunks) - indexed,
    )
    return len(chunks)
