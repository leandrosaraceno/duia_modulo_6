"""Ingesta de notas clínicas estructuradas en Chroma."""

import hashlib
import json
import logging
from pathlib import Path
from time import perf_counter

from chromadb import PersistentClient
from langchain_core.documents import Document
from ollama import Client

from .clinical_notes import ClinicalNote, load_clinical_notes
from ..config import (
    CLINICAL_NOTES_CHROMA_DIR,
    CLINICAL_NOTES_COLLECTION,
    CLINICAL_NOTES_FILE,
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_MODEL,
    OLLAMA_BASE_URL,
)

logger = logging.getLogger(__name__)


def build_note_documents(notes: list[ClinicalNote]) -> list[Document]:
    """Convierte cada nota completa en un documento consultable."""
    documents: list[Document] = []
    for note in notes:
        documents.append(Document(
            page_content=note.content,
            metadata={
                "patient_id": note.patient_id,
                "note_id": note.note_id,
                "date": note.date,
                "note_type": note.note_type,
                "specialty": note.specialty,
                "synthetic": note.synthetic,
                "source_file": note.source_file,
            },
        ))
    return documents


def _corpus_id(notes: list[ClinicalNote]) -> str:
    """Genera una huella SHA-256 del conjunto de notas y del modelo de embeddings."""
    payload = [
        EMBEDDING_MODEL,
        [
            note.__dict__
            for note in notes
        ],
    ]
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()


def ingest_clinical_notes(
    notes_file: Path = CLINICAL_NOTES_FILE,
    chroma_dir: Path = CLINICAL_NOTES_CHROMA_DIR,
) -> int:
    """Indexa notas clínicas y devuelve la cantidad de documentos."""
    started_at = perf_counter()
    notes = load_clinical_notes(notes_file)
    documents = build_note_documents(notes)
    corpus_id = _corpus_id(notes)
    logger.info(
        "Indexando %d notas (%d documentos) en %s/%s",
        len(notes), len(documents), chroma_dir, CLINICAL_NOTES_COLLECTION,
    )

    client = PersistentClient(path=chroma_dir)
    collection = client.get_or_create_collection(
        name=CLINICAL_NOTES_COLLECTION,
        embedding_function=None,
        metadata={
            "embedding_model": EMBEDDING_MODEL,
            "document_unit": "one_note",
        },
        configuration={"hnsw": {"space": "cosine"}},
    )
    metadata = collection.metadata or {}
    if metadata.get("embedding_model") != EMBEDDING_MODEL:
        raise ValueError(
            f"La colección {CLINICAL_NOTES_COLLECTION} usa "
            f"{metadata.get('embedding_model')}. Ejecutá una ingesta con otra colección."
        )
    active_ids = collection.get(
        where={"corpus_id": corpus_id},
        include=[],
    )["ids"]
    if metadata.get("active_corpus_id") == corpus_id and len(active_ids) == len(documents):
        logger.info("El corpus ya está indexado; no se generaron embeddings.")
        return len(documents)

    ollama = Client(host=OLLAMA_BASE_URL, timeout=300)
    for start in range(0, len(documents), EMBEDDING_BATCH_SIZE):
        batch = documents[start:start + EMBEDDING_BATCH_SIZE]
        texts = [document.page_content for document in batch]
        embeddings = ollama.embed(
            model=EMBEDDING_MODEL,
            input=texts,
            truncate=False,
        ).embeddings
        ids = [f"{corpus_id}:{document.metadata['note_id']}" for document in batch]
        metadatas = [
            {**document.metadata, "corpus_id": corpus_id}
            for document in batch
        ]
        collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )

    indexed_ids = collection.get(
        where={"corpus_id": corpus_id},
        include=[],
    )["ids"]
    if len(indexed_ids) != len(documents):
        raise RuntimeError("El índice clínico quedó incompleto. Repetí la ingesta.")
    collection.modify(metadata={**metadata, "active_corpus_id": corpus_id})
    logger.info(
        "Índice clínico disponible en %.2f s",
        perf_counter() - started_at,
    )
    return len(documents)
