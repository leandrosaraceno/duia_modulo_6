"""Recuperación de notas clínicas con aislamiento obligatorio por paciente."""

import logging
from pathlib import Path
from time import perf_counter

from chromadb import PersistentClient
from chromadb.errors import NotFoundError
from langchain_core.documents import Document
from ollama import Client

from ..config import (
    CLINICAL_NOTES_CHROMA_DIR,
    CLINICAL_NOTES_COLLECTION,
    EMBEDDING_MODEL,
    OLLAMA_BASE_URL,
)

logger = logging.getLogger(__name__)


class ClinicalNotesRetriever:
    """Consulta una colección clínica persistida sin mezclar pacientes."""

    def __init__(
        self,
        chroma_dir: Path = CLINICAL_NOTES_CHROMA_DIR,
        *,
        ollama: Client | None = None,
    ):
        """Abre la colección clínica, valida su modelo de embeddings y prepara el cliente de Ollama."""
        self.chroma_dir = chroma_dir
        self.client = PersistentClient(path=chroma_dir)
        try:
            self.collection = self.client.get_collection(CLINICAL_NOTES_COLLECTION)
        except NotFoundError as exc:
            raise FileNotFoundError(
                f"No existe la colección clínica en {chroma_dir}. "
                "Ejecutá ingest_clinical_notes primero."
            ) from exc

        metadata = self.collection.metadata or {}
        if metadata.get("embedding_model") != EMBEDDING_MODEL:
            raise ValueError(
                f"La colección {CLINICAL_NOTES_COLLECTION} usa "
                f"{metadata.get('embedding_model')}; se esperaba {EMBEDDING_MODEL}."
            )
        self.ollama = ollama or Client(host=OLLAMA_BASE_URL, timeout=300)

    def retrieve(
        self,
        patient_id: str,
        query: str,
        *,
        k: int = 4,
    ) -> list[Document]:
        """Devuelve hasta k notas relevantes exclusivamente del paciente indicado."""
        patient_id = patient_id.strip()
        query = query.strip()
        if not patient_id:
            raise ValueError("Indicá el paciente.")
        if not query:
            raise ValueError("La consulta está vacía.")
        if k < 1:
            raise ValueError("k debe ser mayor o igual a 1.")

        corpus_id = (self.collection.metadata or {}).get("active_corpus_id")
        if not corpus_id:
            raise FileNotFoundError("La colección clínica no tiene un corpus activo.")

        where = {
            "$and": [
                {"corpus_id": corpus_id},
                {"patient_id": patient_id},
            ]
        }
        candidate_ids = self.collection.get(where=where, include=[])["ids"]
        if not candidate_ids:
            return []

        started_at = perf_counter()
        query_embedding = self.ollama.embed(
            model=EMBEDDING_MODEL,
            input=query,
            truncate=False,
        ).embeddings
        result = self.collection.query(
            query_embeddings=query_embedding,
            where=where,
            n_results=min(k, len(candidate_ids)),
            include=["documents", "metadatas", "distances"],
        )
        documents = []
        for text, metadata, distance in zip(
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0],
        ):
            if metadata["patient_id"] != patient_id:
                raise RuntimeError("El índice devolvió una nota de otro paciente.")
            documents.append(Document(
                page_content=text,
                metadata={**metadata, "distance": distance},
            ))
        logger.info(
            "Consulta clínica completada en %.2f s (resultados=%d)",
            perf_counter() - started_at,
            len(documents),
        )
        return documents


def retrieve_clinical_notes(
    patient_id: str,
    query: str,
    *,
    k: int = 4,
    chroma_dir: Path = CLINICAL_NOTES_CHROMA_DIR,
) -> list[Document]:
    """Atajo para consultar notas clínicas sin conservar el retriever."""
    return ClinicalNotesRetriever(chroma_dir).retrieve(patient_id, query, k=k)
