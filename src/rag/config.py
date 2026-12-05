from pathlib import Path

if __package__ == "rag":
    from config import BASE_DIR, OLLAMA_BASE_URL, setting
else:
    from ..config import BASE_DIR, OLLAMA_BASE_URL, setting


DOCUMENTS_DIR = BASE_DIR / Path(setting("RAG_DOCUMENTS_DIR", "datos/docs_rag")).expanduser()
CLINICAL_NOTES_FILE = BASE_DIR / Path(
    setting("RAG_CLINICAL_NOTES_FILE", "datos/notas/synthetic_clinical_notes.json")
).expanduser()
DOCUMENTS_CHROMA_DIR = BASE_DIR / Path(
    setting("RAG_DOCUMENTS_CHROMA_DIR", "datos/chroma_docs")
).expanduser()
CLINICAL_NOTES_CHROMA_DIR = BASE_DIR / Path(
    setting("RAG_CLINICAL_NOTES_CHROMA_DIR", "datos/chroma_notas")
).expanduser()
# Alias de compatibilidad para código que todavía consulta el RAG de guías.
CHROMA_DIR = DOCUMENTS_CHROMA_DIR
COLLECTION_NAME = setting("RAG_COLLECTION_NAME", "diabetes_knowledge")
CLINICAL_NOTES_COLLECTION = setting("RAG_CLINICAL_NOTES_COLLECTION", "clinical_notes")

DEFAULT_EMBEDDING_MODEL = "bge-m3"
EMBEDDING_MODEL = setting("RAG_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
EMBEDDING_BATCH_SIZE = 32

TOP_K = 5
