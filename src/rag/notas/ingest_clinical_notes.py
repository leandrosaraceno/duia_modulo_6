import logging
from argparse import ArgumentParser
from pathlib import Path

from ..cli import parse_args
from .clinical_ingestion import ingest_clinical_notes
from ..config import CLINICAL_NOTES_CHROMA_DIR, CLINICAL_NOTES_FILE

logger = logging.getLogger(__package__)


def main() -> None:
    """Ejecuta la ingesta de notas clínicas desde la consola e informa cuántas quedaron indexadas."""
    parser = ArgumentParser(description="Indexa notas clínicas estructuradas en Chroma.")
    parser.add_argument("--notes-file", type=Path, default=CLINICAL_NOTES_FILE)
    parser.add_argument("--chroma-dir", type=Path, default=CLINICAL_NOTES_CHROMA_DIR)
    args = parse_args(parser)
    try:
        total = ingest_clinical_notes(args.notes_file, args.chroma_dir)
    except (ConnectionError, FileNotFoundError, ValueError, RuntimeError) as exc:
        logger.error("%s", exc)
        parser.exit(1)

    print(f"Documentos clínicos indexados: {total}")


if __name__ == "__main__":
    main()
