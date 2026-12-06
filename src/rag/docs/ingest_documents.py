import logging
from argparse import ArgumentParser
from pathlib import Path

from ..cli import parse_args
from ..config import DOCUMENTS_CHROMA_DIR, DOCUMENTS_DIR
from .ingestion import ingest_documents

logger = logging.getLogger(__package__)


def main() -> None:
    """Ejecuta la ingesta de PDFs desde la consola e informa cuántos fragmentos quedaron indexados."""
    parser = ArgumentParser(description="Indexa los PDFs de referencia en Chroma.")
    parser.add_argument("--documents-dir", type=Path, default=DOCUMENTS_DIR)
    parser.add_argument("--chroma-dir", type=Path, default=DOCUMENTS_CHROMA_DIR)
    args = parse_args(parser)
    try:
        total = ingest_documents(args.documents_dir, args.chroma_dir)
    except (ConnectionError, FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        parser.exit(1)

    print(f"Fragmentos indexados: {total}")


if __name__ == "__main__":
    main()
