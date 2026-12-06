import logging
from argparse import ArgumentParser
from pathlib import Path

from ..cli import parse_args
from ..config import DOCUMENTS_CHROMA_DIR
from .retriever import retrieve_documents

logger = logging.getLogger(__package__)


def main() -> None:
    """Prueba la recuperación de guías e imprime el texto, la fuente y la página de cada resultado."""
    parser = ArgumentParser(description="Consulta las guías indexadas en Chroma.")
    parser.add_argument("--chroma-dir", type=Path, default=DOCUMENTS_CHROMA_DIR)
    parser.add_argument(
        "query", nargs="?", default="¿Cuáles son los criterios diagnósticos de la diabetes tipo 2?"
    )
    args = parse_args(parser)
    try:
        documents = retrieve_documents(args.query, args.chroma_dir)
    except (ConnectionError, FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        parser.exit(1)
    if not documents:
        logger.error("La consulta no devolvió fragmentos.")
        parser.exit(1)
    for index, document in enumerate(documents, start=1):
        print(f"\nResultado {index}")
        print(f"Fuente: {document.metadata['source']}")
        print(f"Página: {document.metadata['page_number']}")
        print(document.page_content)
        print("-" * 80)


if __name__ == "__main__":
    main()
