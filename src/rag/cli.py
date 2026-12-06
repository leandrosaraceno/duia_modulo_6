import logging
from argparse import ArgumentParser, Namespace


def parse_args(parser: ArgumentParser) -> Namespace:
    """Procesa los argumentos de consola y configura el nivel de registro del RAG."""
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
        help="Nivel de detalle de los logs del RAG (por defecto: INFO).",
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger(__package__).setLevel(args.log_level)
    return args
