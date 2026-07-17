"""Small logging setup shared by command-line scripts."""

import logging


def configure_logging(level: int = logging.INFO) -> None:
    """Configure readable console logs once."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
