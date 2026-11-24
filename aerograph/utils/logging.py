"""Logging configuration for AeroGraph."""

from __future__ import annotations

import logging
import sys

from rich.logging import RichHandler


def setup_logging(level: str = "INFO") -> logging.Logger:
    """Configure structured logging with Rich handler.

    Args:
        level: Logging level string (DEBUG, INFO, WARNING, ERROR, CRITICAL).

    Returns:
        Configured root logger for AeroGraph.
    """
    logger = logging.getLogger("aerograph")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    # Remove existing handlers
    logger.handlers.clear()

    # Rich handler for pretty console output
    rich_handler = RichHandler(
        level=getattr(logging, level.upper(), logging.INFO),
        rich_tracebacks=True,
        markup=True,
        show_time=True,
        show_path=True,
    )
    rich_handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(rich_handler)

    # Suppress noisy third-party loggers
    logging.getLogger("neo4j").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    return logger


def get_logger(name: str) -> logging.Logger:
    """Get a child logger under the aerograph namespace.

    Args:
        name: Logger name, typically __name__ of the calling module.

    Returns:
        A child logger instance.
    """
    return logging.getLogger(f"aerograph.{name}")
