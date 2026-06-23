"""
logger.py — Centralized logging setup for the Redrob Ranking Challenge.

Provides:
  - get_logger(name): Returns a configured logger for any module.
  - setup_logging(config): One-time initialisation of handlers.
  - ProgressLogger: A lightweight progress tracker for long loops.
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path
from typing import Optional

# Lazily imported to avoid circular deps
_logging_initialised = False


def setup_logging(
    level: str = "INFO",
    log_format: str = "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt: str = "%Y-%m-%d %H:%M:%S",
    log_file: Optional[Path] = None,
    console: bool = True,
) -> None:
    """
    One-time initialisation of the root logger.

    Args:
        level:      Logging level string, e.g. "INFO", "DEBUG".
        log_format: Log line format.
        datefmt:    Datetime format string.
        log_file:   If provided, logs are also written to this file.
        console:    If True, logs are written to stdout.
    """
    global _logging_initialised

    if _logging_initialised:
        return

    numeric_level = getattr(logging, level.upper(), logging.INFO)
    formatter = logging.Formatter(fmt=log_format, datefmt=datefmt)

    root_logger = logging.getLogger()
    root_logger.setLevel(numeric_level)

    # Remove existing handlers to avoid duplicates if called again
    root_logger.handlers.clear()

    if console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(numeric_level)
        console_handler.setFormatter(formatter)
        root_logger.addHandler(console_handler)

    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)

    _logging_initialised = True


def setup_logging_from_config(config: "Config", logs_dir: Optional[Path] = None) -> None:  # type: ignore[name-defined]
    """
    Convenience wrapper that reads logging settings from Config.

    Args:
        config:    Loaded Config instance.
        logs_dir:  Override the logs directory. Defaults to config.paths.logs_dir.
    """
    from src.config import Config  # local import to avoid circular

    resolved_logs_dir = logs_dir or config.paths.logs_dir
    log_file = resolved_logs_dir / config.logging.file

    setup_logging(
        level=config.logging.level,
        log_format=config.logging.format,
        datefmt=config.logging.datefmt,
        log_file=log_file,
        console=config.logging.console,
    )


def get_logger(name: str) -> logging.Logger:
    """
    Get a named logger. Call setup_logging() once before using.

    Args:
        name: Module name, typically __name__.

    Returns:
        logging.Logger instance.
    """
    return logging.getLogger(name)


# ---------------------------------------------------------------------------
# Progress Logger
# ---------------------------------------------------------------------------

class ProgressLogger:
    """
    Lightweight progress tracker that logs at regular intervals.
    Zero dependency — uses only stdlib logging.

    Usage:
        progress = ProgressLogger(total=100_000, name="loader", interval=10_000)
        for item in iterable:
            process(item)
            progress.step()
        progress.done()
    """

    def __init__(
        self,
        total: int,
        name: str = "progress",
        interval: int = 10_000,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        """
        Args:
            total:    Total expected items.
            name:     Label for log messages.
            interval: Log every N items.
            logger:   Logger to write to. Defaults to a named logger.
        """
        self.total = total
        self.name = name
        self.interval = interval
        self.logger = logger or get_logger(f"progress.{name}")
        self._count = 0
        self._start = time.perf_counter()
        self._last_log_count = 0

    def step(self, n: int = 1) -> None:
        """Increment counter by n and log if interval reached."""
        self._count += n
        if self._count - self._last_log_count >= self.interval:
            self._log()
            self._last_log_count = self._count

    def _log(self) -> None:
        elapsed = time.perf_counter() - self._start
        pct = (self._count / self.total * 100) if self.total > 0 else 0.0
        rate = self._count / elapsed if elapsed > 0 else 0.0
        eta_s = (self.total - self._count) / rate if rate > 0 else float("inf")
        self.logger.info(
            "[%s] %d / %d (%.1f%%) | %.0f items/sec | ETA %.0fs",
            self.name,
            self._count,
            self.total,
            pct,
            rate,
            eta_s,
        )

    def done(self) -> None:
        """Log final completion message."""
        elapsed = time.perf_counter() - self._start
        rate = self._count / elapsed if elapsed > 0 else 0.0
        self.logger.info(
            "[%s] Complete — %d items in %.2fs (%.0f items/sec)",
            self.name,
            self._count,
            elapsed,
            rate,
        )
