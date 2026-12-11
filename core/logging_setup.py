"""Logging setup: rotating file log in data/logs plus console output when a console exists."""
from __future__ import annotations

import logging
import os
import sys
import threading
from logging.handlers import RotatingFileHandler

from core.config_loader import LOGS_DIR

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)-20s | %(message)s"
LOG_FILE_NAME = "vision.log"
LOG_MAX_BYTES = 1_000_000
LOG_BACKUP_COUNT = 3


def configure_logging(level_name: str = "INFO") -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    has_console = _ensure_standard_streams()

    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(_resolve_level(level_name))
    formatter = logging.Formatter(LOG_FORMAT)

    file_handler = RotatingFileHandler(
        LOGS_DIR / LOG_FILE_NAME, maxBytes=LOG_MAX_BYTES, backupCount=LOG_BACKUP_COUNT, encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)

    if has_console:
        console_handler = logging.StreamHandler(sys.stderr)
        console_handler.setFormatter(formatter)
        root.addHandler(console_handler)

    for noisy_logger in ("PIL", "matplotlib", "urllib3", "comtypes"):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)

    sys.excepthook = _log_uncaught_exception
    threading.excepthook = _log_thread_exception


def set_log_level(level_name: str) -> None:
    logging.getLogger().setLevel(_resolve_level(level_name))


def _resolve_level(level_name: str) -> int:
    return getattr(logging, str(level_name).upper(), logging.INFO)


def _ensure_standard_streams() -> bool:
    """pythonw.exe has no stdout/stderr; libraries that print would crash without these."""
    has_console = sys.stderr is not None
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")
    return has_console


def _log_uncaught_exception(exc_type, exc_value, exc_traceback) -> None:
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc_value, exc_traceback)
        return
    logging.getLogger("vision").critical("Uncaught exception", exc_info=(exc_type, exc_value, exc_traceback))


def _log_thread_exception(args: threading.ExceptHookArgs) -> None:
    thread_name = args.thread.name if args.thread else "unknown"
    logging.getLogger("vision").critical(
        "Uncaught exception in thread %s", thread_name, exc_info=(args.exc_type, args.exc_value, args.exc_traceback)
    )
