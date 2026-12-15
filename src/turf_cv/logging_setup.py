"""Logging configuration for TurfCV workflows."""

from __future__ import annotations

import json
import logging
from pathlib import Path


def setup_logging(
    log_dir: Path,
    log_name: str,
    *,
    level: int = logging.INFO,
    external_level: int = logging.WARNING,
    fmt: str = "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    command_line: str | None = None,
    command_argv: list[str] | tuple[str, ...] | None = None,
) -> Path:
    """Configure root logging for TurfCV workflows."""

    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{log_name}.log"
    with log_path.open("w", encoding="utf-8") as fh:
        fh.write("# TurfCV reproducibility\n")
        fh.write(f"command: {command_line or '<unavailable>'}\n")
        if command_argv is not None:
            fh.write(
                f"argv_json: {json.dumps(list(command_argv), ensure_ascii=True)}\n"
            )
        fh.write("\n")
    root_logger = logging.getLogger()
    if root_logger.handlers:
        for handler in list(root_logger.handlers):
            root_logger.removeHandler(handler)
            handler.close()
    root_logger.setLevel(external_level)
    logging.getLogger("turf_cv").setLevel(level)
    logging.getLogger("__main__").setLevel(level)
    formatter = logging.Formatter(fmt)
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.DEBUG)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)
    return log_path


__all__ = ["setup_logging"]
