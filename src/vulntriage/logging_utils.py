"""Centralised logging: console + rotating file under logs/."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler

_CONFIGURED = False


def get_logger(name: str) -> logging.Logger:
    global _CONFIGURED
    if not _CONFIGURED:
        from vulntriage.config import get_settings

        fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
        root = logging.getLogger("vulntriage")
        root.setLevel(logging.INFO)
        console = logging.StreamHandler()
        console.setFormatter(fmt)
        root.addHandler(console)
        root.propagate = False
        try:
            logs_dir = get_settings().paths.logs_dir
            logs_dir.mkdir(parents=True, exist_ok=True)
            file_handler = RotatingFileHandler(
                logs_dir / "vulntriage.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8"
            )
            file_handler.setFormatter(fmt)
            root.addHandler(file_handler)
        except OSError as exc:  # read-only or foreign-owned mount: keep console logging only
            root.warning("file logging disabled (%s)", exc)
        _CONFIGURED = True
    if not name.startswith("vulntriage"):
        name = f"vulntriage.{name}"
    return logging.getLogger(name)
