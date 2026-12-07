"""Configuration loading.

The YAML file holds defaults; environment variables (optionally from a .env file)
override the deployment-specific settings so nothing machine-specific is committed.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "config.yaml"


def _load_dotenv(path: Path) -> None:
    """Minimal .env reader (KEY=VALUE lines); existing env vars win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


@dataclass(frozen=True)
class Paths:
    raw_dir: Path
    processed_dir: Path
    models_dir: Path
    results_dir: Path
    figures_dir: Path
    logs_dir: Path
    mlflow_dir: Path

    def ensure(self) -> None:
        for p in self.__dict__.values():
            p.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class Settings:
    raw: dict[str, Any]
    paths: Paths

    def section(self, name: str) -> dict[str, Any]:
        return dict(self.raw.get(name, {}))

    @property
    def data(self) -> dict[str, Any]:
        return self.section("data")

    @property
    def classical(self) -> dict[str, Any]:
        return self.section("classical")

    @property
    def transformer(self) -> dict[str, Any]:
        return self.section("transformer")

    @property
    def rag(self) -> dict[str, Any]:
        return self.section("rag")

    @property
    def llm(self) -> dict[str, Any]:
        cfg = self.section("llm")
        cfg["backend"] = os.getenv("VT_LLM_BACKEND", cfg.get("backend", "transformers"))
        cfg["hf_model"] = os.getenv("VT_HF_MODEL", cfg.get("hf_model"))
        cfg["ollama_model"] = os.getenv("VT_OLLAMA_MODEL", cfg.get("ollama_model"))
        cfg["ollama_url"] = os.getenv("VT_OLLAMA_URL", cfg.get("ollama_url"))
        return cfg

    @property
    def api(self) -> dict[str, Any]:
        cfg = self.section("api")
        cfg["host"] = os.getenv("VT_API_HOST", cfg.get("host", "127.0.0.1"))
        cfg["port"] = int(os.getenv("VT_API_PORT", cfg.get("port", 8000)))
        return cfg

    @property
    def monitoring(self) -> dict[str, Any]:
        return self.section("monitoring")

    @property
    def nvd_api_key(self) -> str | None:
        return os.getenv("NVD_API_KEY") or None


@lru_cache(maxsize=4)
def get_settings(config_path: str | None = None) -> Settings:
    _load_dotenv(PROJECT_ROOT / ".env")
    path = Path(config_path or os.getenv("VT_CONFIG", DEFAULT_CONFIG))
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    p = raw["paths"]
    paths = Paths(**{k: (PROJECT_ROOT / v) for k, v in p.items()})
    return Settings(raw=raw, paths=paths)
