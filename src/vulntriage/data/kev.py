"""CISA Known Exploited Vulnerabilities (KEV) catalog.

Source: https://www.cisa.gov/known-exploited-vulnerabilities-catalog (public domain, US government work).
Used as an exploitation flag shown next to predictions, and as an analysis slice in evaluation.
"""

from __future__ import annotations

import json
from pathlib import Path

import requests

from vulntriage.logging_utils import get_logger

log = get_logger(__name__)

KEV_URL = "https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json"
KEV_FILE = "kev.json"


def download_catalog(raw_dir: Path) -> Path:
    out = raw_dir / KEV_FILE
    if out.exists():
        log.info("cached: %s", out.name)
        return out
    raw_dir.mkdir(parents=True, exist_ok=True)
    resp = requests.get(KEV_URL, timeout=120)
    resp.raise_for_status()
    data = resp.json()
    out.write_text(json.dumps(data), encoding="utf-8")
    log.info("KEV catalog %s: %d entries", data.get("catalogVersion"), len(data.get("vulnerabilities", [])))
    return out


def load_kev_ids(raw_dir: Path) -> set[str]:
    path = raw_dir / KEV_FILE
    if not path.exists():
        return set()
    data = json.loads(path.read_text(encoding="utf-8"))
    return {v["cveID"] for v in data.get("vulnerabilities", [])}
