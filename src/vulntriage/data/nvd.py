"""Download CVE records from the NVD CVE API 2.0 and flatten them into rows.

API docs: https://nvd.nist.gov/developers/vulnerabilities
Without an API key NVD allows 5 requests per rolling 30 s window, so we sleep
between pages. Each 120-day publication window is cached to disk, which makes
the download resumable if it is interrupted.
"""

from __future__ import annotations

import gzip
import json
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Iterator

import requests

from vulntriage.logging_utils import get_logger

log = get_logger(__name__)

NVD_URL = "https://services.nvd.nist.gov/rest/json/cves/2.0"
PAGE_SIZE = 2000
MAX_WINDOW_DAYS = 119  # API limit is 120 days per pubStartDate/pubEndDate range
NVD_SOURCE = "nvd@nist.gov"
PLACEHOLDER_CWES = {"NVD-CWE-Other", "NVD-CWE-noinfo"}


def date_windows(start: date, end: date) -> Iterator[tuple[date, date]]:
    cur = start
    while cur < end:
        nxt = min(cur + timedelta(days=MAX_WINDOW_DAYS), end)
        yield cur, nxt
        cur = nxt


def _pick_cvss31(metrics: dict[str, Any]) -> tuple[str | None, str | None, float | None]:
    """Return (vector, source_type, base_score). Prefer NVD's own Primary score; fall back to a CNA score."""
    entries = metrics.get("cvssMetricV31") or []
    primary = [m for m in entries if m.get("source") == NVD_SOURCE]
    chosen = primary[0] if primary else (entries[0] if entries else None)
    if chosen is None:
        return None, None, None
    label = "nvd" if chosen.get("source") == NVD_SOURCE else "cna"
    data = chosen["cvssData"]
    return data["vectorString"], label, data.get("baseScore")


def _pick_cwes(weaknesses: list[dict[str, Any]]) -> list[str]:
    """CWE ids, NVD-assigned first; placeholder values are dropped."""
    ordered = sorted(weaknesses or [], key=lambda w: 0 if w.get("source") == NVD_SOURCE else 1)
    out: list[str] = []
    for w in ordered:
        for d in w.get("description", []):
            val = d.get("value", "")
            if val.startswith("CWE-") and val not in PLACEHOLDER_CWES and val not in out:
                out.append(val)
    return out


def flatten_record(item: dict[str, Any]) -> dict[str, Any]:
    cve = item["cve"]
    desc = next((d["value"] for d in cve.get("descriptions", []) if d.get("lang") == "en"), "")
    vector, vector_source, score = _pick_cvss31(cve.get("metrics", {}))
    return {
        "cve_id": cve["id"],
        "published": cve.get("published"),
        "vuln_status": cve.get("vulnStatus"),
        "source_identifier": cve.get("sourceIdentifier"),
        "description": desc,
        "cvss31_vector": vector,
        "cvss31_source": vector_source,
        "cvss31_score_nvd": score,
        "cwe_ids": _pick_cwes(cve.get("weaknesses", [])),
        "n_references": len(cve.get("references", [])),
        "in_kev_nvd": bool(cve.get("cisaExploitAdd")),
    }


def _get_page(session: requests.Session, params: dict[str, Any], api_key: str | None) -> dict[str, Any]:
    headers = {"apiKey": api_key} if api_key else {}
    for attempt in range(6):
        try:
            resp = session.get(NVD_URL, params=params, headers=headers, timeout=120)
            if resp.status_code == 200:
                return resp.json()
            log.warning("NVD returned %s (attempt %d); backing off", resp.status_code, attempt + 1)
        except requests.RequestException as exc:
            log.warning("NVD request failed (%s), attempt %d", exc, attempt + 1)
        time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"NVD request failed after retries: {params}")


def download_window(
    start: date, end: date, out_dir: Path, api_key: str | None = None, session: requests.Session | None = None
) -> Path:
    out_path = out_dir / f"nvd_{start.isoformat()}_{end.isoformat()}.jsonl.gz"
    if out_path.exists():
        log.info("cached: %s", out_path.name)
        return out_path
    session = session or requests.Session()
    pause = 0.8 if api_key else 6.5
    rows: list[dict[str, Any]] = []
    start_index, total = 0, None
    while total is None or start_index < total:
        params = {
            "pubStartDate": f"{start.isoformat()}T00:00:00.000",
            "pubEndDate": f"{end.isoformat()}T00:00:00.000",
            "resultsPerPage": PAGE_SIZE,
            "startIndex": start_index,
        }
        page = _get_page(session, params, api_key)
        total = page.get("totalResults", 0)
        rows.extend(flatten_record(v) for v in page.get("vulnerabilities", []))
        start_index += PAGE_SIZE
        log.info("%s..%s: %d/%d", start, end, min(start_index, total), total)
        time.sleep(pause)
    tmp = out_path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    tmp.replace(out_path)
    return out_path


def download_range(start: date, end: date, out_dir: Path, api_key: str | None = None) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    return [download_window(s, e, out_dir, api_key, session) for s, e in date_windows(start, end)]


def read_cached(out_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(out_dir.glob("nvd_*.jsonl.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            rows.extend(json.loads(line) for line in fh)
    return rows
