"""MITRE CWE catalog: download, parse the XML and build retrieval chunks.

Source: https://cwe.mitre.org/data/downloads.html (terms of use: free to use,
see https://cwe.mitre.org/about/termsofuse.html).

`Observed_Examples` are deliberately NOT indexed: they quote real CVE ids and
descriptions, which would leak test-set answers into the retrieval corpus.
"""

from __future__ import annotations

import io
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

import requests

from vulntriage.logging_utils import get_logger

log = get_logger(__name__)

CWE_URL = "https://cwe.mitre.org/data/xml/cwec_latest.xml.zip"
CATALOG_JSON = "cwe_catalog.json"


@dataclass
class CweEntry:
    cwe_id: str
    name: str
    abstraction: str
    status: str
    description: str
    extended_description: str = ""
    alternate_terms: list[str] = field(default_factory=list)
    consequences: list[str] = field(default_factory=list)
    mitigations: list[dict[str, str]] = field(default_factory=list)
    parents: list[str] = field(default_factory=list)
    likelihood_of_exploit: str = ""

    def overview_text(self) -> str:
        parts = [f"{self.cwe_id}: {self.name}.", self.description, self.extended_description]
        if self.alternate_terms:
            parts.append("Also known as: " + "; ".join(self.alternate_terms) + ".")
        if self.consequences:
            parts.append("Consequences: " + "; ".join(self.consequences) + ".")
        return " ".join(p for p in parts if p).strip()


def _text(el: ET.Element | None) -> str:
    if el is None:
        return ""
    return re.sub(r"\s+", " ", " ".join(el.itertext())).strip()


def parse_catalog_xml(xml_bytes: bytes) -> list[CweEntry]:
    root = ET.fromstring(xml_bytes)
    ns = {"c": root.tag.split("}")[0][1:]}
    entries: list[CweEntry] = []
    for w in root.iterfind(".//c:Weaknesses/c:Weakness", ns):
        if w.get("Status") == "Deprecated":
            continue
        cid = f"CWE-{w.get('ID')}"
        alt = [_text(t.find("c:Term", ns)) for t in w.iterfind("c:Alternate_Terms/c:Alternate_Term", ns)]
        cons = []
        for c in w.iterfind("c:Common_Consequences/c:Consequence", ns):
            scopes = ",".join(_text(s) for s in c.iterfind("c:Scope", ns))
            impacts = ",".join(_text(i) for i in c.iterfind("c:Impact", ns))
            cons.append(f"{scopes}: {impacts}")
        mits = []
        for m in w.iterfind("c:Potential_Mitigations/c:Mitigation", ns):
            desc = _text(m.find("c:Description", ns))
            if desc:
                mits.append({"phase": _text(m.find("c:Phase", ns)), "text": desc[:900]})
        parents = [
            f"CWE-{r.get('CWE_ID')}"
            for r in w.iterfind("c:Related_Weaknesses/c:Related_Weakness", ns)
            if r.get("Nature") == "ChildOf"
        ]
        entries.append(
            CweEntry(
                cwe_id=cid,
                name=w.get("Name", ""),
                abstraction=w.get("Abstraction", ""),
                status=w.get("Status", ""),
                description=_text(w.find("c:Description", ns)),
                extended_description=_text(w.find("c:Extended_Description", ns))[:2500],
                alternate_terms=[a for a in alt if a],
                consequences=cons,
                mitigations=mits,
                parents=sorted(set(parents)),
                likelihood_of_exploit=_text(w.find("c:Likelihood_Of_Exploit", ns)),
            )
        )
    return entries


def download_catalog(raw_dir: Path) -> Path:
    out = raw_dir / CATALOG_JSON
    if out.exists():
        log.info("cached: %s", out.name)
        return out
    raw_dir.mkdir(parents=True, exist_ok=True)
    resp = requests.get(CWE_URL, timeout=120)
    resp.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        name = next(n for n in zf.namelist() if n.endswith(".xml"))
        version = name.removesuffix(".xml")
        entries = parse_catalog_xml(zf.read(name))
    payload = {"source": CWE_URL, "version": version, "entries": [asdict(e) for e in entries]}
    out.write_text(json.dumps(payload), encoding="utf-8")
    log.info("CWE catalog %s: %d weaknesses", version, len(entries))
    return out


def load_catalog(raw_dir: Path) -> dict[str, CweEntry]:
    payload = json.loads((raw_dir / CATALOG_JSON).read_text(encoding="utf-8"))
    return {e["cwe_id"]: CweEntry(**e) for e in payload["entries"]}


def chunk_words(text: str, size: int = 160, overlap: int = 40) -> list[str]:
    """Fixed-size word windows with overlap. Short texts give one chunk."""
    words = text.split()
    if len(words) <= size:
        return [text]
    step = size - overlap
    return [" ".join(words[i : i + size]) for i in range(0, len(words) - overlap, step)]


def build_chunks(catalog: dict[str, CweEntry]) -> list[dict[str, str]]:
    chunks = []
    for entry in catalog.values():
        for i, piece in enumerate(chunk_words(entry.overview_text())):
            # Every chunk keeps the CWE id + name so a mid-document window still identifies its source.
            text = piece if i == 0 else f"{entry.cwe_id}: {entry.name}. {piece}"
            chunks.append({"chunk_id": f"{entry.cwe_id}#{i}", "cwe_id": entry.cwe_id, "text": text})
    return chunks
