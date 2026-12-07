import pandas as pd

from vulntriage.data.cwe import chunk_words, parse_catalog_xml
from vulntriage.data.nvd import date_windows, flatten_record
from vulntriage.data.prepare import assign_split, validate_and_label

GOOD = "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H"


def _row(cve, desc, vector=GOOD, status="Analyzed", published="2023-03-01T10:00:00.000", score=9.8):
    return {"cve_id": cve, "published": published, "vuln_status": status, "description": desc,
            "cvss31_vector": vector, "cvss31_source": "nvd", "cvss31_score_nvd": score, "cwe_ids": ["CWE-89"]}


def test_validation_drops_rejected_short_and_duplicates():
    long = "SQL injection in the admin panel allows remote attackers to run arbitrary SQL commands."
    rows = [
        _row("CVE-2023-0001", long),
        _row("CVE-2023-0001", long),                                    # duplicate id
        _row("CVE-2023-0002", "** REJECT ** DO NOT USE THIS CANDIDATE NUMBER. Reason: duplicate."),
        _row("CVE-2023-0003", long, status="Rejected"),
        _row("CVE-2023-0004", "too short"),
        _row("CVE-2023-0005", long, vector="CVSS:3.1/AV:Q/AC:L"),       # malformed -> unlabelled, kept
        _row("CVE-2023-0006", long, vector=None, score=None),           # no vector -> unlabelled, kept
    ]
    df, rep = validate_and_label(rows, min_chars=40)
    assert set(df["cve_id"]) == {"CVE-2023-0001", "CVE-2023-0005", "CVE-2023-0006"}
    assert rep.dropped == {"duplicate_id": 1, "rejected_or_disputed": 2, "description_too_short": 1}
    assert df.set_index("cve_id").loc["CVE-2023-0001", "base_score"] == 9.8
    assert not df.set_index("cve_id").loc["CVE-2023-0005", "has_vector"]
    assert rep.formula_checked == 1 and rep.formula_mismatches == 0


def test_temporal_split_boundaries():
    pub = pd.to_datetime(pd.Series(["2023-12-31", "2024-01-01", "2024-06-30", "2024-07-01", "2025-07-01"]))
    assert assign_split(pub, "2024-01-01", "2024-07-01", "2025-07-01").tolist() == [
        "train", "val", "val", "test", "monitor"]


def test_flatten_prefers_nvd_primary_and_skips_placeholder_cwes():
    item = {"cve": {
        "id": "CVE-2024-1", "published": "2024-01-02", "vulnStatus": "Analyzed",
        "descriptions": [{"lang": "es", "value": "x"}, {"lang": "en", "value": "English text"}],
        "metrics": {"cvssMetricV31": [
            {"source": "cna@example.com", "type": "Secondary", "cvssData": {"vectorString": "CVSS:3.1/AV:L/AC:L/PR:L/UI:N/S:U/C:L/I:N/A:N", "baseScore": 3.3}},
            {"source": "nvd@nist.gov", "type": "Primary", "cvssData": {"vectorString": GOOD, "baseScore": 9.8}},
        ]},
        "weaknesses": [{"source": "nvd@nist.gov", "description": [{"value": "NVD-CWE-noinfo"}]},
                       {"source": "cna@example.com", "description": [{"value": "CWE-79"}]}],
        "references": [{}, {}],
    }}
    r = flatten_record(item)
    assert r["description"] == "English text"
    assert r["cvss31_vector"] == GOOD and r["cvss31_source"] == "nvd" and r["cvss31_score_nvd"] == 9.8
    assert r["cwe_ids"] == ["CWE-79"]
    assert r["n_references"] == 2


def test_date_windows_cover_range_within_api_limit():
    from datetime import date

    ws = list(date_windows(date(2024, 1, 1), date(2024, 12, 31)))
    assert ws[0][0] == date(2024, 1, 1) and ws[-1][1] == date(2024, 12, 31)
    assert all((b - a).days <= 119 for a, b in ws)
    assert all(ws[i][1] == ws[i + 1][0] for i in range(len(ws) - 1))


def test_chunking_overlaps_and_covers_text():
    words = [f"w{i}" for i in range(400)]
    chunks = chunk_words(" ".join(words), size=160, overlap=40)
    assert chunks[0].split()[0] == "w0"
    assert chunks[-1].split()[-1] == "w399"
    assert chunks[1].split()[0] == "w120"


def test_parse_catalog_xml_extracts_fields():
    xml = b"""<?xml version="1.0"?>
<Weakness_Catalog xmlns="http://cwe.mitre.org/cwe-7" xmlns:html="http://www.w3.org/1999/xhtml">
 <Weaknesses>
  <Weakness ID="89" Name="SQL Injection" Abstraction="Base" Status="Stable">
   <Description>The product constructs SQL commands from input.</Description>
   <Related_Weaknesses><Related_Weakness Nature="ChildOf" CWE_ID="943"/></Related_Weaknesses>
   <Potential_Mitigations><Mitigation><Phase>Implementation</Phase>
     <Description><html:p>Use parameterized queries.</html:p></Description></Mitigation></Potential_Mitigations>
   <Observed_Examples><Observed_Example><Reference>CVE-2099-0001</Reference></Observed_Example></Observed_Examples>
  </Weakness>
  <Weakness ID="1" Name="Old" Abstraction="Base" Status="Deprecated"><Description>x</Description></Weakness>
 </Weaknesses>
</Weakness_Catalog>"""
    entries = parse_catalog_xml(xml)
    assert len(entries) == 1
    e = entries[0]
    assert e.cwe_id == "CWE-89" and e.parents == ["CWE-943"]
    assert e.mitigations == [{"phase": "Implementation", "text": "Use parameterized queries."}]
    assert "CVE-2099" not in e.overview_text()  # observed examples are not indexed
