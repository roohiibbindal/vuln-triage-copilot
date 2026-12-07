# Dataset card

All figures below come from `evaluation/results/data_report.json`, which `scripts/preprocess.py`
writes. Exact counts change if you download on a different day: NVD keeps analysing and
re-scoring CVEs, and KEV grows.

## Sources

| Source | What is used | Access | Terms |
|---|---|---|---|
| [NVD CVE API 2.0](https://nvd.nist.gov/developers/vulnerabilities) | English description, CVSS v3.1 vector (NVD Primary score preferred, CNA score as fallback), CWE ids, status, published date | `scripts/download_data.py`, 120-day windows, cached per window | US government work; NVD asks API users to show its notice ("This product uses the NVD API but is not endorsed or certified by the NVD.") |
| [MITRE CWE catalog](https://cwe.mitre.org/data/downloads.html) v5.0 | Weakness name, description, extended description, alternate terms, consequences, mitigations, ChildOf links | XML zip, parsed by `vulntriage/data/cwe.py` | [CWE terms of use](https://cwe.mitre.org/about/termsofuse.html) |
| [CISA KEV](https://www.cisa.gov/known-exploited-vulnerabilities-catalog) | CVE ids with confirmed exploitation (1,814 entries in catalog 2026.12.04) | JSON feed | Public domain |

## Validation and cleaning (download of 2026-12-06)

| Step | Rows |
|---|---|
| Raw records (published 2022-01-01 to 2026-06-30) | 185,182 |
| Dropped: rejected or disputed | 7,362 |
| Dropped: description under 40 characters | 85 |
| Clean | 177,735 |
| With a parseable CVSS v3.1 vector (labelled) | 171,290 |

**Formula check.** `vulntriage/cvss.py` recomputes the base score for every labelled vector. It
matches the score NVD published for **171,290 of 171,290** vectors.

## Temporal split

| Split | Published | Rows | Labelled | Label source NVD / CNA | KEV CVEs |
|---|---|---|---|---|---|
| train | 2022-01-01 to 2023-12-31 | 53,848 | 53,751 | 50,200 / 3,551 | 297 |
| val | 2024-01-01 to 2024-06-30 | 20,363 | 19,905 | 12,158 / 7,747 | 71 |
| test | 2024-07-01 to 2025-06-30 | 43,193 | 41,743 | 19,773 / 21,970 | 203 |
| monitor | 2025-07-01 to 2026-06-30 | 60,331 | 55,891 | 18,623 / 37,268 | 197 |

The label source shifts a lot over time. In training, 93% of vectors were scored by NIST
analysts. In the test window that share is 47%, and in the monitor window it is 33%. The rest are
scored by the CNA (often the vendor). This is the NVD enrichment backlog that motivates the project,
and it is also a source of label drift: the model learns NVD's scoring habits and is tested
largely on vendor scoring (see the "by label source" results).

## Labels

* 8 CVSS v3.1 base metrics, each a separate classification target.
* Class imbalance (train): AV is 74.1% Network and 0.85% Physical; AC is 96.2% Low; PR High is
  10.4%; A:Low is 1.8%. Full table: `class_distribution_train` in the data report.
* Derived base score and severity (NONE/LOW/MEDIUM/HIGH/CRITICAL). LOW is 1.7% of train vectors and
  NONE is about 0.
* CWE: 93.5% of clean rows have at least one CWE id (placeholders `NVD-CWE-Other` and
  `NVD-CWE-noinfo` removed), with 700 distinct primary CWEs.

## Text

Descriptions are 40 to 3,997 characters (median 292). Only whitespace is normalised. Version strings,
paths and identifiers are kept because they carry signal: a "kernel" path suggests local access,
and "XSS" suggests user interaction plus a scope change.

## Known data issues

* CNA and NVD scores for the same CVE can disagree. Only one vector per CVE is kept (NVD first).
* Some descriptions are too thin to score ("data races can occur in unlock"). NVD still assigns a
  full vector to these, and they make up most of the largest errors.
* 3% of test-window CVEs and 7% of monitor-window CVEs had no vector at download time. They are kept
  for the drift statistics but not for supervised evaluation.
