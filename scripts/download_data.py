"""Download all raw data: NVD CVE records, the MITRE CWE catalog and the CISA KEV catalog.

Usage (from the project root):  python scripts/download_data.py
Re-running is safe: finished NVD windows are cached and skipped.
"""

from __future__ import annotations

import argparse
from datetime import date

from vulntriage.config import get_settings
from vulntriage.data import cwe, kev, nvd
from vulntriage.logging_utils import get_logger

log = get_logger("download")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", help="override data.nvd_start (YYYY-MM-DD)")
    parser.add_argument("--end", help="override data.nvd_end (YYYY-MM-DD)")
    parser.add_argument("--skip-nvd", action="store_true")
    args = parser.parse_args()

    s = get_settings()
    s.paths.ensure()
    raw = s.paths.raw_dir

    cwe.download_catalog(raw)
    kev.download_catalog(raw)
    if not args.skip_nvd:
        start = date.fromisoformat(args.start or s.data["nvd_start"])
        end = date.fromisoformat(args.end or s.data["nvd_end"])
        if s.nvd_api_key is None:
            log.info("No NVD_API_KEY set: using the public rate limit (slower, ~6.5 s per page).")
        nvd.download_range(start, end, raw / "nvd", s.nvd_api_key)
    log.info("Raw data ready in %s", raw)


if __name__ == "__main__":
    main()
