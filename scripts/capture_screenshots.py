"""Capture README screenshots from the RUNNING application (API + Streamlit must be up).

Usage:
  pip install playwright && playwright install chromium
  python scripts/capture_screenshots.py --cve CVE-2024-38475
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

OUT = Path(__file__).resolve().parents[1] / "screenshots"


def goto_page(page: Page, name: str, wait: float = 8) -> None:
    page.get_by_text(name, exact=True).first.click()
    time.sleep(wait)
    page.wait_for_load_state("networkidle")
    page.mouse.move(800, 500)
    page.mouse.wheel(0, -50000)  # back to the top of the new page
    page.mouse.move(5, 5)
    time.sleep(1.5)


def shot_at(page: Page, anchor_text: str, file: str, offset: int = -80) -> None:
    """Scroll so the anchor heading is near the top of the viewport, then screenshot the viewport."""
    el = page.get_by_text(anchor_text, exact=True).first
    el.evaluate("e => e.scrollIntoView({block: 'start'})")
    time.sleep(0.5)
    page.mouse.move(800, 500)
    page.mouse.wheel(0, offset)
    page.mouse.move(5, 5)  # keep chart toolbars (shown on hover) out of the picture
    time.sleep(1.5)
    page.screenshot(path=str(OUT / file))
    print("saved", file)


def assert_no_errors(page: Page) -> None:
    errors = page.locator("[data-testid='stException'], [data-testid='stAlertContentError']").all_inner_texts()
    if errors:
        raise RuntimeError(f"page shows errors: {errors}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8501")
    ap.add_argument("--cve", default="CVE-2024-38475")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1600, "height": 1000}, device_scale_factor=1)
        page.goto(args.url, wait_until="networkidle")
        time.sleep(8)

        assert_no_errors(page)
        page.screenshot(path=str(OUT / "01_main_dashboard.png"))
        print("saved 01_main_dashboard.png")

        goto_page(page, "Triage a CVE")
        page.locator("[data-testid='stSelectbox']").first.click()
        time.sleep(1)
        page.keyboard.type(args.cve)
        time.sleep(1)
        page.keyboard.press("Enter")
        time.sleep(3)
        page.get_by_role("button", name="Run triage").click()
        page.get_by_text("Triage report", exact=True).wait_for(timeout=240_000)
        time.sleep(4)
        assert_no_errors(page)
        shot_at(page, "Triage a CVE", "02_core_functionality.png", offset=-40)
        shot_at(page, "Per-metric prediction", "03_ml_predictions.png", offset=-260)
        shot_at(page, "Retrieved CWE weaknesses", "06_rag_agentic_workflow.png")
        shot_at(page, "Triage report", "05_genai_workflow.png")

        page.mouse.wheel(0, -20000)
        goto_page(page, "Model comparison", wait=15)
        assert_no_errors(page)
        page.screenshot(path=str(OUT / "04_deep_learning.png"))
        print("saved 04_deep_learning.png")

        goto_page(page, "Experiments", wait=10)
        assert_no_errors(page)
        page.screenshot(path=str(OUT / "07_analytics_dashboard.png"))
        print("saved 07_analytics_dashboard.png")

        goto_page(page, "Monitoring", wait=10)
        assert_no_errors(page)
        page.screenshot(path=str(OUT / "08_model_monitoring.png"))
        print("saved 08_model_monitoring.png")
        browser.close()


if __name__ == "__main__":
    main()
