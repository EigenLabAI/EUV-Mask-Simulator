"""Browser end-to-end tests of the Streamlit front end (Playwright).

These start the real app server, open it in a browser and use it the way a person
would: read the page, pick a preset, press buttons, switch tabs.

Run:  pytest -m e2e                            (Chromium from `playwright install`)
      pytest -m e2e --browser-channel chrome   (a local Google Chrome)
Set SAVE_SCREENSHOTS=docs/images to refresh the README screenshots.
"""

from __future__ import annotations

import os
import re
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

pytest.importorskip("playwright")
from playwright.sync_api import Page, expect  # noqa: E402

pytestmark = pytest.mark.e2e
ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = Path(__file__).parent / "artifacts"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="session")
def app_url():
    port = _free_port()
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(ROOT / "app" / "streamlit_app.py"),
            "--server.headless",
            "true",
            "--server.port",
            str(port),
            "--server.address",
            "127.0.0.1",
            "--browser.gatherUsageStats",
            "false",
        ],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    url = f"http://127.0.0.1:{port}"
    for _ in range(120):
        try:
            urllib.request.urlopen(url + "/_stcore/health", timeout=1)
            break
        except OSError:
            time.sleep(0.5)
    else:
        proc.kill()
        raise RuntimeError("Streamlit server did not start")
    yield url
    proc.terminate()
    proc.wait(timeout=10)


def _shot(page: Page, name: str) -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    page.screenshot(path=str(ARTIFACTS / f"{name}.png"), full_page=True)
    target = os.environ.get("SAVE_SCREENSHOTS")
    if target:
        (ROOT / target).mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(ROOT / target / f"app_{name}.png"), full_page=False)


def _wait_idle(page: Page) -> None:
    """Wait until Streamlit has finished rerunning the script."""
    page.wait_for_timeout(300)
    expect(page.get_by_test_id("stStatusWidget")).to_have_count(0, timeout=120_000)


def _tab(page: Page, name: str) -> None:
    page.get_by_role("tab", name=name).click()
    _wait_idle(page)


def _metric(page: Page, label: str):
    return (
        page.get_by_test_id("stMetric")
        .filter(has=page.get_by_text(label, exact=True))
        .get_by_test_id("stMetricValue")
    )


@pytest.fixture
def app(page: Page, app_url: str) -> Page:
    page.set_viewport_size({"width": 1500, "height": 950})
    page.goto(app_url)
    expect(page.get_by_role("heading", name="EUV Mask Simulator")).to_be_visible(timeout=60_000)
    _wait_idle(page)
    return page


def test_overview(app: Page):
    expect(app.get_by_role("tab", name="Through focus")).to_be_visible()
    expect(app.get_by_text("Pipeline.")).to_be_visible()
    expect(_metric(app, "Validation checks")).to_have_text(re.compile(r"(\d+)/\1"))
    _shot(app, "overview")


def test_blank_and_diffraction(app: Page):
    _tab(app, "Blank & absorber")
    panel = app.get_by_role("tabpanel", name="Blank & absorber")
    expect(_metric(app, "Blank reflectance")).to_contain_text("%")
    expect(panel.locator("img").first).to_be_visible(timeout=60_000)
    _shot(app, "blank")
    _tab(app, "Diffraction")
    expect(_metric(app, "Order imbalance (TE)")).to_contain_text("%")
    expect(app.get_by_role("button", name="Download orders (CSV)")).to_be_visible()
    _shot(app, "diffraction")


def test_through_focus(app: Page):
    _tab(app, "Through focus")
    panel = app.get_by_role("tabpanel", name="Through focus")
    expect(_metric(app, "Best focus (rigorous)")).to_contain_text("nm", timeout=120_000)
    expect(panel.locator("img").first).to_be_visible(timeout=60_000)
    _shot(app, "through_focus")


def test_3d_view(app: Page):
    _tab(app, "3-D view")
    panel = app.get_by_role("tabpanel", name="3-D view")
    expect(panel.locator("img").first).to_be_visible(timeout=60_000)
    expect(_metric(app, "Absorber height")).to_have_text("60 nm")
    _shot(app, "view3d")


def test_defects(app: Page):
    _tab(app, "Defects")
    panel = app.get_by_role("tabpanel", name="Defects")
    expect(_metric(app, "Defect phase")).to_contain_text("°")
    expect(panel.locator("img").first).to_be_visible(timeout=60_000)
    _shot(app, "defects")


def test_opc(app: Page):
    _tab(app, "OPC & ILT")
    app.get_by_role("button", name="Correct the mask").click()
    _wait_idle(app)
    expect(_metric(app, "Rule violations")).to_have_text("0", timeout=120_000)
    panel = app.get_by_role("tabpanel", name="OPC & ILT")
    expect(panel.locator("img").first).to_be_visible()
    expect(
        app.get_by_role("button", name="Download corrected mask (GDSII, mask scale)")
    ).to_be_visible()
    _shot(app, "opc")


def test_validation_and_theory(app: Page):
    _tab(app, "Validation")
    expect(_metric(app, "Checks passed")).to_have_text(re.compile(r"(\d+)/\1"), timeout=60_000)
    _shot(app, "validation")
    _tab(app, "Theory")
    expect(app.get_by_text("What this model is not")).to_be_visible()
