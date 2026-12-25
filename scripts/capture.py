import subprocess
import sys
import time
import urllib.request

from playwright.sync_api import sync_playwright

url = "http://127.0.0.1:8593"
proc = subprocess.Popen(
    [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        "app.py",
        "--server.port=8593",
        "--server.headless=true",
        "--server.address=127.0.0.1",
    ]
)
try:
    for _ in range(60):
        try:
            urllib.request.urlopen(url, timeout=1)
            break
        except OSError:
            time.sleep(0.5)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome")
        page = browser.new_page(viewport={"width": 1440, "height": 950})
        page.goto(url)
        page.locator(".js-plotly-plot").first.wait_for()
        page.wait_for_timeout(1700)
        print(page.title())
        assert not page.locator('[data-testid="stException"]').count()
        page.screenshot(path="docs/assets/dashboard.png")
        for name in [
            "Engine detail",
            "Decision simulator",
            "Benchmark",
            "Method & limits",
        ]:
            page.get_by_role("tab", name=name).click()
        browser.close()
finally:
    proc.terminate()
    proc.wait()
