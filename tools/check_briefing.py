"""Render each local slide with an existing headless Chrome CLI and check geometry."""
from __future__ import annotations

import concurrent.futures
import argparse
import html
import json
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QA = ROOT / "sunum/.qa"
CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")


def check(index: int, offline: bool = False) -> dict:
    stem = "notes-offline" if offline else f"slide-{index:02d}"
    screenshot = QA / f"{stem}.png"
    profile = QA / f"chrome-{stem}"
    url = (OUT_URI + "?qa=1&controls=1&notes=1" if offline else OUT_URI + "?qa=1") + f"#slide={index}"
    run = subprocess.run([
        str(CHROME), "--headless=new", "--disable-gpu", "--hide-scrollbars",
        "--no-first-run", "--no-default-browser-check", "--force-device-scale-factor=1",
        "--disable-background-networking",
        "--window-size=1600,1000", "--virtual-time-budget=1800",
        f"--user-data-dir={profile}", f"--screenshot={screenshot}", "--dump-dom",
        url,
    ], capture_output=True, timeout=40, creationflags=subprocess.CREATE_NO_WINDOW)
    dom = run.stdout.decode("utf-8", errors="replace")
    match = re.search(r'\bdata-qa="([^"]+)"', dom)
    if run.returncode or not screenshot.exists() or not match:
        raise RuntimeError(f"Slide {index}: headless render failed: {run.stderr[-300:]!r}")
    result = json.loads(html.unescape(match.group(1)))
    if offline:
        controls = re.search(r'\bdata-controls="([^"]+)"', dom)
        if not controls or not all(json.loads(html.unescape(controls.group(1))).values()):
            raise RuntimeError("Offline navigation / notes controls failed: " + (html.unescape(controls.group(1)) if controls else "no controls result"))
        result["offline_controls"] = True
    if result["slide"] != index:
        raise RuntimeError(f"Wrong slide rendered: {result}")
    # Only remove the disposable profile created by this invocation, after Chrome exits.
    if profile.exists() and profile.resolve().is_relative_to(QA.resolve()):
        shutil.rmtree(profile)
    return result


def main() -> None:
    QA.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(check, range(1, args.count + 1)))
    results.append(check(6, offline=True))
    (QA / "checks.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    for result in results:
        print(f"Slide {result['slide']}: {len(result['issues'])} layout issues")
    if any(result["issues"] for result in results):
        raise SystemExit(1)
    print(f"{args.count} slides rendered; offline navigation and notes checked.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", default="sunum/ENG401_Sunum.html")
    parser.add_argument("--count", type=int, default=13)
    args = parser.parse_args()
    OUT_URI = (ROOT / args.file).resolve().as_uri()
    main()
