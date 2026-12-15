"""Build a self-contained Turkish presentation and rehearsal view from saved evidence."""
from __future__ import annotations

import base64
import csv
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "sunum"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    base = ROOT / "outputs/simulation"
    report = json.loads((base / "evaluation/metrics.json").read_text(encoding="utf-8"))
    summary = json.loads((base / "summary.json").read_text(encoding="utf-8"))
    predictions = json.loads((base / "eee/predictions.json").read_text(encoding="utf-8"))["predictions"]
    with (base / "evaluation/metrics.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    image = "data:image/png;base64," + base64.b64encode((base / "visuals/channel_overview.png").read_bytes()).decode()
    evidence = dict(rows=rows, summary=summary, first_prediction=predictions[0], by_snr=report["by_snr"], image=image)
    template = (ROOT / "tools/briefing_template.html").read_text(encoding="utf-8")
    (OUT / "ENG401_Sunum.html").write_text(template.replace("__EVIDENCE_JSON__", json.dumps(evidence, ensure_ascii=False).replace("</", "<\\/")), encoding="utf-8")
    print(OUT / "ENG401_Sunum.html")


if __name__ == "__main__":
    main()
