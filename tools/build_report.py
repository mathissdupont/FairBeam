"""Build a self-contained Turkish walkthrough and a printable final report."""
import csv
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PF = ROOT / "outputs/pf_sus"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return [[int(i) for i in row] for row in csv.reader(stream)]


def main():
    report = json.loads((ROOT / "results/replay.json").read_text(encoding="utf-8"))
    model = json.loads((PF / "metrics.json").read_text(encoding="utf-8"))
    for result in model["tests"]:
        tag = result["test"]
        test = report["tests"][tag]
        assert test["source_sha256"] == model["source_files"][tag]["sha256"]
        test["overlap"] = result["mean_top4_overlap_percent"]
        test["exact"] = result["exact_top4_accuracy_percent"]
        with (PF / "inputs" / result["input_file"]).open(encoding="utf-8-sig", newline="") as f:
            rows = csv.reader(f)
            next(rows)
            reference = [[i for i, label in enumerate(row[-10:], 1) if float(label)] for row in rows]
        test["choices"] = {"pf_sus": reference, "ml_recorded": read_csv(PF / "teslim" / result["prediction_file"])}
        for method in ("ml_closed", "hybrid", "max_pf", "max_rate"):
            test["choices"][method] = read_csv(ROOT / f"results/{method}_{tag}.csv")
        for choices in test["choices"].values():
            assert len(choices) == test["slots"] and all(len(set(row)) == len(row) == 4 and
                                                        min(row) >= 1 and max(row) <= 10 for row in choices)
    template = (ROOT / "tools/report.html").read_text(encoding="utf-8")
    path = ROOT / "FairBeam.html"
    path.write_text(template.replace("__DATA__", json.dumps(report, separators=(",", ":")).replace("<", r"\u003c")),
                    encoding="utf-8")
    chrome = next((Path(s) for s in (r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                                     r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
                   if Path(s).is_file()), None)
    if not chrome:
        print("PDF için FairBeam.html dosyasını A4 olarak yazdırın.")
        return
    output = ROOT / "output/pdf/FairBeam_Final_TR.pdf"
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([str(chrome), "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
                    "--disable-background-networking", "--no-pdf-header-footer", "--virtual-time-budget=2000",
                    f"--user-data-dir={ROOT / 'tmp/report-browser'}", f"--print-to-pdf={output}", path.as_uri()],
                   check=True, timeout=60)
    from pypdf import PdfReader
    pages = PdfReader(output).pages
    if len(pages) != 4 or "11,598" not in pages[2].extract_text():
        raise ValueError("Final raporunun sayfa düzeni veya sonuçları değişmiş.")
    print(output)


if __name__ == "__main__":
    main()
