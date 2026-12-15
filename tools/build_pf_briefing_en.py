"""Build the English offline deck from the same copy as the final PDFs."""
from __future__ import annotations
import base64
import html
import json
from pathlib import Path
from pf_presentation_content import presentation_content
from pf_detailed_content import REFERENCES
from pf_code_style import editor_rows, colored_runs

ROOT = Path(__file__).resolve().parents[1]


def image(name: str) -> str:
    return "data:image/png;base64," + base64.b64encode((ROOT / "tmp/pdfs" / name).read_bytes()).decode()


def paragraph(text: str, cls: str = "") -> str:
    return f'<p class="{cls}">{html.escape(text).replace(chr(10), "<br>")}</p>'


def table(headers: list[str], rows: list[list[str]]) -> str:
    return '<table style="width:100%;border-collapse:collapse;font-size:25px;text-align:left"><thead><tr>' + ''.join(
        f'<th style="padding:15px 10px;border-bottom:2px solid #15384b">{html.escape(v)}</th>' for v in headers) + '</tr></thead><tbody>' + ''.join(
        '<tr>' + ''.join(f'<td style="padding:18px 10px;border-bottom:1px solid #cad6dc">{html.escape(v)}</td>' for v in row) + '</tr>' for row in rows) + '</tbody></table>'


def editor_html(sections):
    filename = Path(sections[0]["source"]).name
    lines = []
    for row in editor_rows(sections, ROOT):
        number = str(row["number"]) if row["number"] is not None else ''
        text = ''.join('<span style="color:' + color + '">' + html.escape(value) + '</span>' for color,value in colored_runs(row["text"], row["source"])) or '&nbsp;'
        lines.append('<div class="editor-line"><span class="editor-number">' + number + '</span><span class="editor-text">' + text + '</span></div>')
    return '<div class="code-editor"><div class="editor-tabs"><span class="editor-tab">' + html.escape(filename) + '</span></div><div class="editor-code">' + ''.join(lines) + '</div></div>'


def body(slide: dict, report: dict) -> str:
    kind = slide["kind"]
    if kind == "cover":
        return '<p class="eyebrow">ENG401</p><h1>' + html.escape(slide["title"]).replace('\n', '<br>') + '</h1>' + paragraph(slide["subtitle"], "lead") + '<div class="numbers"><div><div class="number">10</div><div class="label">candidate users</div></div><div><div class="number">4</div><div class="label">selected users</div></div><div><div class="number">4</div><div class="label">transmit antennas</div></div></div>'
    header = '<h2>' + html.escape(slide["title"]) + '</h2>'
    if kind == "detail_text":
        formula = '<pre class="formula" style="font-size:24px">' + html.escape(slide["formula"]) + '</pre>' if slide.get("formula") else ''
        return header + formula + ''.join('<h3 style="color:var(--teal)">' + html.escape(a) + '</h3>' + paragraph(b, "small") for a,b in slide["blocks"])
    if kind == "detail_table":
        snippet = editor_html([dict(lines=slide["snippet"], source=slide["snippet_source"])]) + paragraph(slide["snippet_caption"], "fine") if slide.get("snippet") else ''
        data_table = table(slide["headers"], slide["rows"])
        if slide.get("snippet"):
            data_table = '<div class="code-table">' + data_table + '</div>'
        return header + data_table + (paragraph(slide["takeaway"], "callout") if slide.get("takeaway") else '') + snippet + paragraph(slide.get("footnote", ""), "fine")
    if kind == "annotated_code":
        intro = paragraph(slide["intro"], "small") if slide.get("intro") else ''
        return header + intro + editor_html(slide["code_sections"]) + ''.join(paragraph((f'{number}. ' if len(slide["code_sections"]) > 1 else '') + section["caption"], "fine") for number,section in enumerate(slide["code_sections"], 1)) + paragraph(slide["footnote"], "fine")
    if kind == "detail_code":
        return header + '<pre class="formula" style="font-size:25px">' + html.escape('\n'.join(slide["lines"])) + '</pre>' + ''.join('<h3>' + html.escape(a) + '</h3>' + paragraph(b, "small") for a,b in slide["blocks"]) + paragraph(slide.get("footnote", ""), "fine")
    if kind == "detail_plot":
        return header + f'<img style="width:100%;height:420px;object-fit:contain" src="{image(slide["plot"])}" alt="{html.escape(slide["title"])}">' + paragraph(slide["takeaway"], "small") + paragraph(slide["footnote"], "fine")
    if kind == "detail_refs":
        return header + paragraph(slide.get("evidence", ""), "small") + ''.join(paragraph(REFERENCES[key][0], "small") + '<p class="fine" style="font-size:18px;overflow-wrap:anywhere">' + html.escape(REFERENCES[key][1]) + '</p>' for key in slide["references"])
    if kind in {"problem", "conclusion"}:
        return header + ''.join(paragraph(s) for s in slide["statements"]) + (paragraph("Next, test new user layouts, SNR values and random seeds.", "callout") if kind == "conclusion" else paragraph("10 dB SNR. 100 warm-up slots. PF smoothing constant: t_c=50.", "quiet"))
    if kind == "fairness":
        return header + ''.join('<h3>'+html.escape(a)+'</h3>'+paragraph(b,"small") for a,b in slide["statements"]) + '<pre style="font-size:21px">score = r_est / max(T_avg(u), 1e-6);</pre>'
    if kind == "dataset":
        return header + table(["Use", "Rows", "Source"], [["Training", "4,800", "First 80% of train_PF_SUS.csv"], ["Validation", "1,200", "Final 20% of train_PF_SUS.csv"], ["Test m=1.0", "1,500", "test_m1.csv"], ["Test m=0.7", "1,500", "test_m07.csv"], ["Test m=2.0", "1,500", "test_m2.csv"]]) + paragraph("Test row order is preserved.", "callout")
    if kind == "features":
        return header + table(["Input group", "Features"], [["Real channel components", "40"], ["Imaginary channel components", "40"], ["Channel norms", "10"], ["Past average throughputs", "10"]]) + paragraph("Target: 10 binary labels with exactly four ones.", "callout")
    if kind == "model":
        return header + paragraph("MLP = multilayer perceptron", "lead") + '<div class="numbers">' + ''.join(f'<div><div class="number" style="font-size:77px">{value}</div><div class="label">{label}</div></div>' for value,label in [(100,"input features"),(128,"hidden neurons"),(64,"hidden neurons"),(10,"user scores")]) + '</div>' + paragraph("The four highest scores determine the selected users.", "callout")
    if kind == "code":
        return header + '<h3>1. Training-only normalization</h3><pre style="font-size:23px">scaler = StandardScaler().fit(table.X[train_ids])</pre><h3>2. Learning from reference labels</h3><pre style="font-size:23px">criterion = nn.BCEWithLogitsLoss()\nloss = criterion(model(bx), by)</pre><h3>3. Exactly four selected users</h3><pre style="font-size:23px">np.argsort(-values, axis=1, kind="stable")[:, :4]</pre>'
    if kind in {"loss", "physical", "channels"}:
        name = {"loss":"loss_en.png", "physical":"system_comparison_en.png", "channels":"channel_comparison_en.png"}[kind]
        caption = {"loss":f"Selected checkpoint: epoch {report['best_epoch']}. Training stopped at epoch {report['epochs_run']}.", "physical":"m = 1. Python replay using stored PF-SUS histories and the shared physical model.", "channels":"Approximate visual readings. Order: m1, m07, m2."}[kind]
        return header + f'<img style="width:100%;height:440px;object-fit:contain" src="{image(name)}" alt="{html.escape(slide["title"])}">' + paragraph(caption,"fine")
    if kind == "results":
        return header + table(["Test","Full-set match","Average overlap","Matched users"], [[name,f"{r['exact_top4_accuracy_percent']:.2f}%",f"{r['mean_top4_overlap_percent']:.2f}%",f"{r['mean_correct_users']:.2f} / 4"] for name,r in zip(["m=1.0","m=0.7","m=2.0"],report["tests"])]) + paragraph("Overlap is reference agreement, not a fairness score.","callout")
    if kind == "handoff":
        return header + '<div class="columns"><div><h3>Predictions</h3>' + paragraph("ml_pred_m1.csv\nml_pred_m07.csv\nml_pred_m2.csv","small") + '</div><div><h3>Physical evaluation</h3>' + paragraph("Per-user average throughput\nTotal sum rate\nJain fairness index","small") + '</div></div>' + paragraph("Each output: 1,500 rows x 4 indices, from 1 to 10.","callout")
    if kind == "glossary":
        return header + table(["Term","Meaning"], [["H","Channel matrix for one slot"],["T_avg","Past average throughput per user"],["Supervised learning","Learning from inputs and reference answers"],["MLP","Neural network producing user scores"],["Top-4","Four highest-scoring users"],["Jain index","Equality across mean user throughputs"]])
    if kind == "timing":
        return header + paragraph("100-128-64-10. ReLU, 15% dropout, BCE loss, AdamW.","small") + table(["Test","MLP ms/slot (batch)"],[[name,f"{r['timing']['ms_per_slot']:.6f}"] for name,r in zip(["m1","m07","m2"],report["tests"])]) + paragraph("Reference timing is per slot; MLP timing is batched. No verified speed-up ratio is claimed.","callout")
    if kind == "sources":
        return header + '<h3>Project evidence</h3>' + paragraph("Four PF-SUS CSV files; dataset_generation.m; performance_eval.m; saved training/test records; supplied simulator figures.","small") + '<h3>Scheduling references</h3>' + paragraph("D. Tse (2003), Mobilize! Proportional Fair Scheduler, slide 13.\nE. Castañeda et al. (2014), DOI: 10.1155/2014/865905.","small") + paragraph("Values read from screenshots are approximate.","fine")
    raise ValueError(kind)


def main() -> None:
    report = json.loads((ROOT / "outputs/pf_sus/metrics.json").read_text(encoding="utf-8"))
    slides = presentation_content(report)
    for slide in slides:
        slide["body"] = body(slide, report)
        slide["notes"] = '<h3>English speaking text</h3>' + paragraph(slide["english"]) + '<h3>Türkçe açıklama</h3>' + paragraph(slide["turkish"]) + paragraph(slide["remember"])
        if slide.get("refs"):
            slide["notes"] += '<h3>Sources</h3>' + ''.join('<p><a href="' + html.escape(REFERENCES[key][1], quote=True) + '">' + html.escape(REFERENCES[key][0]) + '</a></p>' for key in slide["refs"])
        if slide.get("script_tr"):
            slide["notes"] += '<h3>Türkçe konuşma metni</h3>' + paragraph(slide["script_tr"])
        slide["speaker"] = slide["presenter_label"]
        slide["duration"] = "Appendix" if slide.get("backup") else "40-60 seconds"
    template = (ROOT / "tools/briefing_template.html").read_text(encoding="utf-8")
    prefix = template.split("const EVIDENCE =", 1)[0]
    suffix = "let index=" + template.split("let index=", 1)[1]
    suffix = suffix.replace("Yedek / sorular", "Appendix").replace("ENG401 / Sentetik simülasyon", "ENG401 / PF-SUS")
    suffix = suffix.replace("s.backup?'Appendix':'ENG401 / PF-SUS'", "'ENG401'")
    suffix = suffix.replace("Prova notları açıldığında bu alandaki metin de ekranda görünür. Yansıtılan ekranda notları N ile kapatın. Tam ekran düğmesi notları otomatik kapatır.", "Notes are visible on this screen. Press N to hide them before presenting.")
    suffix = suffix.replace("notes.textContent.includes('Söyleyebileceğin metin')", "notes.textContent.includes('English speaking text')")
    prefix = prefix.replace("lang=\"tr\"", "lang=\"en\"").replace("ENG401 · Sunum ve prova", "ENG401 / Presentation").replace("Konuşmacı notları · N", "Speaker notes / N").replace("Tam ekran · F", "Full screen / F")
    prefix = prefix.replace("ENG401 — Kullanıcı Seçimi / Sunum ve Prova", "ENG401 / Fairness-Aware User Selection")
    prefix = prefix.replace("</style>", ".slide h3{font-size:27px;margin:0 0 10px}.slide table{font-size:24px!important}.slide td,.slide th{padding:13px 10px!important}.slide pre{margin:0 0 22px}.slide .callout{font-size:25px}.slide .fine{font-size:18px;margin-bottom:12px}</style>")
    prefix = prefix.replace("</style>", ".code-editor{background:#1e1e1e;color:#d4d4d4;margin:12px 0 14px;overflow:hidden}.editor-tabs{background:#252526;height:36px;font-size:17px;line-height:34px}.editor-tab{display:inline-block;background:#1e1e1e;border-top:2px solid #007acc;padding:0 20px}.editor-code{padding:11px 16px 12px 0;font:24px/1.32 Consolas,monospace}.editor-line{display:flex;min-height:31.7px}.editor-number{width:65px;flex-shrink:0;text-align:right;padding-right:19px;color:#858585;font-size:18px}.editor-text{white-space:pre}.slide .code-table td,.slide .code-table th{padding:8px 10px!important}</style>")
    content = prefix + "const EVIDENCE={};\nconst esc=s=>String(s).replace(/[&<>\"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','\"':'&quot;',\"'\":'&#39;'}[c]));\nconst slides=" + json.dumps(slides, ensure_ascii=False).replace("</", "<\\/") + ";\n" + suffix
    (ROOT / "sunum/PF_SUS_Sunum.html").write_text(content, encoding="utf-8")
    print(ROOT / "sunum/PF_SUS_Sunum.html")


if __name__ == "__main__":
    main()
