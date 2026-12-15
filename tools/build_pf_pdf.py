"""English presentation PDF and a bilingual rehearsal guide from saved project evidence."""
from __future__ import annotations

import html
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, KeepTogether

from pf_presentation_content import presentation_content
from pf_detailed_content import REFERENCES, questions
from pf_speaker_script import PRESENTERS
from pf_code_style import editor_rows, colored_runs

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output/pdf"
TMP = ROOT / "tmp/pdfs"
NAVY, TEAL, MUTED = "#17394b", "#087e86", "#607581"
W, H = 960., 540.
CHECKS: list[dict] = []


def clean(value: str) -> str:
    return value.replace("\u2013", "-").replace("\u2014", "-").replace("\u2011", "-")


def register_fonts() -> None:
    for name, path in (("Body", "segoeui.ttf"), ("Bold", "segoeuib.ttf"), ("Italic", "segoeuii.ttf"), ("Code", "consola.ttf")):
        pdfmetrics.registerFont(TTFont(name, str(Path("C:/Windows/Fonts") / path)))
    pdfmetrics.registerFontFamily("Body", normal="Body", bold="Bold", italic="Italic", boldItalic="Bold")


def para(c, text: str, x: float, top: float, width: float, size: float = 21,
         color: str = NAVY, font: str = "Body", leading: float | None = None) -> float:
    style = ParagraphStyle("text", fontName=font, fontSize=size, leading=leading or size * 1.35,
                           textColor=colors.HexColor(color), alignment=TA_LEFT, spaceAfter=0)
    p = Paragraph(html.escape(clean(text)).replace("\n", "<br/>"), style)
    _, height = p.wrap(width, H * 3)
    p.drawOn(c, x, H - top - height)
    CHECKS.append(dict(page=c.getPageNumber(), text=text[:65], x=x, top=top, width=width, height=height))
    return top + height


def image(c, path: Path, x: float, top: float, width: float, height: float) -> None:
    reader = ImageReader(str(path))
    iw, ih = reader.getSize()
    scale = min(width / iw, height / ih)
    drawn_w, drawn_h = iw * scale, ih * scale
    c.drawImage(reader, x + (width - drawn_w) / 2, H - top - drawn_h,
                width=drawn_w, height=drawn_h, mask="auto")
    CHECKS.append(dict(page=c.getPageNumber(), text=path.name, x=x, top=top, width=drawn_w, height=drawn_h))


def code(c, lines: list[str], x: float, top: float, size: float = 17) -> float:
    for line in lines:
        width = pdfmetrics.stringWidth(line, "Code", size)
        if width > W - x - 48:
            raise ValueError(f"Code line too wide: {line}")
        c.setFont("Code", size)
        c.setFillColor(colors.HexColor(NAVY))
        c.drawString(x, H - top - size, line)
        CHECKS.append(dict(page=c.getPageNumber(), text=line[:65], x=x, top=top, width=width, height=size * 1.3))
        top += size * 1.45
    return top


def editor_code(c, sections, x, top, width=864, size=17):
    rows = editor_rows(sections, ROOT)
    filename = Path(sections[0]["source"]).name
    header, line_height = 27, size * 1.35
    height = header + 14 + len(rows) * line_height + 9
    c.setFillColor(colors.HexColor("#1e1e1e"))
    c.rect(x, H - top - height, width, height, fill=1, stroke=0)
    c.setFillColor(colors.HexColor("#252526"))
    c.rect(x, H - top - header, width, header, fill=1, stroke=0)
    tab_width = min(320, pdfmetrics.stringWidth(filename, "Body", 12) + 64)
    c.setFillColor(colors.HexColor("#1e1e1e"))
    c.rect(x, H - top - header, tab_width, header, fill=1, stroke=0)
    c.setFillColor(colors.HexColor("#007acc"))
    c.rect(x, H - top - 2, tab_width, 2, fill=1, stroke=0)
    c.setFont("Code", 10)
    c.setFillColor(colors.HexColor("#4ec9b0"))
    c.drawString(x + 12, H - top - 18, "PY" if filename.endswith(".py") else "M")
    c.setFont("Body", 12)
    c.setFillColor(colors.HexColor("#d4d4d4"))
    c.drawString(x + 36, H - top - 18, filename)
    line_top = top + header + 11
    for row in rows:
        baseline = H - line_top - size
        if row["number"] is not None:
            c.setFont("Code", 12)
            c.setFillColor(colors.HexColor("#858585"))
            c.drawRightString(x + 43, baseline, str(row["number"]))
        if pdfmetrics.stringWidth(row["text"], "Code", size) > width - 76:
            raise ValueError(f"Editor excerpt is too wide: {row['text']}")
        cursor = x + 59
        c.setFont("Code", size)
        for color, token in colored_runs(row["text"], row["source"]):
            c.setFillColor(colors.HexColor(color))
            c.drawString(cursor, baseline, token)
            cursor += pdfmetrics.stringWidth(token, "Code", size)
        line_top += line_height
    CHECKS.append(dict(page=c.getPageNumber(), text="Code editor: " + filename,
                       x=x, top=top, width=width, height=height))
    return top + height


def table(c, headers: list[str], rows: list[list[str]], widths: list[float], top: float,
          row_height: float = 55, size: float = 21, x: float = 48, auto_height: bool = False,
          cell_padding: float = 22) -> float:
    c.setStrokeColor(colors.HexColor("#becdd3"))
    c.setLineWidth(.6)
    for r, values in enumerate([headers, *rows]):
        actual_height = row_height
        if auto_height:
            for value, width in zip(values, widths):
                font_size = 18 if r == 0 else size
                style = ParagraphStyle("measure", fontName="Bold" if r == 0 else "Body",
                                       fontSize=font_size, leading=font_size * 1.35)
                measured = Paragraph(html.escape(clean(value)), style).wrap(width - 16, 1000)[1]
                actual_height = max(actual_height, measured + cell_padding)
        xx = x
        for value, width in zip(values, widths):
            para(c, value, xx + 8, top + cell_padding / 2, width - 16, size=18 if r == 0 else size,
                 font="Bold" if r == 0 else "Body")
            xx += width
        top += actual_height
        c.line(x, H - top, x + sum(widths), H - top)
    return top


def plots(report: dict, history: list[dict], supplied: dict) -> None:
    font_manager.fontManager.addfont("C:/Windows/Fonts/segoeui.ttf")
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 16, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.labelcolor": NAVY, "text.color": NAVY})
    fig, ax = plt.subplots(figsize=(12, 4), layout="constrained")
    xs = [h["epoch"] for h in history]
    ax.plot(xs, [h["train_loss"] for h in history], color=TEAL, lw=2.5, label="Training")
    ax.plot(xs, [h["validation_loss"] for h in history], color="#b67436", lw=2.5, label="Validation")
    ax.axvline(report["best_epoch"], color=MUTED, lw=1.4, ls="--", label=f"Selected model: epoch {report['best_epoch']}")
    ax.set(xlabel="Epoch", ylabel="Binary cross-entropy loss")
    ax.legend(frameon=False, fontsize=14)
    ax.grid(alpha=.15)
    fig.savefig(TMP / "loss_en.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    from pf_detailed_content import final_results
    replay = final_results()["m1"]["methods"]
    labels = ["Round Robin", "Pure SUS", "PF-SUS", "MLP"]
    palette = ["#a7b3bb", "#7e98a8", NAVY, TEAL]
    for ax, key, title, upper in ((axes[0], "sum_rate", "Average sum rate (bit/s/Hz)", 18),
                                  (axes[1], "reported_jain", "Jain index from mean user rates", 1)):
        values = [replay[k]["jain" if key == "reported_jain" else key] for k in ("round_robin", "sus", "pf_sus", "ml_recorded")]
        ax.bar(np.arange(4), values, color=palette, width=.58)
        ax.set_xticks(np.arange(4), labels, rotation=10, ha="right", fontsize=12)
        ax.set_title(title, loc="left", fontsize=15, pad=16)
        ax.set_ylim(0, upper)
        ax.grid(axis="y", alpha=.15)
        ax.set_axisbelow(True)
        for i, value in enumerate(values):
            ax.text(i, value + upper * .035, f"{value:.2f}" if key == "sum_rate" else f"{value:.3f}", ha="center", fontsize=13)
    fig.savefig(TMP / "system_comparison_en.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(11.5, 4), layout="constrained")
    x = np.arange(3)
    items = supplied["channel_tests"]
    ax.bar(x - .17, [r["pf_sus_sum_rate"] for r in items], width=.32, color=NAVY, label="PF-SUS")
    ax.bar(x + .17, [r["ml_sum_rate"] for r in items], width=.32, color=TEAL, label="MLP")
    ax.set_xticks(x, [f"m = {r['m']:.1f}" for r in items])
    ax.set(ylabel="Average sum rate (bit/s/Hz)", ylim=(0, 14))
    ax.legend(frameon=False, ncol=2)
    ax.grid(axis="y", alpha=.15)
    ax.set_axisbelow(True)
    fig.savefig(TMP / "channel_comparison_en.png", dpi=180)
    plt.close(fig)
    from scipy.stats import gamma
    fig, ax = plt.subplots(figsize=(11.5, 4), layout="constrained")
    power = np.linspace(0, 3, 500)
    for m, color in ((1.0, NAVY), (.7, "#b67436"), (2., TEAL)):
        ax.plot(power, gamma.cdf(power, a=m, scale=1 / m), color=color, lw=2.7,
                label=f"m = {m:.1f}")
    ax.set(xlabel="Normalized fading power r²", ylabel="Probability power is below x",
           xlim=(0, 3), ylim=(0, 1))
    ax.legend(frameon=False)
    ax.grid(alpha=.15)
    fig.savefig(TMP / "nakagami_cdf_en.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(11.5, 4), layout="constrained")
    correlation = np.linspace(0, .999, 500)
    rate = 2 * np.log2(1 + 5 * (1 - correlation ** 2))
    ax.plot(correlation, rate, color=TEAL, lw=2.7)
    ax.set(xlabel="Channel correlation magnitude", ylabel="Sum rate (bit/s/Hz)",
           xlim=(0, 1), ylim=(0, 5.5))
    ax.grid(alpha=.15)
    fig.savefig(TMP / "zf_correlation_en.png", dpi=180)
    plt.close(fig)


def render_slide(c, slide: dict, index: int, total: int, report: dict, supplied: dict) -> None:
    kind = slide["kind"]
    c.setFillColor(colors.white)
    c.rect(0, 0, W, H, fill=1, stroke=0)
    if kind == "cover":
        para(c, "ENG401", 52, 48, 300, 17, color=MUTED)
        para(c, slide["title"], 52, 120, 850, 45, font="Bold", leading=55)
        para(c, slide["subtitle"], 55, 266, 850, 24, color=TEAL)
        for x, value, label in ((55, "10", "candidate users"), (350, "4", "selected users"), (645, "4", "transmit antennas")):
            para(c, value, x, 362, 220, 55, font="Bold")
            para(c, label, x, 436, 240, 20, color=MUTED)
    else:
        title_bottom = para(c, slide["title"], 48, 40, 864, 32, font="Bold", leading=40)
        top = max(111, title_bottom + 18)
        if kind in {"problem", "conclusion"}:
            for statement in slide["statements"]:
                top = para(c, statement, 52, top + 10, 830, 24) + 18
            if kind == "problem":
                para(c, "Setup: 10 dB SNR, 100 warm-up slots, PF smoothing constant t_c = 50.", 52, 408, 850, 18, color=MUTED)
            else:
                para(c, "Next, test new user layouts, SNR values and random seeds.", 52, 418, 850, 21, color=TEAL)
        elif kind == "fairness":
            for term, explanation in slide["statements"]:
                para(c, term, 52, top, 284, 21, font="Bold", color=TEAL)
                top = para(c, explanation, 340, top, 565, 21) + 22
            para(c, "Reference priority score (MATLAB source)", 52, 360, 850, 18, font="Bold")
            code(c, ["r_est = log2(1 + (P_tot / (M * n_var)) * gnorm2);",
                     "score = r_est / max(T_avg(u), 1e-6);"], 52, 394, 17)
        elif kind == "dataset":
            table(c, ["Use", "Rows", "Source"], [
                ["Training", "4,800", "First 80% of train_PF_SUS.csv"],
                ["Validation", "1,200", "Final 20% of train_PF_SUS.csv"],
                ["Test: m = 1.0", "1,500", "test_m1.csv"],
                ["Test: m = 0.7", "1,500", "test_m07.csv"],
                ["Test: m = 2.0", "1,500", "test_m2.csv"],
            ], [210, 130, 524], top, row_height=52, size=20)
            para(c, "Test files are kept in the original slot order.", 56, 454, 850, 20, color=TEAL)
        elif kind == "features":
            table(c, ["Input group", "Features"], [["Real channel components", "40"],
                  ["Imaginary channel components", "40"], ["Channel norms", "10"], ["Past average throughputs (T_avg)", "10"]],
                  [620, 244], top, row_height=47, size=21)
            para(c, "Target: 10 binary labels with exactly four ones.", 56, 376, 850, 22, font="Bold")
            code(c, ["[1, 0, 0, 1, 0, 0, 1, 0, 0, 1]"], 56, 416, 22)
            para(c, "Example from the first training row: users 1, 4, 7 and 10.", 56, 455, 850, 18, color=MUTED)
        elif kind == "model":
            for x, value, label in ((60, "100", "Input features"), (290, "128", "Hidden neurons"),
                                     (520, "64", "Hidden neurons"), (750, "10", "User scores")):
                para(c, value, x, 161, 170, 48, font="Bold", color=TEAL)
                para(c, label, x, 233, 180, 19, color=MUTED)
            para(c, "The model learns from reference user-selection labels.", 56, 322, 848, 24)
            para(c, "At prediction time, we select the four highest scores.", 56, 388, 848, 24, font="Bold")
            para(c, "MLP = multilayer perceptron, a feed-forward neural network.", 56, 458, 848, 18, color=MUTED)
        elif kind == "code":
            para(c, "1. Fit normalization only on training rows", 52, top, 850, 21, font="Bold")
            code(c, ["scaler = StandardScaler().fit(table.X[train_ids])"], 52, top + 40, 17)
            para(c, "2. Compare predictions with reference labels", 52, top + 113, 850, 21, font="Bold")
            code(c, ["criterion = nn.BCEWithLogitsLoss()", "loss = criterion(model(bx), by)"], 52, top + 152, 17)
            para(c, "3. Select exactly four users per row", 52, top + 249, 850, 21, font="Bold")
            code(c, ["return np.argsort(-values, axis=1, kind=\"stable\")[:, :4]"], 52, top + 288, 17)
            para(c, "Excerpts from src/pf_sus.py", 52, 466, 850, 16, color=MUTED)
        elif kind == "loss":
            image(c, TMP / "loss_en.png", 48, top, 864, 300)
            para(c, f"The selected checkpoint has the lowest validation loss: epoch {report['best_epoch']}.",
                 56, 432, 848, 21, font="Bold")
            para(c, f"Training stopped at epoch {report['epochs_run']}. The final epoch was not used for testing.", 56, 470, 848, 16.5, color=MUTED)
        elif kind == "results":
            rows = [[label, f"{r['exact_top4_accuracy_percent']:.2f}%", f"{r['mean_top4_overlap_percent']:.2f}%", f"{r['mean_correct_users']:.2f} / 4"]
                    for label, r in zip(("m = 1.0", "m = 0.7", "m = 2.0"), report["tests"])]
            table(c, ["Test", "Full-set match", "Average overlap", "Matched users"], rows,
                  [175, 220, 225, 244], top + 4, row_height=64, size=24)
            para(c, "Full-set match requires all four selected users to match the reference.", 56, 402, 848, 20)
            para(c, "Overlap measures shared users. It is not a fairness score.", 56, 457, 848, 20, font="Bold", color=TEAL)
        elif kind == "handoff":
            para(c, "Prediction files", 52, top + 8, 400, 22, font="Bold")
            para(c, "ml_pred_m1.csv\nml_pred_m07.csv\nml_pred_m2.csv", 52, top + 56, 420, 21)
            para(c, "System evaluation", 516, top + 8, 388, 22, font="Bold")
            para(c, "Per-user average throughput\nTotal sum rate\nJain fairness index", 516, top + 56, 388, 21)
            para(c, "Each file: 1,500 rows x 4 user indices, from 1 to 10.", 52, 348, 848, 22)
            para(c, "The original slot order is preserved for channel alignment.", 52, 408, 848, 22, color=TEAL)
            para(c, "The source generator computes Jain from users' time-average throughputs.", 52, 466, 848, 16.5, color=MUTED)
        elif kind == "physical":
            image(c, TMP / "system_comparison_en.png", 42, top, 876, 295)
            para(c, "In this reported comparison, the MLP remains below PF-SUS in both measures.", 54, 431, 852, 21, font="Bold")
            para(c, "m = 1. Python replay using stored PF-SUS histories and the shared physical model.",
                 54, 474, 852, 14.5, color=MUTED)
        elif kind == "channels":
            image(c, TMP / "channel_comparison_en.png", 48, top, 864, 295)
            para(c, "The reported MLP sum rate is lower in all three test conditions.", 54, 431, 852, 21, font="Bold")
            para(c, "Approximate readings from the supplied figures. Channel order follows m1, m07, m2.", 54, 474, 852, 15.5, color=MUTED)
        elif kind == "glossary":
            items = [("H", "Complex channel matrix for one slot."), ("T_avg", "Each user's past average throughput."),
                     ("Supervised learning", "Learning from inputs paired with reference answers."),
                     ("MLP", "A neural network that outputs one score per user."),
                     ("Top-4", "The four users with the highest model scores."),
                     ("Jain index", "A measure of equality across average user throughputs.")]
            for term, meaning in items:
                para(c, term, 52, top, 250, 19, font="Bold", color=TEAL)
                top = para(c, meaning, 315, top, 585, 19) + 24
        elif kind == "timing":
            para(c, "Model: 100-128-64-10, ReLU, 15% dropout, BCE loss and AdamW.", 52, top, 850, 19)
            table(c, ["Test", "MLP ms/slot (batch)"], [[name, f"{r['timing']['ms_per_slot']:.6f}"]
                  for name, r in zip(("m1", "m07", "m2"), report["tests"])], [260, 604], top + 51, row_height=46, size=21)
            para(c, "MLP: probability prediction + Top-4, timed as a 1,500-slot batch.", 56, 373, 848, 18)
            para(c, "PF-SUS: per-slot selection in MATLAB; the supplied plot reports about 0.046 ms/slot.", 56, 412, 848, 18)
            para(c, "Execution modes differ. No verified speed-up ratio is claimed.", 56, 466, 848, 18, color=TEAL, font="Bold")
        elif kind == "sources":
            para(c, "Project evidence", 52, top, 850, 21, font="Bold")
            para(c, "Four supplied PF-SUS CSV files; dataset_generation.m; performance_eval.m; saved model records; supplied simulator figures.", 52, top + 39, 850, 18)
            para(c, "Scheduling references", 52, 257, 850, 21, font="Bold")
            para(c, "D. Tse (2003), Mobilize! Proportional Fair Scheduler, slide 13.", 52, 299, 850, 17)
            para(c, "web.stanford.edu/~dntse/papers/ut.pdf", 52, 329, 850, 16, color=TEAL)
            c.linkURL("https://web.stanford.edu/~dntse/papers/ut.pdf#page=13", (52, H - 353, 650, H - 328), relative=0)
            para(c, "E. Castañeda et al. (2014), Low-Complexity User Selection for Rate Maximization in MIMO Broadcast Channels with Downlink Beamforming.", 52, 372, 850, 16)
            para(c, "doi.org/10.1155/2014/865905", 52, 423, 850, 16, color=TEAL)
            c.linkURL("https://doi.org/10.1155/2014/865905", (52, H - 449, 650, H - 422), relative=0)
            para(c, "Screenshot-derived numbers are approximate. The supplied source defines the physical evaluation.", 52, 471, 850, 14.5, color=MUTED)
        elif kind == "detail_text":
            if slide.get("formula"):
                top = code(c, [slide["formula"]], 52, top, 17.5) + 22
            for label, body in slide["blocks"]:
                top = para(c, label, 52, top, 850, 21, font="Bold", color=TEAL) + 9
                top = para(c, body, 52, top, 850, 21) + 25
        elif kind == "detail_table":
            top = table(c, slide["headers"], slide["rows"], slide["widths"], top,
                        row_height=slide.get("row_height", 61),
                        size=18 if len(slide["rows"]) >= 4 else 20, auto_height=True,
                        cell_padding=16 if slide.get("snippet") else 22)
            if slide.get("takeaway"):
                top = para(c, slide["takeaway"], 56, top + 25, 848, 20, font="Bold", color=TEAL)
            if slide.get("snippet"):
                top = editor_code(c, [dict(lines=slide["snippet"], source=slide["snippet_source"])], 48, top + 12) + 8
                top = para(c, slide["snippet_caption"], 56, top, 848, 17.5, color=TEAL)
            if slide.get("footnote"):
                para(c, slide["footnote"], 56, max(474, top + 10), 848, 14.5, color=MUTED)
        elif kind == "annotated_code":
            if slide.get("intro"):
                top = para(c, slide["intro"], 52, top, 850, 19) + 14
            top = editor_code(c, slide["code_sections"], 48, top) + 13
            for number, section in enumerate(slide["code_sections"], 1):
                prefix = f"{number}. " if len(slide["code_sections"]) > 1 else ""
                top = para(c, prefix + section["caption"], 52, top, 850, 17.5) + 7
            para(c, slide["footnote"], 52, max(480, top), 850, 14, color=MUTED)
        elif kind == "detail_code":
            top = code(c, slide["lines"], 52, top, 17.5) + 28
            for label, body in slide["blocks"]:
                top = para(c, label, 52, top, 850, 21, font="Bold", color=TEAL) + 10
                top = para(c, body, 52, top, 850, 21) + 24
            para(c, slide.get("footnote", ""), 52, max(473, top), 850, 14.5, color=MUTED)
        elif kind == "detail_plot":
            image(c, TMP / slide["plot"], 48, top, 864, 300)
            para(c, slide["takeaway"], 54, 432, 852, 21, font="Bold")
            para(c, slide["footnote"], 54, 477, 852, 14.5, color=MUTED)
        elif kind == "detail_refs":
            if slide.get("evidence"):
                top = para(c, slide["evidence"], 52, top, 850, 18) + 28
            for key in slide["references"]:
                label, url = REFERENCES[key]
                top = para(c, label, 52, top, 850, 16.5, font="Bold") + 6
                link_top = top
                top = para(c, url, 52, top, 850, 13, color=TEAL) + 22
                c.linkURL(url, (52, H - top + 15, 902, H - link_top), relative=0)
        else:
            raise ValueError(kind)
    c.setFillColor(colors.HexColor(MUTED))
    c.setFont("Body", 10)
    c.drawString(48, 18, "ENG401")
    c.drawRightString(W - 48, 18, f"{index} / {total}")
    c.showPage()


def notes_pdf(slides: list[dict], report: dict, path: Path) -> None:
    styles = {
        "title": ParagraphStyle("title", fontName="Bold", fontSize=22, leading=29, textColor=colors.HexColor(NAVY), spaceAfter=14),
        "heading": ParagraphStyle("heading", fontName="Bold", fontSize=15, leading=20, textColor=colors.HexColor(NAVY), spaceAfter=7),
        "label": ParagraphStyle("label", fontName="Bold", fontSize=10.5, leading=15, textColor=colors.HexColor(TEAL), spaceAfter=5),
        "body": ParagraphStyle("body", fontName="Body", fontSize=11, leading=16, textColor=colors.HexColor(NAVY), spaceAfter=10),
        "small": ParagraphStyle("small", fontName="Body", fontSize=10, leading=14, textColor=colors.HexColor(MUTED), spaceAfter=8),
    }
    def p(text: str, style: str = "body") -> Paragraph:
        return Paragraph(html.escape(clean(text)).replace("\n", "<br/>"), styles[style])
    story = [p("Sunum Çalışma Notları", "title"),
             p("İngilizce konuşma metni ve Türkçe açıklamalar", "heading"),
             p("Sunumun ana fikri", "label"),
             p("On kullanıcı arasından dört kişi seçiyoruz. Referans politika, kanal durumunu ve kullanıcıların geçmiş ortalama hızını kullanıyor. MLP, bu referans kullanıcı seçimlerini öğreniyor. Testte önce seçilen kişiler arasındaki benzerliği, fiziksel simülatörde ise elde edilen verimi ve adaleti değerlendiriyoruz."),
             p("Üç sonucu birbirinden ayırın", "label"),
             p("Tam eşleşme: Dört kişinin dördü de referansla aynı mı?\nÖrtüşme: Dört kişiden kaçı ortak?\nJain indeksi: Kullanıcıların ortalama veri hızları ne kadar eşit?"),
             p("Bu sürümdeki temel sonuç", "label"),
             p("Modelin referansla ortak seçimi ortalama yaklaşık 2,5/4. Tam küme eşleşmesi %6-7,8. Sonradan gelen simülatör grafiklerinde MLP'nin toplam verimi ve Jain indeksi PF-SUS'tan düşük. Yani çalışan bir prototip var, fakat referans politikaya yetişmiş bir model henüz yok."),
             p("Anlatım düzeni", "label"),
             p("Ana sunum 28 sayfa, teknik yedek bölüm 11 sayfadır. Sunucu 1, fiziksel sistem sorumlusu olarak 1-10 ve 22-23. slaytları anlatır. Sunucu 2, veri ve öğrenme sorumlusu olarak 11-21 ve 24-28. slaytları anlatır. Konuşmacı ayrımı yalnız çalışma metinlerinde yer alır. Baştan sona okunabilir Türkçe metin ayrı konuşma dosyasındadır."),
             p("Süre kısaysa", "label"),
             p("Yaklaşık 10-12 dakika için 1, 2, 5, 8, 9, 11, 14, 15, 19, 21, 23, 26, 28. sayfaları anlatın. Diğerleri sorular için hazır kalır. 29. sayfadan itibaren teknik yedekler vardır."),
             p("Okuma biçimi", "label"),
             p("Her sayfada önce Türkçe açıklamayı anlayın. Ardından İngilizce metni kendi konuşma hızınızla okuyun. Kod parçalarında her sembolü okumak yerine, satırın ne yaptığını açıklayın. Konuşma metnini kelimesi kelimesine kullanmak zorunda değilsiniz."),
             PageBreak()]
    for i in range(0, len(slides), 2):
        for n in range(i, min(i + 2, len(slides))):
            slide = slides[n]
            block = [p(f"{n + 1}. {slide['title'].replace(chr(10), ' ')}", "heading"),
                     p(PRESENTERS[slide["presenter"]]["label"] + " / " + PRESENTERS[slide["presenter"]]["role"], "label"),
                     p("English speaking text", "label"), p(slide["english"]),
                     p("Türkçe açıklama", "label"), p(slide["turkish"]),
                     p(slide["remember"], "small")]
            if slide.get("refs"):
                block.append(p("Sources: " + "; ".join(REFERENCES[key][1] for key in slide["refs"]), "small"))
            block.append(Spacer(1, 10))
            story.append(KeepTogether(block))
        story.append(PageBreak())
    story += [p("Kısa soru-cevap", "title")]
    for question, answer, explanation in questions():
        story.append(KeepTogether([p(question, "heading"), p(answer), p(explanation, "small"), Spacer(1, 4)]))
    story += [PageBreak(), p("Kaynak kodu anlamak", "title"),
              p("PF öncelik puanı", "heading"),
              p("Kaynak kod önce adayın seçilmiş kanal yönlerine dik kalan bileşenini bulur. Bu bileşenden tahmini bir anlık hız hesaplar. Sonra bu hızı kullanıcının geçmiş ortalama hızına böler. Diğer koşullar aynıyken geçmiş ortalama hızı daha düşük olanın önceliği yükselir."),
              p("T_avg güncellemesi", "heading"),
              p("Kodda t_c=50. Dolayısıyla yeni ortalama, eski ortalamanın %98'i ile o slotta gerçekleşen hızın %2'sinin toplamıdır. Bu bir bekleme süresi sayacı değildir. Geçmiş veri hızını zaman içinde yumuşatarak takip eder."),
              p("Jain adalet indeksi", "heading"),
              p("calc_metrics önce her kullanıcının bütün kayıtlı slotlardaki ortalama hızını bulur. Ardından Jain = (hızların toplamı)^2 / (kullanıcı sayısı × hızların kareleri toplamı) hesaplanır. Bütün kullanıcıların ortalama hızı eşitse değer 1'e yaklaşır. Hızlar, kayıtlı kanallar kullanılarak Python ortamında hesaplandı."),
              p("Verinin kapsamı", "heading"),
              p("Sağlanan üretim kodu test senaryoları arasında kullanıcı mesafelerini ve gölgeleme kazançlarını değiştirmiyor. Farklı m testleri, farklı küçük ölçekli sönümleme koşullarını sınar. Bu nedenle bu deneyleri tüm hücre geometrilerine genelleme kanıtı olarak anlatmayın."),
              p("Kaynaklar", "heading"),
              p("Proje: dört CSV, dataset_generation.m, performance_eval.m, model/training.json, metrics.json ve sağlanan üç simülatör grafiği.", "small"),
              p("PF kavramı: David Tse, Mobilize! (2003), Proportional Fair Scheduler, slide 13. https://web.stanford.edu/~dntse/papers/ut.pdf", "small"),
              p("Kullanıcı seçimi: Castañeda ve ark. (2014), DOI: 10.1155/2014/865905.", "small")]
    def footer(c, doc) -> None:
        c.setFont("Body", 9)
        c.setFillColor(colors.HexColor(MUTED))
        c.drawString(44, 25, "ENG401")
        c.drawRightString(A4[0] - 44, 25, str(doc.page))
    doc = SimpleDocTemplate(str(path), pagesize=A4, rightMargin=44, leftMargin=44,
                           topMargin=39, bottomMargin=42, title="Presenter Notes - PF-SUS User Selection")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


def speaking_script_pdf(slides: list[dict], path: Path) -> None:
    styles = {
        "title": ParagraphStyle("script-title", fontName="Bold", fontSize=22, leading=29,
                                textColor=colors.HexColor(NAVY), spaceAfter=17),
        "heading": ParagraphStyle("script-heading", fontName="Bold", fontSize=15.5, leading=21,
                                  textColor=colors.HexColor(NAVY), spaceAfter=9),
        "label": ParagraphStyle("script-label", fontName="Bold", fontSize=10.5, leading=15,
                                textColor=colors.HexColor(TEAL), spaceAfter=9),
        "body": ParagraphStyle("script-body", fontName="Body", fontSize=12.2, leading=19,
                               textColor=colors.HexColor(NAVY), spaceAfter=15),
        "cue": ParagraphStyle("script-cue", fontName="Italic", fontSize=10.5, leading=15,
                              textColor=colors.HexColor(MUTED), spaceAfter=15),
    }
    def p(text, style="body"):
        return Paragraph(html.escape(clean(text)).replace("\n", "<br/>"), styles[style])
    story = [p("Türkçe Sunum Konuşma Metni", "title"),
             p("İki konuşmacı için slayt bazında anlatım ve geçişler", "heading"),
             p("Konuşmacı paylaşımı", "label"),
             p("Sunucu 1 - Fiziksel sistem ve referans algoritmalar: 1-10 ve 22-23. slaytlar.\nSunucu 2 - Veri, öğrenme ve model değerlendirmesi: 11-21 ve 24-28. slaytlar."),
             p("Sözün devredileceği yerler", "label"),
             p("10. slayt sonunda Sunucu 1, sözü Sunucu 2'ye verir.\n21. slayt sonunda Sunucu 2, sözü Sunucu 1'e verir.\n23. slayt sonunda Sunucu 1, sözü Sunucu 2'ye verir.\n28. slaytta Sunucu 2 sunumu bitirir."),
             p("Kullanım", "label"),
             p("İngilizce sunumu ekrana yansıtın. Bu dosyadaki paragraflar doğrudan Türkçe anlatım için yazıldı. 'Ekranda vurgula' satırları konuşmacıya hatırlatmadır; sesli okunmaları gerekmez. Formülleri harf harf okumak yerine yapılan işlemi açıklayın."),
             p("Kısa anlatım rotası", "label"),
             p("Süre kısıtlıysa 1, 2, 5, 8, 9, 11, 14, 15, 19, 21, 23, 26, 28. slaytları kullanın. Bu rotada fiziksel sistemden öğrenmeye geçiş 9'dan sonra, fiziksel sonuca geçiş 21'den sonra, model yorumuna geçiş 23'ten sonra olur. Geçiş cümlelerini bu sıraya göre kısaltın."),
             p("Son 11 teknik yedek sayfa, soru gelirse açılmak üzere ayrılmıştır. O sayfaların açıklamaları ayrı prova notlarında bulunur.", "cue"),
             PageBreak()]
    main = [s for s in slides if not s.get("backup")]
    for start in range(0, len(main), 2):
        for offset, slide in enumerate(main[start:start + 2], start + 1):
            presenter = PRESENTERS[slide["presenter"]]
            story.append(KeepTogether([
                p(f"Slayt {offset} - {slide['title'].replace(chr(10), ' ')}", "heading"),
                p(presenter["label"] + " / " + presenter["role"], "label"),
                p(slide["script_tr"]),
                p("Ekranda vurgula: " + slide["screen_cue_tr"], "cue"), Spacer(1, 10)]))
        if start + 2 < len(main):
            story.append(PageBreak())
    def footer(c, doc):
        c.setFont("Body", 9)
        c.setFillColor(colors.HexColor(MUTED))
        c.drawString(44, 25, "ENG401")
        c.drawRightString(A4[0] - 44, 25, str(doc.page))
    doc = SimpleDocTemplate(str(path), pagesize=A4, rightMargin=44, leftMargin=44,
                           topMargin=39, bottomMargin=42, title="Türkçe Sunum Konuşma Metni")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


def validate_code_excerpts(slides):
    checks = []
    normalize = lambda value: re.sub(r"\s+", "", value.split("#", 1)[0].split("%", 1)[0])
    for index, slide in enumerate(slides, 1):
        sections = list(slide.get("code_sections", []))
        if slide.get("snippet"):
            sections.append(dict(lines=slide["snippet"], source=slide["snippet_source"]))
        for section in sections:
            source = ROOT / section["source"]
            source_lines = [normalize(line) for line in source.read_text(encoding="utf-8").splitlines()]
            for line in section["lines"]:
                if normalize(line) not in source_lines:
                    raise ValueError(f"Slide {index}: displayed code is not in {section['source']}: {line}")
            checks.append(dict(slide=index, source=section["source"], lines=len(section["lines"]), matched=True))
    (TMP / "code_excerpt_checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    register_fonts()
    report = json.loads((ROOT / "outputs/pf_sus/metrics.json").read_text(encoding="utf-8"))
    history = json.loads((ROOT / "outputs/pf_sus/model/training.json").read_text(encoding="utf-8"))["history"]
    supplied = json.loads((ROOT / "tools/pf_received_figures.json").read_text(encoding="utf-8"))
    slides = presentation_content(report)
    validate_code_excerpts(slides)
    plots(report, history, supplied)
    path = OUTPUT / "PF_SUS_Presentation_EN.pdf"
    c = canvas.Canvas(str(path), pagesize=(W, H), pageCompression=1)
    c.setTitle("Fairness-Aware User Selection")
    c.setSubject("Learning PF-SUS selections using an MLP; project results and reported simulator comparison")
    for i, slide in enumerate(slides, 1):
        c.bookmarkPage(f"slide-{i}")
        c.addOutlineEntry(f"{i}. {slide['title'].replace(chr(10), ' ')}", f"slide-{i}", level=0)
        render_slide(c, slide, i, len(slides), report, supplied)
    c.save()
    notes_pdf(slides, report, OUTPUT / "PF_SUS_Presentation_Notes_TR.pdf")
    speaking_script_pdf(slides, OUTPUT / "PF_SUS_Turkce_Konusma_Metni.pdf")
    bad = [item for item in CHECKS if item["x"] < 0 or item["top"] < 0 or item["x"] + item["width"] > W + .5 or item["top"] + item["height"] > H - 28]
    (TMP / "layout_checks.json").write_text(json.dumps(dict(pages=len(slides), issues=bad), indent=2, ensure_ascii=False), encoding="utf-8")
    if bad:
        raise ValueError(f"PDF layout issues: {bad}")
    print(path)
    print(OUTPUT / "PF_SUS_Presentation_Notes_TR.pdf")
    print(OUTPUT / "PF_SUS_Turkce_Konusma_Metni.pdf")


if __name__ == "__main__":
    main()
