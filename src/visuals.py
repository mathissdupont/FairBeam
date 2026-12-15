"""Figures shared by the desktop dashboard and exported PNGs; no invented rates."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from src.data import Dataset, group_split, provenance_label

NAVY, TEAL, ORANGE, MUTED = "#16364a", "#098b91", "#ed9950", "#65798b"
BACKGROUND = "#f1f5f9"


def new_figure(title: str, subtitle: str) -> Figure:
    fig = Figure(figsize=(12, 7.2), dpi=110, facecolor=BACKGROUND, layout="constrained")
    fig.suptitle(title, fontsize=16, fontweight="bold", color=NAVY, x=.03, ha="left")
    # Reserve a separate header row so the source remains visible in GUI and exports.
    fig.supxlabel(subtitle, fontsize=9, color=MUTED)
    return fig


def style_axes(ax, title: str) -> None:
    ax.set_facecolor("white")
    ax.set_title(title, loc="left", color=NAVY, fontsize=11, fontweight="bold", pad=10)
    ax.tick_params(colors=MUTED, labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#dce5ed")
    ax.set_axisbelow(True)


def pending(ax, title: str, message: str = "Veri bekleniyor") -> None:
    style_axes(ax, title)
    ax.text(.5, .5, message, transform=ax.transAxes, ha="center", va="center",
            color=MUTED, fontsize=11, linespacing=1.7)
    ax.set_xticks([])
    ax.set_yticks([])


def channel_statistics(H: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    energy = np.abs(H) ** 2
    power = energy.sum(axis=1)
    norm = np.sqrt(power[:, None] * power[None, :])
    similarity = np.divide(np.abs(H @ H.conj().T), norm,
                           out=np.zeros_like(norm), where=norm > 0)
    return energy, power, np.clip(similarity, 0, 1)


def scenario_figure(data: Dataset, index: int = 0, prediction: dict | None = None) -> Figure:
    if prediction is not None and (prediction["sample_id"] != str(data.sample_id[index]) or
                                   prediction["scenario_hash"] != data.scenario_hash(index)):
        raise ValueError("Görsel tahmin mevcut senaryoyla uyuşmuyor.")
    fig = new_figure(f"Kanalı keşfet  /  {data.sample_id[index]}",
                     f"{provenance_label(data.provenance)}  •  SNR {data.snr_db[index]:g} dB  •  "
                     f"M={data.config.M}   K={data.config.K}   S={data.config.S}")
    axes = fig.subplots(2, 2)
    energy, power, similarity = channel_statistics(data.H[index])
    users = np.arange(1, data.config.K + 1)
    ax = axes[0, 0]
    style_axes(ax, "01 / Kanal gücü haritası · |H|²")
    heatmap = ax.imshow(energy, cmap="YlGnBu", aspect="auto", interpolation="nearest")
    ax.set_xticks(np.arange(data.config.M), [f"A{i + 1}" for i in range(data.config.M)])
    ax.set_yticks(users - 1, [f"U{u}" for u in users])
    fig.colorbar(heatmap, ax=ax, shrink=.85, label="Bağıl güç")
    reference = [] if data.selected_mask is None else np.flatnonzero(data.selected_mask[index]).tolist()
    chosen = [] if prediction is None else prediction["selected_users"]
    ax = axes[0, 1]
    style_axes(ax, "02 / Kullanıcıların toplam kanal gücü")
    bars = ax.bar(users, power, color=[ORANGE if u - 1 in reference else "#c9d9e5" for u in users], width=.65)
    for u in chosen:
        bars[u].set_edgecolor(TEAL)
        bars[u].set_linewidth(3)
    ax.set_xticks(users, [f"U{u}" for u in users])
    ax.set_ylabel("Σ |H|² · bağıl birim", fontsize=9, color=MUTED)
    ax.grid(axis="y", alpha=.15)
    legends = []
    if reference:
        legends.append(Patch(facecolor=ORANGE, label="Referans seçimi"))
    if prediction is not None:
        legends.append(Patch(facecolor="white", edgecolor=TEAL, linewidth=2, label="ML seçimi"))
    if legends:
        ax.legend(handles=legends, fontsize=8, frameon=False)
    ax = axes[1, 0]
    if prediction is None:
        pending(ax, "03 / ML kullanıcı skorları", "Model seçip ‘ML seçimini göster’e basın.\nSeçim skorları burada görünecek.")
    else:
        style_axes(ax, "03 / ML skorları · seçilen kullanıcılar vurgulu")
        ax.bar(users, prediction["scores"], color=[TEAL if u - 1 in chosen else "#d7e5eb" for u in users])
        ax.set_ylim(0, 1.1)
        ax.set_xticks(users, [f"U{u}" for u in users])
        ax.set_ylabel("Sigmoid skoru", fontsize=9, color=MUTED)
        ax.grid(axis="y", alpha=.15)
        for u in chosen:
            ax.text(u + 1, prediction["scores"][u] + .035, "SEÇİLDİ", ha="center", fontsize=7, color=TEAL, weight="bold")
    ax = axes[1, 1]
    style_axes(ax, "04 / Kanalların normalize benzerliği")
    image = ax.imshow(similarity, vmin=0, vmax=1, cmap="Blues", aspect="auto", interpolation="nearest")
    step = max(1, data.config.K // 10)
    ticks = np.arange(0, data.config.K, step)
    ax.set_xticks(ticks, [f"U{x + 1}" for x in ticks])
    ax.set_yticks(ticks, [f"U{x + 1}" for x in ticks])
    fig.colorbar(image, ax=ax, shrink=.85, label="0 farklı · 1 benzer")
    return fig


def dataset_figure(data: Dataset) -> Figure:
    fig = new_figure("Veri setine genel bakış", f"{provenance_label(data.provenance)}  •  "
                     f"{len(data.H):,} örnek  •  {len(np.unique(data.group_id)):,} bağımsız grup")
    axes = fig.subplots(2, 2)
    levels, counts = np.unique(data.snr_db, return_counts=True)
    ax = axes[0, 0]
    style_axes(ax, "01 / SNR dağılımı")
    ax.bar(np.arange(len(levels)), counts, color=TEAL)
    if len(levels) <= 15:
        ax.set_xticks(np.arange(len(levels)), [f"{level:g}" for level in levels])
    else:
        ax.clear()
        style_axes(ax, "01 / SNR dağılımı")
        ax.hist(data.snr_db, bins=20, color=TEAL)
    ax.set(xlabel="SNR (dB)", ylabel="Örnek sayısı")
    ax = axes[0, 1]
    style_axes(ax, "02 / Referans seçim dağılımı")
    if data.selected_mask is None:
        pending(ax, "02 / Referans seçim dağılımı", "Referans kullanıcılar bekleniyor")
    else:
        ax.bar(np.arange(1, data.config.K + 1), data.selected_mask.sum(axis=0), color=ORANGE)
        ax.set_xticks(np.arange(1, data.config.K + 1))
        ax.set(xlabel="Kullanıcı numarası", ylabel="Seçilme sayısı")
    ax = axes[1, 0]
    style_axes(ax, "03 / Grup bazlı eğitim ayrımı")
    if len(np.unique(data.group_id)) < 7:
        pending(ax, "03 / Grup bazlı eğitim ayrımı", "En az 7 bağımsız grup gerekli")
    else:
        split = group_split(data, data.config.seed)
        ax.bar(["Training", "Validation", "Test"], [len(ids) for ids in split.values()],
               color=[TEAL, "#5087ba", ORANGE])
        ax.set_ylabel("Örnek sayısı")
        for pos, ids in enumerate(split.values()):
            ax.text(pos, len(ids), f"{len(ids)} örnek\n{len(np.unique(data.group_id[ids]))} grup",
                    ha="center", va="bottom", fontsize=8, color=NAVY)
        ax.margins(y=.25)
    ax = axes[1, 1]
    style_axes(ax, "04 / Ortalama kanal gücü dağılımı")
    ax.hist(np.mean(np.abs(data.H) ** 2, axis=(1, 2)), bins=25, color="#5087ba", alpha=.9)
    ax.set(xlabel="Ortalama |H|² · bağıl birim", ylabel="Örnek sayısı")
    return fig


def training_figure(history: list[dict], provenance: str = "eee") -> Figure:
    fig = new_figure("Modelin öğrenme süreci", provenance_label(provenance))
    axes = fig.subplots(1, 2)
    if not history:
        pending(axes[0], "Kayıp eğrileri", "Eğitim geçmişi bekleniyor")
        pending(axes[1], "Validation seçim doğruluğu", "Eğitim geçmişi bekleniyor")
        return fig
    epochs = [h["epoch"] for h in history]
    style_axes(axes[0], "Training / Validation loss")
    axes[0].plot(epochs, [h["train_loss"] for h in history], color=TEAL, lw=2.3, label="Training")
    axes[0].plot(epochs, [h["validation_loss"] for h in history], color=ORANGE, lw=2.3, label="Validation")
    axes[0].set(xlabel="Epoch", ylabel="BCE loss")
    axes[0].legend(frameon=False)
    style_axes(axes[1], "Validation · tam kullanıcı kümesi eşleşmesi")
    accuracy = np.array([h["selection_accuracy"] for h in history])
    axes[1].plot(epochs, accuracy, color=TEAL, lw=2.3)
    axes[1].fill_between(epochs, accuracy, color=TEAL, alpha=.12)
    axes[1].set(xlabel="Epoch", ylabel="Exact accuracy (%)", ylim=(0, 105))
    for ax in axes:
        ax.grid(alpha=.15)
    return fig


def comparison_figure(report: dict | None, provenance: str = "eee") -> Figure:
    fig = new_figure("Algoritmaları karşılaştır", provenance_label(provenance))
    axes = fig.subplots(2, 2)
    metrics = [("average_sum_rate", "Ortalama Sum Rate", "bit/s/Hz"),
               ("average_selection_time_ms", "Seçim süresi · aynı makine", "ms"),
               ("optimality_gap_percent", "Optimality gap", "%"),
               ("exact_selection_accuracy_percent", "ML tam seçim doğruluğu", "%")]
    for ax, (key, title, unit) in zip(axes.flat, metrics):
        rows = [] if report is None else [r for r in report["algorithms"] if r[key] is not None]
        if not rows:
            pending(ax, title)
            continue
        style_axes(ax, title)
        labels = [r["algorithm"].replace(" Selection", "").replace("Strongest Channel First", "Strongest") for r in rows]
        ax.bar(np.arange(len(rows)), [r[key] for r in rows], color=TEAL)
        ax.set_xticks(np.arange(len(rows)), labels, rotation=15, ha="right")
        ax.set_ylabel(unit)
        ax.grid(axis="y", alpha=.15)
    return fig


def snr_figure(report: dict | None, provenance: str = "eee") -> Figure:
    fig = new_figure("SNR değiştikçe performans", provenance_label(provenance))
    axes = fig.subplots(1, 2)
    buckets = [] if report is None else report.get("by_snr", [])
    colors = ["#9cabb7", "#5087ba", "#7859ad", "#d79743", "#16364a", TEAL]
    from src.evaluation import ALGORITHMS
    for ax, key, title, unit in (
        (axes[0], "average_sum_rate", "SNR / Ortalama Sum Rate", "bit/s/Hz"),
        (axes[1], "optimality_gap_percent", "SNR / Optimality Gap", "%"),
    ):
        style_axes(ax, title)
        lines = 0
        for algorithm, color in zip(ALGORITHMS, colors):
            points = [(b["snr_db"], row[key]) for b in buckets for row in b["algorithms"]
                      if row["algorithm"] == algorithm and row[key] is not None]
            if points:
                x, y = zip(*points)
                ax.plot(x, y, marker="o", color=color, lw=2.5 if algorithm == "MLP User Selection" else 1.5,
                        label=algorithm.replace(" Selection", ""))
                lines += 1
        if not lines:
            pending(ax, title)
        else:
            ax.set(xlabel="SNR (dB)", ylabel=unit)
            ax.grid(alpha=.15)
            ax.legend(fontsize=8, frameon=False)
    return fig


def export_visuals(data: Dataset, directory: str | Path, prediction: dict | None = None,
                   history: list[dict] | None = None, report: dict | None = None) -> None:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    figures = {"channel_overview.png": scenario_figure(data, 0, prediction),
               "dataset_overview.png": dataset_figure(data),
               "training_dashboard.png": training_figure(history or [], data.provenance),
               "comparison_dashboard.png": comparison_figure(report, data.provenance)}
    for name, figure in figures.items():
        figure.savefig(directory / name, dpi=160, facecolor=BACKGROUND)
        figure.clear()
