from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data import provenance_label


def render_plots(report: dict, history: list[dict], directory: str | Path) -> None:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    source = report.get("provenance", "eee")
    prefix = provenance_label(source) + "\n" if source != "eee" else ""
    fig, ax = plt.subplots(figsize=(9, 5))
    if history:
        ax.plot([h["epoch"] for h in history], [h["train_loss"] for h in history], label="Training")
        ax.plot([h["epoch"] for h in history], [h["validation_loss"] for h in history], label="Validation")
        ax.legend()
    else:
        ax.text(.5, .5, "Veri bekleniyor", ha="center", transform=ax.transAxes)
    ax.set(title=prefix + "Training / Validation Loss", xlabel="Epoch", ylabel="BCE loss")
    fig.tight_layout()
    fig.savefig(directory / "loss.png", dpi=150)
    plt.close(fig)
    for key, title, unit, filename in [
        ("average_sum_rate", "Average Sum Rate", "bit/s/Hz", "sum_rate.png"),
        ("average_selection_time_ms", "Average Selection Time — aynı makine", "ms", "selection_time.png"),
        ("optimality_gap_percent", "Optimality Gap — Exhaustive Search referansı", "%", "optimality_gap.png"),
        ("exact_selection_accuracy_percent", "Exact Selection Accuracy", "%", "accuracy.png"),
    ]:
        fig, ax = plt.subplots(figsize=(11, 6))
        rows = report["algorithms"]
        positions = list(range(len(rows)))
        for pos, row in zip(positions, rows):
            value = row[key]
            if value is None:
                ax.text(pos, .03, "Veri\nbekleniyor", ha="center", transform=ax.get_xaxis_transform(), color="#666666")
            else:
                ax.bar(pos, value, color="#187d93")
        ax.set_xticks(positions, [r["algorithm"] for r in rows], rotation=18, ha="right")
        ax.set(title=prefix + title, ylabel=unit)
        ax.set_ylim(bottom=0)
        if key == "exact_selection_accuracy_percent":
            ax.set_ylim(0, 105)
        fig.tight_layout()
        fig.savefig(directory / filename, dpi=150)
        plt.close(fig)
