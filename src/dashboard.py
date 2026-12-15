"""Code-free dataset generation and interactive, data-derived desktop plots."""
from __future__ import annotations

import json
import tkinter as tk
from dataclasses import replace
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import TYPE_CHECKING

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from src.config import Config
from src.data import integer, load_dataset, provenance_label
from src.visuals import (comparison_figure, dataset_figure, new_figure, pending,
                         scenario_figure, snr_figure, training_figure)

if TYPE_CHECKING:
    from src.gui import App


class Dashboard(ttk.Frame):
    def __init__(self, parent: tk.Misc, app: App) -> None:
        super().__init__(parent, padding=12)
        self.app = app
        self.canvas: FigureCanvasTkAgg | None = None
        self.figure = None
        self.predictor = None
        self.report: dict | None = None
        self.history: list[dict] = []
        self.sample_no = tk.StringVar(value="1")
        self.view = tk.StringVar(value="Senaryo")
        self.groups = tk.StringVar(value="2000")
        self.snr_levels = tk.StringVar(value="0, 5, 10, 15, 20")
        self.generator = tk.StringVar(value="Rayleigh / ZF")
        self.banner = tk.StringVar(value="Veri yükleyin veya hazır sentetik demoyu açın.")
        self.card_values = [tk.StringVar(value="—") for _ in range(4)]
        self._draw_task: str | None = None
        cards = ttk.Frame(self)
        cards.pack(fill="x", pady=(0, 8))
        for i, (label, variable) in enumerate(zip(("SENARYO", "BAĞIMSIZ GRUP", "M / K / S", "VERİ KAYNAĞI"), self.card_values)):
            card = ttk.Frame(cards, style="Card.TFrame", padding=(15, 10))
            card.pack(side="left", fill="x", expand=True, padx=(0, 7))
            ttk.Label(card, text=label, style="CardCaption.TLabel").pack(anchor="w")
            ttk.Label(card, textvariable=variable, style="CardValue.TLabel").pack(anchor="w", pady=(2, 0))
        tools = ttk.Frame(self)
        tools.pack(fill="x", pady=(0, 6))
        app.button(tools, "Hazır simülasyonu aç", self.load_ready)
        ttk.Combobox(tools, textvariable=self.generator, values=("Rayleigh / ZF", "Sayısal demo"),
                     state="readonly", width=15).pack(side="left", padx=(6, 0))
        ttk.Label(tools, text="Grup:").pack(side="left", padx=(14, 3))
        ttk.Entry(tools, textvariable=self.groups, width=7).pack(side="left")
        ttk.Label(tools, text="SNR (dB):").pack(side="left", padx=(12, 3))
        ttk.Entry(tools, textvariable=self.snr_levels, width=18).pack(side="left")
        app.button(tools, "Veri oluştur ve eğit", self.create_demo)
        nav = ttk.Frame(self)
        nav.pack(fill="x", pady=(0, 5))
        selector = ttk.Combobox(nav, textvariable=self.view,
                                values=("Senaryo", "Veri seti", "Eğitim", "Karşılaştırma", "SNR analizi"),
                                state="readonly", width=17)
        selector.pack(side="left", padx=(3, 9))
        selector.bind("<<ComboboxSelected>>", lambda _: app.guard(self.redraw))
        app.button(nav, "‹", lambda: self.step(-1))
        ttk.Label(nav, text="Örnek:").pack(side="left", padx=(10, 3))
        self.sample_spin = ttk.Spinbox(nav, textvariable=self.sample_no, from_=1, to=1, width=7,
                                      command=lambda: app.guard(self.redraw))
        self.sample_spin.pack(side="left")
        self.sample_spin.bind("<Return>", lambda _: app.guard(self.redraw))
        app.button(nav, "›", lambda: self.step(1))
        app.button(nav, "ML seçimini göster", self.show_prediction)
        app.button(nav, "Grafiği PNG kaydet", self.save_figure)
        ttk.Label(self, textvariable=self.banner, style="Banner.TLabel", wraplength=1150,
                  padding=(10, 6)).pack(fill="x", pady=(2, 5))
        self.plot_frame = ttk.Frame(self, style="Card.TFrame")
        self.plot_frame.pack(fill="both", expand=True)
        self.redraw()
        self.bind("<Destroy>", self._on_destroy, add=True)

    def _on_destroy(self, event: tk.Event) -> None:
        if event.widget is self and self._draw_task:
            self.after_cancel(self._draw_task)
            self._draw_task = None

    def schedule_draw(self) -> None:
        if self._draw_task:
            self.after_cancel(self._draw_task)
        self._draw_task = self.after(80, self._scheduled_draw)

    def _scheduled_draw(self) -> None:
        self._draw_task = None
        self.app.guard(self.redraw)

    def reset_model(self) -> None:
        self.predictor = None
        self.history = []
        self.report = None
        self.schedule_draw()

    def data_changed(self) -> None:
        self.reset_model()
        self.sample_no.set("1")
        data = self.app.data
        self.sample_spin.configure(to=1 if data is None else len(data.H))
        if data is None:
            for value in self.card_values:
                value.set("—")
        else:
            for variable, value in zip(self.card_values, (
                f"{len(data.H):,}", f"{len(np.unique(data.group_id)):,}",
                f"{data.config.M} / {data.config.K} / {data.config.S}",
                {"eee": "EEE", "software_fixture": "Yazılım testi", "synthetic_demo": "Sentetik demo", "synthetic_simulation": "Rayleigh / ZF"}[data.provenance])):
                variable.set(value)

    def step(self, delta: int) -> None:
        data = self.app.active_data()
        index = integer(self.sample_no.get(), "Örnek")
        self.sample_no.set(str(min(len(data.H), max(1, index + delta))))
        self.redraw()

    def redraw(self) -> None:
        data = self.app.data
        if data is None:
            figure = new_figure("Kanal verisini görerek keşfet", "H → özellikler → MLP → tam S kullanıcı seçimi")
            ax = figure.subplots()
            pending(ax, "Başlamak için", "‘Hazır simülasyonu aç’ ile veri setini ve eğitilmiş modeli yükleyin.\n\nKendi EEE veriniz için ‘Kanal verileri’ sekmesini kullanın.")
            self.banner.set("Hazır simülasyon: 2.000 bağımsız Rayleigh kanal × 5 SNR = 10.000 senaryo. M=4, K=8, S=3.")
        else:
            source = provenance_label(data.provenance)
            if self.view.get() == "Veri seti":
                figure = dataset_figure(data)
                self.banner.set(source + " • SNR dağılımı, referans seçimler ve grup ayrımı.")
            elif self.view.get() == "Eğitim":
                if not self.history and Path(self.app.model_path.get()).is_file():
                    self._load_model()
                figure = training_figure(self.history, data.provenance)
                self.banner.set(source + " • Eğriler validation kümesine aittir; test başarısı karşılaştırmada gösterilir.")
            elif self.view.get() == "Karşılaştırma":
                figure = comparison_figure(self.report, data.provenance)
                self.banner.set(source + " • Eksik fiziksel sonuçlar veri bekleniyor olarak gösterilir.")
            elif self.view.get() == "SNR analizi":
                figure = snr_figure(self.report, data.provenance)
                self.banner.set(source + " • Her SNR noktasında aynı bağımsız test kanalları kullanılır.")
            else:
                index = integer(self.sample_no.get(), "Örnek") - 1
                if not 0 <= index < len(data.H):
                    raise ValueError(f"Örnek numarası 1–{len(data.H)} aralığında olmalı.")
                prediction = None if self.predictor is None else self.predictor.predict(data.subset([index]))[0]
                figure = scenario_figure(data, index, prediction)
                refs = "yok" if data.selected_mask is None else ", ".join(str(x + 1) for x in np.flatnonzero(data.selected_mask[index]))
                chosen = "model bekleniyor" if prediction is None else ", ".join(str(x + 1) for x in prediction["selected_users"])
                role = "yeni örnek"
                if self.predictor is not None:
                    role = next((name for name, ids in self.predictor.metadata["split"].items()
                                 if str(data.sample_id[index]) in ids), role)
                self.banner.set(f"{source} • {role} • Referans: {refs} • ML: {chosen} • {data.sample_id[index]}")
        self._display(figure)

    def _display(self, figure) -> None:
        if self.canvas is not None:
            self.canvas.get_tk_widget().destroy()
        if self.figure is not None:
            self.figure.clear()
        self.figure = figure
        self.canvas = FigureCanvasTkAgg(figure, master=self.plot_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.canvas.draw_idle()

    def _load_model(self) -> None:
        from src.training import Predictor
        predictor = Predictor(self.app.model_path.get())
        data = self.app.active_data()
        if (predictor.config.M, predictor.config.K, predictor.config.S) != (data.config.M, data.config.K, data.config.S):
            raise ValueError("Model ve veri M/K/S değerleri uyuşmuyor.")
        if predictor.metadata["provenance"] != data.provenance:
            raise ValueError("Demo model ve gerçek EEE verisini karıştırmayın; bu veri kaynağı için model seçin/eğitin.")
        self.predictor = predictor
        # Only display a training history against its own dataset.
        if data.fingerprint() == predictor.metadata["fingerprint"]:
            self.history = predictor.metadata["history"]
        else:
            self.history = []

    def show_prediction(self) -> None:
        self._load_model()
        self.view.set("Senaryo")
        self.redraw()

    def _load_bundle(self, directory: Path) -> None:
        metadata = json.loads((directory / "data/metadata.json").read_text(encoding="utf-8"))
        config = Config(**metadata["config"])
        data = load_dataset(directory / "data" / metadata.get("dataset_file", "synthetic_demo.npz"), config)
        if self.app.dirty and not messagebox.askyesno("Demo aç", "Kaydedilmemiş veri seti panelden kaldırılacak. Devam edilsin mi?", parent=self.app.root):
            return
        self.app.data = data
        self.app.config = config
        for name, variable in self.app.settings.items():
            variable.set(str(getattr(config, name)))
        self.app.snr.set(str(config.snr_db))
        self.app.dirty = False
        self.app._matrix_grid()
        self.app.model_path.set(str(directory / "model/model.pt"))
        self.app.refresh()
        if self._draw_task:
            self.after_cancel(self._draw_task)
            self._draw_task = None
        self._load_model()
        report_file = directory / "evaluation/metrics.json"
        if report_file.is_file():
            self.report = json.loads(report_file.read_text(encoding="utf-8"))
        self.view.set("Senaryo")
        self.redraw()
        self.app.tabs.select(self)
        self.app.result_path.set(str(directory / "evaluation/simulation_results.csv") if data.provenance == "synthetic_simulation" else str(directory / "eee/eee_results.csv"))
        self.app.status.set(f"{len(data.H):,} senaryo ve model yüklendi • {provenance_label(data.provenance)}")

    def load_ready(self) -> None:
        directory = Path("outputs/simulation")
        if not (directory / "model/model.pt").is_file():
            raise ValueError("Hazır simülasyon bulunamadı. ‘Veri oluştur ve eğit’ ile oluşturun; varsayılan klasör outputs/simulation.")
        self._load_bundle(directory)

    def create_demo(self) -> None:
        from src.demo import build_demo
        from src.simulation import build_simulation
        groups = integer(self.groups.get(), "Grup sayısı")
        levels = tuple(float(x.strip()) for x in self.snr_levels.get().replace(";", ",").split(",") if x.strip())
        if groups < 7 or not levels or len(set(levels)) != len(levels) or not np.isfinite(levels).all():
            raise ValueError("En az 7 grup ve farklı sonlu sayılardan oluşan SNR listesi girin.")
        directory = filedialog.askdirectory(title="Demo verisi, model ve görsellerin kaydedileceği klasör")
        if not directory:
            return
        directory = Path(directory)
        if any(directory.iterdir()) and not messagebox.askyesno("Demo oluştur", "Bu klasördeki demo dosyaları yeniden oluşturulacak. Devam edilsin mi?", parent=self.app.root):
            return
        config = self.app.config
        builder = build_simulation if self.generator.get() == "Rayleigh / ZF" else build_demo
        if self.generator.get() == "Rayleigh / ZF":
            config = replace(config, feature_set="channel")
        def done(summary: dict) -> None:
            self.app.append_log(f"Sentetik veri ve model hazır: {summary['samples']} örnek, kaynak: {summary['provenance']}.")
            self._load_bundle(directory)
        self.app.job(lambda: builder(config, directory, groups, levels,
                                        lambda msg: self.app.events.put(("log", msg))), done)

    def training_complete(self, history: list[dict]) -> None:
        self._load_model()
        self.history = history
        self.view.set("Eğitim")
        self.schedule_draw()

    def evaluation_complete(self, report: dict) -> None:
        self.report = report
        self.view.set("Karşılaştırma")
        self.schedule_draw()

    def save_figure(self) -> None:
        path = filedialog.asksaveasfilename(initialfile="eng401_gorsel.png", defaultextension=".png", filetypes=[("PNG", "*.png")])
        if path:
            self.figure.savefig(path, dpi=180, facecolor=self.figure.get_facecolor())
            self.app.status.set(f"Görsel kaydedildi: {path}")
