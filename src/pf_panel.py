from __future__ import annotations

import json
import os
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import TYPE_CHECKING

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.image import imread

if TYPE_CHECKING:
    from src.gui import App


class PFPanel(ttk.Frame):
    """Separate EEE PF-SUS workflow; does not reinterpret the original simulator data."""
    def __init__(self, parent: tk.Misc, app: App) -> None:
        super().__init__(parent, padding=16)
        self.app = app
        self.source = tk.StringVar(value="outputs/pf_sus/inputs")
        self.output = tk.StringVar(value=str(Path("outputs/pf_sus")))
        self.view = tk.StringVar(value="Model mimarisi")
        self.report: dict | None = None
        self.canvas = None
        self.figure = None
        ttk.Label(self, text="EEE verisiyle adalet odaklı PF-SUS öğrenimi", font=("Segoe UI", 16, "bold")).pack(anchor="w")
        ttk.Label(self, text="100 girdi · 10 kullanıcı · tam 4 seçim. Test sırası: m1, m07, m2. Test satırları korunur.").pack(anchor="w", pady=(6, 10))
        for label, variable, browse in (("Dört kaynak CSV'nin klasörü", self.source, self.select_source),
                                         ("Model ve teslim çıktılarının klasörü", self.output, self.select_output)):
            row = ttk.Frame(self)
            row.pack(fill="x", pady=3)
            ttk.Label(row, text=label, width=34).pack(side="left")
            ttk.Entry(row, textvariable=variable).pack(side="left", fill="x", expand=True, padx=6)
            app.button(row, "Klasör seç", browse)
        actions = ttk.Frame(self)
        actions.pack(fill="x", pady=9)
        app.button(actions, "Eğit ve Top-4 oluştur", self.start)
        app.button(actions, "Hazır sonuçları göster", self.load_results)
        app.button(actions, "Kapalı çevrim ve optimum", self.start_replay)
        app.button(actions, "Teslim klasörünü aç", self.open_handoff)
        self.tree = ttk.Treeview(self, columns=("test", "exact", "overlap", "time"), show="headings", height=3)
        for key, heading in zip(self.tree["columns"], ("Test sırası", "Tam Top-4 eşleşmesi (%)", "Ortalama örtüşme (%)", "Tahmin (ms/slot, batch)")):
            self.tree.heading(key, text=heading)
            self.tree.column(key, width=220)
        self.tree.pack(fill="x", pady=7)
        ttk.Label(self, text="Tablo, PF-SUS seçimleriyle uyumu gösterir. Hız ve Jain adalet indeksi için kapalı çevrim deneyini çalıştırın.",
                  style="Banner.TLabel", padding=(10, 7), wraplength=1150).pack(fill="x", pady=5)
        selector = ttk.Combobox(self, textvariable=self.view, values=("Model mimarisi", "Eğitim / loss", "Test sonuçları"), state="readonly", width=26)
        selector.pack(anchor="w", pady=5)
        selector.bind("<<ComboboxSelected>>", lambda _: app.guard(self.show_figure))
        self.plot_frame = ttk.Frame(self, style="Card.TFrame")
        self.plot_frame.pack(fill="both", expand=True)
        self.note = tk.StringVar(value="Hazır sonuçları açabilir veya CSV klasörünü seçerek yeniden eğitebilirsiniz.")
        ttk.Label(self, textvariable=self.note, wraplength=1150).pack(anchor="w", pady=(5, 0))

    def select_source(self) -> None:
        path = filedialog.askdirectory(title="train_PF_SUS.csv ve üç test dosyasının bulunduğu klasör")
        if path:
            self.source.set(path)

    def start_replay(self) -> None:
        from src.pf_replay import evaluate_bundle
        bundle = Path(self.output.get())
        out = bundle / "replay"
        self.app.job(lambda: evaluate_bundle(bundle, out), lambda report: self.show_replay(report, out))
        self.app.status.set("4.500 slotta 210 grup karşılaştırılıyor…")

    def show_replay(self, report: dict, out: Path) -> None:
        window = tk.Toplevel(self)
        window.title("FairBeam | Hız ve adalet karşılaştırması")
        window.transient(self.app.root)
        frame = ttk.Frame(window, padding=18)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text="10 aday, 4 seçim, 210 olası grup", font=("Segoe UI", 15, "bold")).pack(anchor="w")
        tabs = ttk.Notebook(frame)
        tabs.pack(fill="both", expand=True, pady=12)
        names = {"round_robin": "Sırayla seçim", "sus": "Saf SUS", "pf_sus": "PF-SUS referansı",
                 "ml_recorded": "MLP / kayıtlı geçmiş", "ml_closed": "MLP / kendi geçmişi",
                 "hybrid": "MLP + 15 grup taraması", "max_pf": "En yüksek PF puanı",
                 "max_rate": "En yüksek toplam hız"}
        for tag, m in (("m1", "1,0"), ("m07", "0,7"), ("m2", "2,0")):
            rows = report["tests"][tag]["methods"]
            tree = ttk.Treeview(tabs, columns=("name", "sum_rate", "jain", "min_user", "rate_gap_percent"),
                                show="headings", height=len(names))
            tabs.add(tree, text=f"  m = {m}  ")
            for key, label in zip(tree["columns"], ("Yöntem", "Toplam hız", "Jain", "En düşük hız", "Hız farkı (%)")):
                tree.heading(key, text=label)
                tree.column(key, width=230 if key == "name" else 125, anchor="w" if key == "name" else "center")
            for key, label in names.items():
                tree.insert("", "end", values=[label] + [f"{rows[key][col]:.3f}" for col in tree["columns"][1:]])
        ttk.Label(frame, wraplength=710, text="Hızlar bit/s/Hz cinsindedir. Fark, en yüksek toplam hıza göre kayıptır. "
                  "Jain 1'e yaklaştıkça kullanıcıların ortalama hızları birbirine yaklaşır. "
                  "PF puanı, geçmişte daha az hizmet alan kullanıcıların hızına daha fazla ağırlık verir.").pack(anchor="w")
        ttk.Label(frame, text=f"Sonuçlar ve seçim dosyaları → {out}", wraplength=710).pack(anchor="w", pady=(12, 0))

    def select_output(self) -> None:
        path = filedialog.askdirectory(title="PF-SUS çıktı klasörü")
        if path:
            self.output.set(path)

    def start(self) -> None:
        from src.pf_sus import PFConfig, run_pf_pipeline
        output = Path(self.output.get())
        if (output / "model/model.pt").exists() and not messagebox.askyesno("PF-SUS eğitimi", "Bu klasördeki PF-SUS modeli ve teslim sonuçları yeniden oluşturulacak. Devam edilsin mi?", parent=self.app.root):
            return
        source = self.source.get()
        config = PFConfig.load("configs/pf_sus.json")
        self.app.job(lambda: run_pf_pipeline(source, output, config,
                                             lambda text: self.app.events.put(("log", text))),
                      lambda _: self.load_results())

    def load_results(self) -> None:
        path = Path(self.output.get()) / "metrics.json"
        self.report = json.loads(path.read_text(encoding="utf-8"))
        if self.report["test_order"] != ["m1", "m07", "m2"]:
            raise ValueError("PF-SUS test sırası beklenen sözleşmeyle uyuşmuyor.")
        self.tree.delete(*self.tree.get_children())
        for result in self.report["tests"]:
            self.tree.insert("", "end", values=(result["test"], f"{result['exact_top4_accuracy_percent']:.2f}",
                                                f"{result['mean_top4_overlap_percent']:.2f}", f"{result['timing']['ms_per_slot']:.6f}"))
        self.note.set(f"Training {self.report['train_rows']} / validation {self.report['validation_rows']} · "
                      f"En iyi epoch {self.report['best_epoch']} · İndeksler 1..10, CSV'ler başlıksız 1500×4.")
        self.show_figure()
        self.app.status.set("PF-SUS sonuçları hazır. Üç tahmin CSV’si ve görseller teslim klasöründe.")

    def show_figure(self) -> None:
        filename = {"Model mimarisi": "mlp_mimarisi.png", "Eğitim / loss": "egitim_loss.png", "Test sonuçları": "test_top4_sonuclari.png"}[self.view.get()]
        path = Path(self.output.get()) / "teslim" / filename
        if not path.exists():
            raise ValueError("Önce hazır sonuçları yükleyin veya modeli eğitin.")
        if self.canvas is not None:
            self.canvas.get_tk_widget().destroy()
            self.figure.clear()
        self.figure = Figure(figsize=(11, 4.3), dpi=100, facecolor="white", layout="constrained")
        ax = self.figure.subplots()
        ax.imshow(imread(path))
        ax.axis("off")
        self.canvas = FigureCanvasTkAgg(self.figure, master=self.plot_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.canvas.draw_idle()

    def open_handoff(self) -> None:
        path = (Path(self.output.get()) / "teslim").resolve()
        if not path.is_dir():
            raise ValueError("Teslim klasörü henüz oluşturulmadı.")
        os.startfile(str(path))
