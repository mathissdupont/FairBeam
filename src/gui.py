from __future__ import annotations

import json
import os
import queue
import threading
import tkinter as tk
from dataclasses import replace
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Callable

import numpy as np

from src.config import Config
from src.data import Dataset, integer, load_dataset, provenance_label, save_dataset, users_from_text, write_csv_template


class App:
    def __init__(self, root: tk.Tk, config: Config) -> None:
        self.root, self.config = root, config
        self.data: Dataset | None = None
        self.test: Dataset | None = None
        self.predictions: dict[str, dict] = {}
        self.events: queue.Queue = queue.Queue()
        self.busy = False
        self.dirty = False
        self.buttons: list[ttk.Button] = []
        self.matrix: list[list[tk.StringVar]] = []
        self.settings = {name: tk.StringVar(value=str(getattr(config, name)))
                         for name in ("M", "K", "S", "snr_db", "epochs", "patience")}
        self.sample = tk.StringVar()
        self.group = tk.StringVar()
        self.snr = tk.StringVar(value=str(config.snr_db))
        self.users = tk.StringVar()
        self.rate = tk.StringVar()
        self.reference_algorithm = tk.StringVar(value="unspecified")
        self.model_path = tk.StringVar(value=str(Path("outputs/models/default/model.pt")))
        self.result_path = tk.StringVar(value=str(Path("outputs/eee/eee_results.csv")))
        self.result_sample = tk.StringVar()
        self.result_algorithm = tk.StringVar(value="MLP User Selection")
        self.result_users = tk.StringVar()
        self.result_rate = tk.StringVar()
        self.result_time = tk.StringVar()
        self.result_machine = tk.StringVar()
        self.status = tk.StringVar(value="Veri bekleniyor • Gerçek fiziksel hesaplamalar EEE tarafından sağlanır.")
        root.title("ENG401 • Kullanıcı Seçimi / EEE Veri Paneli")
        width = min(1260, root.winfo_screenwidth() - 60)
        height = min(900, root.winfo_screenheight() - 80)
        root.geometry(f"{width}x{height}+20+10")
        root.minsize(min(1080, width), min(700, height))
        root.protocol("WM_DELETE_WINDOW", self.close)
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("TFrame", background="#f3f6fa")
        style.configure("TLabel", background="#f3f6fa", font=("Segoe UI", 10))
        style.configure("Title.TLabel", font=("Segoe UI", 21, "bold"), foreground="#153e57")
        style.configure("TButton", padding=(9, 6), font=("Segoe UI", 10))
        style.configure("TNotebook.Tab", padding=(15, 9), font=("Segoe UI", 10))
        style.configure("TLabelframe", background="#f3f6fa", bordercolor="#d9e3eb")
        style.configure("TLabelframe.Label", background="#f3f6fa", foreground="#153e57", font=("Segoe UI", 10, "bold"))
        style.configure("Card.TFrame", background="white")
        style.configure("CardCaption.TLabel", background="white", foreground="#65798b", font=("Segoe UI", 9))
        style.configure("CardValue.TLabel", background="white", foreground="#16364a", font=("Segoe UI", 17, "bold"))
        style.configure("Banner.TLabel", background="#e1f0f0", foreground="#14636c", font=("Segoe UI", 9))
        top = ttk.Frame(root, padding=(22, 16))
        top.pack(fill="x")
        ttk.Label(top, text="ENG401 / Kullanıcı seçimi", style="Title.TLabel").pack(anchor="w")
        ttk.Label(top, text="EEE verisini gir → referans seçimleriyle eğit → ML seçimlerini EEE hesabına gönder → sonuçları karşılaştır").pack(anchor="w", pady=(4, 0))
        ttk.Label(root, textvariable=self.status, wraplength=1200, padding=(22, 8)).pack(side="bottom", fill="x")
        self.tabs = ttk.Notebook(root)
        self.tabs.pack(fill="both", expand=True, padx=18, pady=(0, 8))
        self.data_tab = ttk.Frame(self.tabs, padding=14)
        self.ml_tab = ttk.Frame(self.tabs, padding=18)
        self.results_tab = ttk.Frame(self.tabs, padding=18)
        self.tabs.add(self.data_tab, text="1 · Kanal verileri")
        self.tabs.add(self.ml_tab, text="2 · Eğitim ve ML seçimi")
        self.tabs.add(self.results_tab, text="3 · EEE sonuçları")
        self._build_data()
        self._build_ml()
        self._build_results()
        from src.dashboard import Dashboard
        self.dashboard = Dashboard(self.tabs, self)
        self.tabs.insert(0, self.dashboard, text="Görsel analiz")
        from src.pf_panel import PFPanel
        self.pf_panel = PFPanel(self.tabs, self)
        self.tabs.insert(1, self.pf_panel, text="PF-SUS / EEE")
        self.tabs.select(self.dashboard)
        self.model_path.trace_add("write", lambda *_: self.invalidate_test())
        root.after(100, self._poll)

    def button(self, frame: tk.Misc, text: str, command: Callable, **pack: object) -> ttk.Button:
        button = ttk.Button(frame, text=text, command=lambda: self.guard(command))
        button.pack(**(pack or {"side": "left", "padx": 3}))
        self.buttons.append(button)
        return button

    def close(self) -> None:
        if self.busy:
            messagebox.showinfo("İşlem sürüyor", "Pencereyi kapatmadan önce çalışan işlemin bitmesini bekleyin.", parent=self.root)
            return
        if self.dirty and not messagebox.askyesno("Kaydedilmemiş veriler", "Veri setindeki değişiklikler henüz dosyaya kaydedilmedi. Yine de kapatılsın mı?", parent=self.root):
            return
        self.root.destroy()

    def guard(self, action: Callable) -> None:
        try:
            if self.busy:
                raise ValueError("Çalışan işlemin tamamlanmasını bekleyin.")
            action()
        except Exception as exc:
            messagebox.showerror("İşlem tamamlanamadı", str(exc), parent=self.root)

    def field(self, parent: tk.Misc, label: str, variable: tk.StringVar, row: int, col: int,
              width: int = 18) -> None:
        ttk.Label(parent, text=label).grid(row=row, column=col, sticky="w", padx=5, pady=3)
        ttk.Entry(parent, textvariable=variable, width=width).grid(row=row + 1, column=col, sticky="ew", padx=5, pady=(0, 7))

    def _build_data(self) -> None:
        settings = ttk.LabelFrame(self.data_tab, text="Sistem parametreleri", padding=8)
        settings.pack(fill="x")
        for i, name in enumerate(("M", "K", "S", "snr_db")):
            self.field(settings, {"M": "Anten (M)", "K": "Aday kullanıcı (K)",
                                  "S": "Seçilecek (S)", "snr_db": "Varsayılan SNR (dB)"}[name], self.settings[name], 0, i, 16)
        ttk.Button(settings, text="Parametreleri uygula", command=lambda: self.guard(self.apply_settings)).grid(row=1, column=4, padx=14)
        actions = ttk.Frame(self.data_tab, padding=(0, 8))
        actions.pack(fill="x")
        self.button(actions, "CSV / NPZ yükle", self.load)
        self.button(actions, "Veri setini kaydet", self.save)
        self.button(actions, "Boş CSV şablonu al", self.template)
        form = ttk.Frame(self.data_tab)
        form.pack(fill="x")
        for i, (label, var) in enumerate((("Senaryo kimliği", self.sample), ("Temel kanal / grup kimliği", self.group),
                                        ("Bu senaryonun SNR (dB)", self.snr),
                                        ("Referans kullanıcılar (1 tabanlı)", self.users), ("Referans Sum Rate (bit/s/Hz)", self.rate))):
            self.field(form, label, var, 0, i, 23)
        reference = ttk.Frame(self.data_tab)
        reference.pack(fill="x", pady=(0, 6))
        ttk.Label(reference, text="Referans yöntem:").pack(side="left", padx=5)
        from src.evaluation import ALGORITHMS
        ttk.Combobox(reference, textvariable=self.reference_algorithm,
                     values=("unspecified", *ALGORITHMS[:-1]), state="readonly", width=28).pack(side="left")
        ttk.Label(reference, text="Etiket ve Sum Rate tahmin verisinde boş bırakılabilir.").pack(side="left", padx=15)
        self.matrix_frame = ttk.LabelFrame(self.data_tab, text="H kanal matrisi • solda gerçek, sağda sanal bileşenler", padding=8)
        self._matrix_grid()
        edits = ttk.Frame(self.data_tab, padding=(0, 8))
        edits.pack(fill="x")
        self.button(edits, "Senaryoyu ekle / güncelle", self.add_sample)
        self.button(edits, "Formu temizle", self.clear_form)
        self.button(edits, "Seçili senaryoyu sil", self.delete_sample)
        ttk.Label(edits, text="Listeden çift tıklayarak düzenleyin.").pack(side="left", padx=12)
        self.tree = ttk.Treeview(self.data_tab, columns=("id", "group", "snr", "users", "rate"), show="headings", height=5)
        for name, title in zip(self.tree["columns"], ("Senaryo", "Grup", "SNR (dB)", "Referans kullanıcılar", "Sum Rate")):
            self.tree.heading(name, text=title)
            self.tree.column(name, width=170)
        self.tree.pack(fill="x")
        self.tree.bind("<Double-1>", lambda _: self.guard(self.edit_sample))
        # Reserve list/actions before giving the remaining height to the scrollable H grid.
        self.tree.pack_forget()
        edits.pack_forget()
        self.tree.pack(side="bottom", fill="x")
        edits.pack(side="bottom", fill="x")
        self.matrix_frame.pack(fill="both", expand=True)

    def _matrix_grid(self) -> None:
        for child in self.matrix_frame.winfo_children():
            child.destroy()
        self.matrix = []
        canvas = tk.Canvas(self.matrix_frame, highlightthickness=0, background="#f3f6fa", height=230)
        scrollbar = ttk.Scrollbar(self.matrix_frame, orient="vertical", command=canvas.yview)
        horizontal = ttk.Scrollbar(self.matrix_frame, orient="horizontal", command=canvas.xview)
        horizontal.pack(side="bottom", fill="x")
        scrollbar.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        canvas.configure(yscrollcommand=scrollbar.set, xscrollcommand=horizontal.set)
        table = ttk.Frame(canvas)
        canvas.create_window((0, 0), window=table, anchor="nw")
        table.bind("<Configure>", lambda _: canvas.configure(scrollregion=canvas.bbox("all")))
        for j in range(2 * self.config.M):
            ttk.Label(table, text=f"{'Gerçek' if j < self.config.M else 'Sanal'} · A{j % self.config.M + 1}").grid(row=0, column=j + 1, padx=7)
        for u in range(self.config.K):
            ttk.Label(table, text=f"Kullanıcı {u + 1}").grid(row=u + 1, column=0, padx=8)
            row = []
            for j in range(2 * self.config.M):
                variable = tk.StringVar()
                entry = ttk.Entry(table, textvariable=variable, width=11)
                entry.grid(row=u + 1, column=j + 1, padx=3, pady=3)
                entry.bind("<Control-v>", lambda event, u=u, j=j: self.paste_matrix(event, u, j))
                row.append(variable)
            self.matrix.append(row)

    def paste_matrix(self, event: tk.Event, u: int, j: int) -> str | None:
        text = self.root.clipboard_get()
        if "\t" not in text and "\n" not in text:
            return None
        try:
            rows = [line.split("\t") for line in text.strip("\r\n").splitlines()]
            if u + len(rows) > self.config.K or any(j + len(row) > 2 * self.config.M for row in rows):
                raise ValueError("Yapıştırılan tablo H alanına sığmıyor.")
            values = [[float(x.strip()) for x in row] for row in rows]
            if not all(np.isfinite(row).all() for row in values):
                raise ValueError("Tablo yalnız sonlu sayılar içermeli.")
            for du, row in enumerate(values):
                for dj, value in enumerate(row):
                    self.matrix[u + du][j + dj].set(str(value))
        except ValueError as exc:
            messagebox.showerror("Tablo yapıştırılamadı", str(exc), parent=self.root)
        return "break"

    def apply_settings(self) -> None:
        config = replace(self.config, **{name: integer(self.settings[name].get(), name) for name in ("M", "K", "S")},
                         snr_db=float(self.settings["snr_db"].get()))
        if self.data is not None and (config.M, config.K, config.S) != (self.config.M, self.config.K, self.config.S):
            if not messagebox.askyesno("Yeni sistem", "Açık veri seti panelden kaldırılacak. Kaydedilmemiş veriler kaybolabilir. Devam edilsin mi?", parent=self.root):
                return
            self.data = None
            self.dirty = False
        self.config = config
        self.snr.set(str(config.snr_db))
        self._matrix_grid()
        self.refresh()

    def active_data(self) -> Dataset:
        if self.data is None:
            raise ValueError("Önce kanal verisi ekleyin veya CSV/NPZ yükleyin.")
        return self.data

    def load(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("Kanal verileri", "*.csv *.npz")])
        if path:
            data = load_dataset(path, self.config)
            if self.data is not None and not messagebox.askyesno("Veri yükle", "Açık veri seti değiştirilecek. Devam edilsin mi?", parent=self.root):
                return
            self.data = data
            self.dirty = False
            self.refresh()

    def save(self) -> None:
        data = self.active_data()
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV", "*.csv"), ("NumPy", "*.npz")])
        if path:
            save_dataset(data, path)
            self.dirty = False
            self.status.set(f"{len(data.H)} senaryo kaydedildi: {path}")

    def template(self) -> None:
        path = filedialog.asksaveasfilename(initialfile="eee_template.csv", defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if path:
            write_csv_template(path, self.config)
            self.status.set(f"Boş şablon kaydedildi: {path}. Sayılarda ondalık nokta kullanın.")

    def add_sample(self) -> None:
        c = self.config
        if self.data is not None and self.data.provenance != "eee":
            raise ValueError("Sentetik/test verisine gerçek EEE senaryosu eklenemez. Ayrı bir veri dosyası kullanın.")
        if any(not cell.get().strip() for row in self.matrix for cell in row):
            raise ValueError("H matrisinin tüm gerçek ve sanal bileşenlerini girin. Eksik katsayıları boş bırakmayın.")
        matrix = np.array([[float(v.get()) for v in row] for row in self.matrix])
        mask = None
        if self.users.get().strip():
            mask = np.zeros((1, c.K))
            mask[0, users_from_text(self.users.get(), c)] = 1
        new = Dataset((matrix[:, :c.M] + 1j * matrix[:, c.M:])[None],
                      np.array([float(self.snr.get())]), np.array([self.sample.get().strip()]),
                      np.array([self.group.get().strip()]), c, mask,
                      np.array([float(self.rate.get()) if self.rate.get().strip() else np.nan]),
                      np.array([self.reference_algorithm.get()]))
        data = self.data
        if data is not None:
            existing = np.flatnonzero(data.sample_id == new.sample_id[0])
            if len(existing) and not messagebox.askyesno("Senaryo güncelle", "Aynı kimlikteki senaryo güncellenecek. Devam edilsin mi?", parent=self.root):
                return
            keep = np.flatnonzero(data.sample_id != new.sample_id[0])
            if (data.selected_mask is None) != (new.selected_mask is None) and len(keep):
                raise ValueError("Bir veri setindeki tüm senaryolar etiketli veya tümü etiketsiz olmalı.")
            if len(keep):
                old = data.subset(keep)
                new = Dataset(np.concatenate([old.H, new.H]), np.concatenate([old.snr_db, new.snr_db]),
                              np.concatenate([old.sample_id, new.sample_id]), np.concatenate([old.group_id, new.group_id]), c,
                              np.concatenate([old.selected_mask, new.selected_mask]) if new.selected_mask is not None else None,
                              np.concatenate([old.reference_sum_rate if old.reference_sum_rate is not None else np.full(len(old.H), np.nan), new.reference_sum_rate]),
                              np.concatenate([old.reference_algorithm if old.reference_algorithm is not None else np.full(len(old.H), "unspecified"), new.reference_algorithm]))
        self.data = new
        self.dirty = True
        self.refresh()
        self.status.set(f"{len(new.H)} senaryo hazır. Kalıcı dosya için ‘Veri setini kaydet’ düğmesini kullanın.")

    def refresh(self) -> None:
        self.tree.delete(*self.tree.get_children())
        self.invalidate_test()
        if self.data is not None:
            for i, sid in enumerate(self.data.sample_id):
                users = "—" if self.data.selected_mask is None else ", ".join(str(x + 1) for x in np.flatnonzero(self.data.selected_mask[i]))
                rate = "—" if self.data.reference_sum_rate is None or not np.isfinite(self.data.reference_sum_rate[i]) else f"{self.data.reference_sum_rate[i]:.4f}"
                self.tree.insert("", "end", iid=str(i), values=(sid, self.data.group_id[i], self.data.snr_db[i], users, rate))
            source = provenance_label(self.data.provenance)
            self.status.set(f"{len(self.data.H)} senaryo • {len(np.unique(self.data.group_id))} bağımsız grup • {source}")
        if hasattr(self, "dashboard"):
            self.dashboard.data_changed()

    def invalidate_test(self) -> None:
        self.test = None
        self.predictions = {}
        self.samples_combo["values"] = ()
        self.result_sample.set("")
        self.result_users.set("")
        self.result_rate.set("")
        self.result_time.set("")
        self.result_machine.set("")
        if hasattr(self, "dashboard"):
            self.dashboard.reset_model()

    def clear_form(self) -> None:
        for variable in (self.sample, self.group, self.users, self.rate):
            variable.set("")
        for row in self.matrix:
            for cell in row:
                cell.set("")

    def edit_sample(self) -> None:
        if not self.tree.selection():
            return
        i = int(self.tree.selection()[0])
        d = self.active_data()
        self.sample.set(d.sample_id[i])
        self.group.set(d.group_id[i])
        self.snr.set(str(d.snr_db[i]))
        self.users.set("" if d.selected_mask is None else ", ".join(str(x + 1) for x in np.flatnonzero(d.selected_mask[i])))
        self.rate.set("" if d.reference_sum_rate is None or not np.isfinite(d.reference_sum_rate[i]) else str(d.reference_sum_rate[i]))
        self.reference_algorithm.set("unspecified" if d.reference_algorithm is None else str(d.reference_algorithm[i]))
        for u, row in enumerate(self.matrix):
            for j, variable in enumerate(row):
                value = d.H[i, u, j % self.config.M]
                variable.set(str(value.real if j < self.config.M else value.imag))

    def delete_sample(self) -> None:
        if not self.tree.selection():
            raise ValueError("Listeden silinecek senaryoyu seçin.")
        if messagebox.askyesno("Senaryo sil", "Seçili senaryo panelden silinsin mi?", parent=self.root):
            d = self.active_data()
            keep = [i for i in range(len(d.H)) if i != int(self.tree.selection()[0])]
            self.data = d.subset(keep) if keep else None
            self.dirty = True
            self.refresh()

    def _build_ml(self) -> None:
        ttk.Label(self.ml_tab, text="Referans seçimleriyle MLP eğitimi", font=("Segoe UI", 15, "bold")).pack(anchor="w")
        ttk.Label(self.ml_tab, text="En az 7 bağımsız kanal grubu gerekir. Gruplar yaklaşık %70 / %15 / %15 ayrılır.\nNormalizasyon yalnız eğitim kümesinden öğrenilir; en iyi validation checkpoint saklanır.", wraplength=1100).pack(anchor="w", pady=10)
        fields = ttk.Frame(self.ml_tab)
        fields.pack(anchor="w")
        self.field(fields, "En fazla epoch", self.settings["epochs"], 0, 0)
        self.field(fields, "Early stopping sabrı", self.settings["patience"], 0, 1)
        row = ttk.Frame(self.ml_tab)
        row.pack(fill="x", pady=10)
        self.button(row, "Modeli eğit", self.start_training)
        self.button(row, "Eğitilmiş model seç", self.select_model)
        ttk.Label(self.ml_tab, text="Model dosyası").pack(anchor="w")
        ttk.Entry(self.ml_tab, textvariable=self.model_path, width=110).pack(fill="x", pady=(3, 12))
        row = ttk.Frame(self.ml_tab)
        row.pack(fill="x")
        self.button(row, "Test seçimlerini EEE’ye aktar", self.export_test)
        self.button(row, "Açık veriye tahmin yap", self.predict_all)
        self.log = tk.Text(self.ml_tab, height=17, background="#122b3b", foreground="#d8eef5", font=("Consolas", 10), relief="flat", padx=14, pady=12, state="disabled")
        self.log.pack(fill="both", expand=True, pady=15)
        ttk.Label(self.ml_tab, text="Tahmin gruplarının Sum Rate hesabı EEE’de yapılır. Panel fiziksel model veya geleneksel seçim algoritması üretmez.", wraplength=1100).pack(anchor="w")

    def append_log(self, text: str) -> None:
        self.log.configure(state="normal")
        self.log.insert("end", text + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def job(self, action: Callable, done: Callable | None = None) -> None:
        if self.busy:
            raise ValueError("İşlem sürüyor.")
        self.busy = True
        for button in self.buttons:
            button.configure(state="disabled")
        self.status.set("İşlem sürüyor…")
        def worker() -> None:
            try:
                value = action()
                self.events.put(("done", (done, value)))
            except Exception as exc:
                self.events.put(("error", str(exc)))
        threading.Thread(target=worker, daemon=True).start()

    def _poll(self) -> None:
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == "log":
                    self.append_log(value)
                    self.status.set(value)
                    continue
                self.busy = False
                for button in self.buttons:
                    button.configure(state="normal")
                if kind == "error":
                    self.status.set("İşlem tamamlanamadı.")
                    messagebox.showerror("İşlem tamamlanamadı", value, parent=self.root)
                else:
                    self.status.set("İşlem tamamlandı.")
                    callback, result = value
                    if callback:
                        self.guard(lambda: callback(result))
        except queue.Empty:
            pass
        self.root.after(100, self._poll)

    def start_training(self) -> None:
        from src.training import train
        data = self.active_data()
        config = replace(self.config, epochs=integer(self.settings["epochs"].get(), "Epoch"),
                         patience=integer(self.settings["patience"].get(), "Patience"))
        directory = filedialog.askdirectory(title="Model ve eğitim kayıtlarının kaydedileceği klasör")
        if not directory:
            return
        if (Path(directory) / "model.pt").exists() and not messagebox.askyesno("Model kaydet", "Bu klasördeki model değiştirilecek. Devam edilsin mi?", parent=self.root):
            return
        def done(report: dict) -> None:
            self.model_path.set(str(Path(directory) / "model.pt"))
            self.append_log("Eğitim tamamlandı. " + json.dumps(report["sample_counts"], ensure_ascii=False))
            self.dashboard.training_complete(report["history"])
            self.status.set("Model hazır. Test seçimlerini EEE’ye aktarabilirsiniz.")
        self.job(lambda: train(data, config, directory, lambda msg: self.events.put(("log", msg))), done)

    def select_model(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("PyTorch model", "*.pt")])
        if path:
            self.model_path.set(path)
            self.test = None

    def _prepare_test(self) -> None:
        from src.training import Predictor
        predictor = Predictor(self.model_path.get())
        self.test = predictor.test_data(self.active_data())
        self.predictions = {p["sample_id"]: p for p in predictor.predict(self.test)}
        self.samples_combo["values"] = self.test.sample_id.tolist()
        self.result_sample.set(str(self.test.sample_id[0]))
        self.fill_result_selection()

    def export_test(self) -> None:
        from src.evaluation import export_requests
        self._prepare_test()
        directory = filedialog.askdirectory(title="EEE seçim isteği ve sonuç şablonu klasörü")
        if not directory:
            return
        if (Path(directory) / "eee_results.csv").exists() and not messagebox.askyesno("EEE sonuç dosyası", "Klasördeki eee_results.csv yeniden oluşturulacak. Girilmiş sonuçlar kaybolabilir. Devam edilsin mi?", parent=self.root):
            return
        path = export_requests(self.test, list(self.predictions.values()), directory)
        self.result_path.set(str(path))
        self.append_log(f"{len(self.test.H)} test senaryosu dışa aktarıldı: {directory}")
        self.status.set("EEE sonuçlarını şablona yazabilir veya ‘EEE sonuçları’ sekmesindeki formdan girebilirsiniz.")

    def predict_all(self) -> None:
        from src.training import Predictor
        predictor = Predictor(self.model_path.get())
        predictions = predictor.predict(self.active_data())
        path = filedialog.asksaveasfilename(initialfile="predictions.json", defaultextension=".json", filetypes=[("JSON", "*.json")])
        if path:
            # JSON interface uses the same zero-based convention as Python/NPZ.
            Path(path).write_text(json.dumps(dict(index_base=0, predictions=predictions), indent=2), encoding="utf-8")
        self.append_log("Kullanıcılar (1 tabanlı):\n" + "\n".join(f"{p['sample_id']}: {[u + 1 for u in p['selected_users']]}" for p in predictions))
        self.status.set("Tahmin tamamlandı. Başarı ölçümleri kayıtlı test ayrımında hesaplanır.")

    def _build_results(self) -> None:
        from src.evaluation import ALGORITHMS
        ttk.Label(self.results_tab, text="EEE hesaplarını doğrudan girin", font=("Segoe UI", 15, "bold")).pack(anchor="w")
        ttk.Label(self.results_tab, text="H, SNR ve seçilen kullanıcılar için fiziksel modelinizde hesapladığınız değeri girin.\nMLP grubunu panel sabitler. Sum Rate (bit/s/Hz); seçim süresi (ms). Boş sonuçlar beklemede kalır.").pack(anchor="w", pady=10)
        path_row = ttk.Frame(self.results_tab)
        path_row.pack(fill="x", pady=8)
        ttk.Entry(path_row, textvariable=self.result_path, width=95).pack(side="left", fill="x", expand=True)
        self.button(path_row, "Sonuç CSV seç", self.choose_results)
        row = ttk.Frame(self.results_tab)
        row.pack(fill="x", pady=7)
        self.button(row, "Test senaryolarını getir", self._prepare_test)
        ttk.Label(row, text="Önce eğitimde kullanılan kanal veri setini ve modeli açın.").pack(side="left", padx=12)
        form = ttk.Frame(self.results_tab)
        form.pack(fill="x", pady=8)
        ttk.Label(form, text="Test senaryosu").grid(row=0, column=0, sticky="w", padx=5)
        self.samples_combo = ttk.Combobox(form, textvariable=self.result_sample, state="readonly", width=28)
        self.samples_combo.grid(row=1, column=0, padx=5, pady=8)
        self.samples_combo.bind("<<ComboboxSelected>>", lambda _: self.guard(self.fill_result_selection))
        ttk.Label(form, text="Algoritma").grid(row=0, column=1, sticky="w", padx=5)
        combo = ttk.Combobox(form, textvariable=self.result_algorithm, values=ALGORITHMS, state="readonly", width=28)
        combo.grid(row=1, column=1, padx=5, pady=8)
        combo.bind("<<ComboboxSelected>>", lambda _: self.guard(self.fill_result_selection))
        self.field(form, "Seçilen kullanıcılar (1 tabanlı)", self.result_users, 0, 2, 28)
        self.result_users_entry = form.grid_slaves(row=1, column=2)[0]
        self.field(form, "Sum Rate (bit/s/Hz)", self.result_rate, 2, 0, 28)
        self.field(form, "Seçim süresi (ms, isteğe bağlı)", self.result_time, 2, 1, 28)
        self.field(form, "Makine / ölçüm kimliği (isteğe bağlı)", self.result_machine, 4, 0, 40)
        self.machine_label = ttk.Label(self.results_tab, text="Süre karşılaştırması yalnız aynı makine ve ölçüm kapsamı için yapılır.", wraplength=1100)
        self.machine_label.pack(anchor="w", pady=6)
        actions = ttk.Frame(self.results_tab)
        actions.pack(fill="x", pady=10)
        self.button(actions, "Bu sonucu dosyaya kaydet", self.save_result)
        self.button(actions, "Karşılaştır ve grafikleri oluştur", self.start_evaluation)
        self.button(actions, "Çıktı klasörünü aç", self.open_outputs)
        self.summary = tk.Text(self.results_tab, height=13, background="white", font=("Consolas", 10), relief="flat", padx=12, pady=12, state="disabled")
        self.summary.pack(fill="both", expand=True)

    def fill_result_selection(self) -> None:
        if not self.result_sample.get() or not self.predictions:
            return
        prediction = self.predictions[self.result_sample.get()]
        mlp = self.result_algorithm.get() == "MLP User Selection"
        self.result_users_entry.configure(state="normal")
        self.result_users.set(", ".join(str(x + 1) for x in prediction["selected_users"]) if mlp else "")
        self.result_users_entry.configure(state="readonly" if mlp else "normal")
        self.result_time.set(str(prediction["selection_time_ms"]) if mlp else "")
        self.result_machine.set(prediction["machine_id"] if mlp else "")
        self.result_rate.set("")
        i = list(self.test.sample_id).index(self.result_sample.get())
        matrix = np.array2string(self.test.H[i], precision=5)
        self.machine_label.configure(text=f"{prediction['sample_id']} · SNR {self.test.snr_db[i]} dB · M={self.config.M}, K={self.config.K}, S={self.config.S}\nH, dışa aktarılan test_channels.csv dosyasında tam hassasiyetle bulunur.\nML süre kimliği: {prediction['machine_id']}")
        self.summary.configure(state="normal")
        self.summary.delete("1.0", "end")
        self.summary.insert("end", f"EEE hesabı için H [K, M]:\n{matrix}\n\nSeçilen kullanıcılar: {self.result_users.get() or 'EEE yönteminin seçimini girin'}")
        self.summary.configure(state="disabled")

    def choose_results(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("EEE sonuçları", "*.csv")])
        if path:
            self.result_path.set(path)

    def save_result(self) -> None:
        from src.evaluation import save_manual_result
        if self.test is None:
            raise ValueError("Önce ‘Test senaryolarını getir’ düğmesine basın.")
        path = Path(self.result_path.get())
        path.parent.mkdir(parents=True, exist_ok=True)
        if self.result_algorithm.get() == "MLP User Selection":
            prediction = self.predictions[self.result_sample.get()]
            users = ";".join(str(x + 1) for x in prediction["selected_users"])
            elapsed, machine = str(prediction["selection_time_ms"]), prediction["machine_id"]
        else:
            users, elapsed, machine = self.result_users.get(), self.result_time.get(), self.result_machine.get()
        save_manual_result(path, self.test, self.result_sample.get(), self.result_algorithm.get(),
                           users, self.result_rate.get().strip(), elapsed.strip(), machine.strip())
        self.status.set(f"EEE sonucu kaydedildi: {self.result_sample.get()} / {self.result_algorithm.get()}")

    def start_evaluation(self) -> None:
        from src.evaluation import evaluate
        from src.plots import render_plots
        from src.training import Predictor
        data = self.active_data()
        predictor = Predictor(self.model_path.get())
        results = self.result_path.get() if Path(self.result_path.get()).is_file() else None
        def work() -> dict:
            report = evaluate(data, predictor, "outputs/evaluation", results)
            render_plots(report, predictor.metadata["history"], "outputs/evaluation/plots")
            return report
        def done(report: dict) -> None:
            text = provenance_label(report["provenance"]) + "\n\n"
            for row in report["algorithms"]:
                text += row["algorithm"] + "\n"
                for label, key in (("Sum Rate", "average_sum_rate"), ("Süre (ms)", "average_selection_time_ms"),
                                   ("Optimum farkı (%)", "optimality_gap_percent"), ("Exact accuracy (%)", "exact_selection_accuracy_percent")):
                    value = row[key]
                    text += f"  {label}: {'veri bekleniyor' if value is None else f'{value:.4f}'}\n"
            self.summary.configure(state="normal")
            self.summary.delete("1.0", "end")
            self.summary.insert("end", text)
            self.summary.configure(state="disabled")
            self.dashboard.evaluation_complete(report)
            self.status.set("Karşılaştırma ve grafikler: outputs/evaluation. Eksik sonuçlar veri bekleniyor olarak gösterilir.")
        self.job(work, done)

    def open_outputs(self) -> None:
        Path("outputs").mkdir(exist_ok=True)
        os.startfile(str(Path("outputs").resolve()))


def run(config: Config, bundle: str | None = None, pf: bool = False) -> None:
    root = tk.Tk()
    app = App(root, config)
    if bundle:
        root.after(150, lambda: app.guard(lambda: app.dashboard._load_bundle(Path(bundle))))
    elif pf:
        app.tabs.select(app.pf_panel)
        if Path("outputs/pf_sus/metrics.json").is_file():
            root.after(150, lambda: app.guard(app.pf_panel.load_results))
    root.mainloop()
