"""Export measured PF-SUS learning results and a model architecture figure."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def render_pf_visuals(report: dict, history: list[dict], directory: str | Path) -> None:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), layout="constrained")
    epochs = [h["epoch"] for h in history]
    axes[0].plot(epochs, [h["train_loss"] for h in history], label="Training", color="#16848b", lw=2)
    axes[0].plot(epochs, [h["validation_loss"] for h in history], label="Validation", color="#d38a37", lw=2)
    axes[0].axvline(report["best_epoch"], color="#74889a", ls="--", label=f"En iyi checkpoint: {report['best_epoch']}")
    axes[0].set(title="BCE kaybı", xlabel="Epoch", ylabel="Loss")
    axes[0].legend(fontsize=9)
    axes[1].plot(epochs, [h["validation_exact_top4_accuracy_percent"] for h in history],
                 label="Tam Top-4 eşleşmesi", color="#16848b", lw=2)
    axes[1].plot(epochs, [h["validation_overlap_percent"] for h in history],
                 label="Ortalama Top-4 örtüşmesi", color="#4b78a3", lw=2)
    axes[1].set(title="Validation başarısı (PF-SUS referansına göre)", xlabel="Epoch", ylabel="%", ylim=(0, 105))
    axes[1].legend(fontsize=9)
    for ax in axes:
        ax.grid(alpha=.2)
    fig.suptitle("PF-SUS etiketleriyle denetimli MLP eğitimi", fontsize=15, color="#183b50")
    fig.savefig(directory / "egitim_loss.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), layout="constrained")
    labels = ["m=1.0", "m=0.7", "m=2.0"]
    for ax, key, title in zip(axes, ("exact_top4_accuracy_percent", "mean_top4_overlap_percent"),
                              ("Tam Top-4 küme eşleşmesi", "Ortalama Top-4 örtüşmesi")):
        values = [r[key] for r in report["tests"]]
        ax.bar(np.arange(3), values, color=["#16848b", "#4b78a3", "#d38a37"], width=.55)
        ax.set_xticks(np.arange(3), labels)
        ax.set(title=title, ylabel="%", ylim=(0, 110))
        ax.grid(axis="y", alpha=.18)
        ax.set_axisbelow(True)
        for i, value in enumerate(values):
            ax.text(i, value + 2, f"%{value:.2f}", ha="center", fontsize=12, color="#183b50")
    fig.suptitle("Test sırası: m1, m07, m2 · Her test 1.500 slot", fontsize=14, color="#183b50")
    fig.supxlabel("Ölçütler PF-SUS etiketini taklidi ölçer. Uzun vadeli adalet MATLAB’da ayrıca değerlendirilmelidir.", fontsize=9)
    fig.savefig(directory / "test_top4_sonuclari.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(14, 5), layout="constrained")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    widths = report["architecture"]
    xs = [.12, .38, .64, .88]
    for i, (x, width) in enumerate(zip(xs, widths)):
        text = f"{width}\n" + ("Girdi" if i == 0 else "Çıkış skoru" if i == 3 else "Gizli katman")
        ax.text(x, .57, text, ha="center", va="center", fontsize=18, color="#173d51",
                bbox=dict(boxstyle="round,pad=0.9", facecolor="#e4f1f2" if i in (0, 3) else "#edf1f5", edgecolor="#8ca8b2"))
        if i < 3:
            ax.annotate("", xy=(xs[i + 1] - .087, .57), xytext=(x + .087, .57),
                        arrowprops=dict(arrowstyle="->", color="#4f788b", lw=2))
        if i in (1, 2):
            ax.text(x, .29, f"ReLU\nDropout %{100 * report['dropout']:g}", ha="center", fontsize=12, color="#536d7e")
    ax.text(.5, .94, "PF-SUS referansını öğrenen MLP", fontsize=20, ha="center", weight="bold", color="#173d51")
    ax.text(.5, .1, "40 Re(H) + 40 Im(H) + 10 Norm + 10 T_avg = 100 girdi\n"
            "Training: BCEWithLogitsLoss · Tahmin: Sigmoid + tam 4 farklı kullanıcı (Top-4)",
            ha="center", fontsize=12, color="#536d7e", linespacing=1.7)
    fig.savefig(directory / "mlp_mimarisi.png", dpi=160)
    plt.close(fig)


def write_handoff_note(report: dict, path: str | Path) -> None:
    lines = ["PF-SUS MLP SONUÇLARI", "", "Hedef: EEE'nin adalet odaklı PF-SUS seçimlerini denetimli öğrenmeyle taklit etmek.",
             "", "DOSYA SIRASI: m1 -> m07 -> m2", "",
             "ml_pred_m1.csv, ml_pred_m07.csv, ml_pred_m2.csv dosyalarının her biri 1500 satır x 4 sütundur.",
             "Başlık yoktur. Kullanıcı numaraları 1..10 arasındadır. Her satırda dört farklı kullanıcı vardır.",
             "Satır sırası ilgili test CSV'siyle aynıdır. Sütunlar azalan model skoru sırasındadır.",
             "MATLAB tarafında readmatrix ile doğrudan okunabilir. +1 eklemeyin; indeksler zaten 1 tabanlıdır.",
             "", "MODEL", f"Katmanlar: {' -> '.join(map(str, report['architecture']))}",
             f"Gizli aktivasyon: ReLU; dropout={report['dropout']}; çıktı: sigmoid, Top-4.",
             f"Parametre sayısı: {report['model_parameters']}",
             f"Training: {report['train_rows']} satır, validation: {report['validation_rows']} satır.",
             "Validation, train_PF_SUS.csv dosyasının son %20'sidir. Yalnız training minibatch'leri karıştırılır.",
             "StandardScaler yalnız training bölümüne fit edildi; validation/test yalnız transform aldı.",
             f"En iyi checkpoint: epoch {report['best_epoch']}; çalıştırılan epoch: {report['epochs_run']}.",
             "Model/test ayarları test sonuçlarına göre seçilmedi. Testler eğitim ve checkpoint seçimi tamamlandıktan sonra değerlendirildi.",
             "", "TEST SONUÇLARI (sıra m1, m07, m2)"]
    for result in report["tests"]:
        lines += [f"{result['test']}: tam Top-4 eşleşmesi %{result['exact_top4_accuracy_percent']:.4f}; "
                  f"ortalama örtüşme %{result['mean_top4_overlap_percent']:.4f}; "
                  f"ortalama doğru kullanıcı {result['mean_correct_users']:.4f}/4; "
                  f"tahmin {result['timing']['ms_per_slot']:.8f} ms/slot."]
    lines += ["", "SÜRE ÖLÇÜMÜ", "predict_proba + Top-4 işlemi tüm 1500 slotta ölçüldü; batch süresi 1500'e bölündü.",
              "StandardScaler transform, dosya I/O, eğitim, metrikler ve fiziksel hesap bu süreye dahil değildir.",
              "Isınma sonrası 31 tekrarın medyanı raporlandı. Bu, batch başına amorti edilmiş maliyettir; tek slot çevrimiçi gecikmesi değildir.",
              "Her testin kendi ms/slot değerini ilgili MATLAB değerlendirmesinde ml_time_ms değişkenine yazın.",
              "Farklı makinelerde ölçülmüş sürelerden doğrudan hız üstünlüğü çıkarmayın.",
              f"Makine: {report['environment']['machine']}; CPU: {report['environment']['processor']}",
              f"PyTorch {report['environment']['torch']}; CPU threads={report['environment']['cpu_threads']}",
              "", "METRİKLER", "Tam eşleşme: seçilen dört kişinin tamamı PF-SUS referans grubuyla aynı mı?",
              "Örtüşme: her slotta ortak seçilen kişi sayısı / 4, sonra slot ortalaması.",
              "Bu ölçütler toplam verimi veya uzun vadeli adaleti doğrudan ölçmez.",
              "", "MATLAB DEĞERLENDİRMESİ", "Referans PF-SUS, optimum Exhaustive Search etiketi değildir.",
              "Bu paket kayıtlı geçmişle Top-4 seçimlerini içerir. Hız ve Jain hesabı için main.py replay kullanılır.",
              "Kapalı çevrim karşılaştırması referans geçmişinden başlar ve her yöntemin kendi hızlarıyla devam eder.",
              "Top-4 örtüşmesi fiziksel adalet göstergesi olarak yorumlanmamalıdır.",
              "simulation_results.mat bu pakette yoktur. EEE tarafında kalır.",
              "", "GÖRSELLER", "mlp_mimarisi.png", "egitim_loss.png", "test_top4_sonuclari.png", ""]
    Path(path).write_text("\n".join(lines), encoding="utf-8-sig")
