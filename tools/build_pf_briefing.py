"""Build the current PF-SUS presentation using the existing offline slide viewer."""
from __future__ import annotations

import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    bundle = ROOT / "outputs/pf_sus"
    report = json.loads((bundle / "metrics.json").read_text(encoding="utf-8"))
    def image(name: str) -> str:
        return "data:image/png;base64," + base64.b64encode((bundle / "teslim" / name).read_bytes()).decode()
    def fmt(value: float, digits: int = 2) -> str:
        return f"{value:.{digits}f}".replace(".", ",")
    def slide(title: str, body: str, notes: str, speaker: str = "CENG", backup: bool = False, dark: bool = False) -> dict:
        return dict(title=title, speaker=speaker, duration="Yedek" if backup else "45–60 saniye", body=body,
                    notes='<h3>Söyleyebileceğin metin</h3>' + notes, backup=backup, dark=dark)
    table_rows = "".join(f"<tr><td>{label}</td><td>%{fmt(r['exact_top4_accuracy_percent'])}</td>"
                         f"<td>%{fmt(r['mean_top4_overlap_percent'])}</td><td>{fmt(r['timing']['ms_per_slot'],6)}</td></tr>"
                         for label, r in zip(("m=1,0", "m=0,7", "m=2,0"), report["tests"]))
    table = '<table style="width:100%;border-collapse:collapse;font-size:27px;text-align:left"><thead><tr>' + "".join(
        f'<th style="padding:18px 12px;border-bottom:2px solid #15384b">{v}</th>'
        for v in ("Test", "Tam eşleşme", "Örtüşme", "ms/slot (batch)")) + '</tr></thead><tbody>' + table_rows + '</tbody></table>'
    table = table.replace('<td>', '<td style="padding:22px 12px;border-bottom:1px solid #ccd8df">')
    slides = [
        slide("Adalet odaklı kullanıcı seçimi", '<p class="eyebrow">ENG401 / EEE verisiyle denetimli öğrenme</p>'
              '<h1>Adalet odaklı<br>kullanıcı seçimi</h1><p class="lead">PF-SUS referansından öğrenen MLP</p>'
              '<div class="numbers"><div><div class="number">10</div><div class="label">aday kullanıcı</div></div>'
              '<div><div class="number">4</div><div class="label">seçilecek kullanıcı</div></div>'
              '<div><div class="number">4</div><div class="label">baz istasyonu anteni</div></div></div>',
              '<p>“Bu aşamada on kullanıcı arasından dört kullanıcı seçiyoruz. Amacımız EEE tarafının adalet odaklı PF-SUS politikasını, kanal ve geçmiş hizmet bilgileriyle eğitilen bir MLP modeliyle taklit etmek. Bugün veri aktarımını, modeli ve üç test koşulundaki ilk sonuçları göstereceğiz.”</p>'
              '<h3>Eski prototiple fark</h3><p>Önceki 8 kullanıcı / 3 seçimli, Sum Rate hedefli yerel simülasyonun sayıları bu sunuma ait değildir. Güncel veri M=4, K=10, Top-4 ve PF-SUS etiketleridir.</p>', dark=True),
        slide("Adalet hedefi ve PF-SUS", '<h2>Adalet hedefi ve PF-SUS</h2><div class="columns"><div>'
              '<h3>EEE referansı</h3><p>PF-SUS kullanıcı grupları</p><p>Kanal bilgisi ve geçmiş ortalama verim</p>'
              '</div><div><h3>ML hedefi</h3><p>Bu durumdaki referans kullanıcı seçimini öğrenmek</p>'
              '<p class="quiet">T_avg, kullanıcıların geçmiş hizmet bilgisini taşır.</p></div></div>'
              '<p class="callout">Etiket benzerliğini ölçtük. Uzun vadeli adalet MATLAB’da değerlendirilecek.</p>',
              '<p>“Burada hedefimiz yalnız anlık toplam verim değil. EEE tarafının PF-SUS politikası geçmiş hizmet bilgisini de kullanıyor. Modelimiz bu politikanın kullanıcı seçimlerini taklit ediyor. Bunun gerçekten adil bir hizmet dağılımı oluşturup oluşturmadığını, gerçekleşen kullanıcı verimleri üzerinden ayrıca değerlendireceğiz.”</p>'
              '<h3>Önemli ayrım</h3><p>Adalet, her kullanıcıyı eşit sayıda seçmek zorunda olmak değildir. Kullanıcıların kanal koşulları ve elde ettikleri verim farklı olabilir. PF-SUS kaynak kodu/.mat dosyası bize verilmediği için politikanın matematiksel ayrıntılarını CSV etiketlerinden doğruladığımızı söylemeyin.</p>', speaker="EEE"),
        slide("EEE verisi ve test sırası", '<h2>EEE verisi ve test sırası</h2><p class="lead"><strong>6.000 satır</strong> eğitim ve doğrulama verisi</p>'
              '<p>train_PF_SUS.csv</p><div class="columns"><div><h3>Eğitim ayrımı</h3><p class="small">İlk 4.800 satır: eğitim<br>Son 1.200 satır: doğrulama</p>'
              '</div><div><h3>Ayrı testler</h3><p class="small" style="margin-bottom:8px">test_m1.csv: 1.500 slot</p><p class="small" style="margin-bottom:8px">test_m07.csv: 1.500 slot</p><p class="small">test_m2.csv: 1.500 slot</p></div></div>'
              '<p class="callout">Test sırası m1, m07, m2. Dosyaların içindeki slot sırası korunuyor.</p>',
              '<p>“Arkadaşımızdan dört CSV aldık. Altı bin satırlık dosyayı eğitim ve doğrulamada kullandık. Diğer üç dosyayı model seçimi tamamlandıktan sonra ayrı testler olarak işledik. MATLAB tarafındaki kanal dizileriyle eşleşme bozulmasın diye test dosyalarının satırlarını hiç karıştırmadık.”</p>'
              '<p>m değerleri EEE tarafının belirttiği Nakagami test koşullarıdır. Bu dosyalardaki fiziksel simülasyonu CENG tarafında yeniden hesaplamadık. Eğitimle testte tamamen aynı H satırı bulunmadığını denetledik; bu tek başına bütün zaman bağımlılıklarını ortadan kaldırdığımız anlamına gelmez.</p>'),
        slide("100 girdi ve 10 hedef etiketi", '<h2>100 girdi ve 10 hedef etiketi</h2><div class="columns"><div><h3>Girdiler (X)</h3>'
              '<p class="small">40 gerçek kanal bileşeni<br>40 sanal kanal bileşeni<br>10 kanal normu<br>10 geçmiş ortalama verim (T_avg)</p>'
              '<p class="quiet">Toplam: 100 özellik</p></div><div><h3>Hedef (Y)</h3><p class="small">10 kullanıcı için ikili seçim maskesi</p>'
              '<p class="formula">1,0,0,1,0,0,1,0,0,1</p><p class="small">Bu gerçek eğitim satırında seçilen kullanıcılar: 1, 4, 7 ve 10</p></div></div>'
              '<p class="callout">StandardScaler yalnız eğitim bölümüne fit ediliyor.</p>',
              '<p>“İlk yüz sütunu modele girdi olarak veriyoruz. Son on sütunda ise PF-SUS yönteminin seçtiği kullanıcılar bir, diğerleri sıfır. Örneğin bu eğitim satırında 1, 4, 7 ve 10 numaralı kullanıcılar seçilmiş. Normalizasyonu sadece eğitim verisinden öğrenip diğer kümelere aynı dönüşümü uyguluyoruz.”</p>'
              '<p>Girdi sırası dosyada nasılsa aynen korunur. Bu modele SNR veya önceki simülatördeki korelasyon özelliklerini eklemiyoruz. T_avg geçmiş bilgisidir. Girdinin karar anında mevcut olduğuna ilişkin fiziksel/causal sözleşmeyi EEE tarafı doğrulamalıdır.</p>'),
        slide("MLP mimarisi", '<h2>MLP mimarisi</h2><img style="width:100%;height:450px;object-fit:contain" src="' + image("mlp_mimarisi.png") + '" alt="100,128,64,10 katmanlı MLP"/>',
              '<p>“PyTorch ile 100 girdili bir MLP kurduk. İki gizli katmanda 128 ve 64 nöron var. Model her kullanıcı için bir skor üretiyor. Çıktıdaki on skordan en yüksek dördünü alarak tam dört farklı kullanıcı seçiyoruz.”</p>'
              '<p>Gizli katmanlarda ReLU ve %15 dropout var. Dropout yalnız eğitimde aktiftir. BCEWithLogitsLoss eğitimde logitleri kullanır; tahminde sigmoid skorlarını elde ederiz. Optimizasyon AdamW. Parametre sayısı 21.834. Skorlar kalibre edilmiş olasılık olarak doğrulanmadı.</p>'
              '<p>Çıkışa 0,5 eşiği koymuyoruz. Tam dört seçimi top-k işlemi garanti ediyor. Sütunlar kullanıcı seçiminin azalan skor sırasını taşıyor; fiziksel değerlendirmede kullanıcı grubunun kimliği önemlidir.</p>'),
        slide("Eğitim ve doğrulama", '<h2>Eğitim ve doğrulama</h2><img style="width:100%;height:480px;object-fit:contain" src="' + image("egitim_loss.png") + '" alt="Ölçülmüş training ve validation kaybı"/>',
              f'<p>“Eğitim kaybı azalırken doğrulama kaybını da izledik. En iyi doğrulama kaybı {report["best_epoch"]}. epoch’ta geldi. Daha sonra iyileşme olmayınca early stopping ile durduk ve en iyi checkpoint’i kullandık.”</p>'
              f'<p>Çalıştırılan epoch: {report["epochs_run"]}. Patience=20. Son epoch modelini değil validation kaybı en düşük modeli kullanıyoruz. Eğitim minibatch’leri karışır, doğrulama/test satırları karışmaz. Seed=42. Testler, checkpoint seçimi tamamlandıktan sonra açıldı; test başarısına göre model ayarı seçilmedi.</p>'
              '<p>Doğrulama kaybının sonradan yükselmesi aşırı öğrenme belirtisidir. Grafiği gizlemek yerine early stopping kararını açıklayın. Bu başlangıç modelinin geliştirmeye ihtiyacı var.</p>'),
        slide("MATLAB’a dönüş: tam Top-4", '<h2>MATLAB’a dönüş: tam Top-4</h2><div class="columns"><div><h3>Üç çıktı dosyası</h3>'
              '<p class="small">ml_pred_m1.csv<br>ml_pred_m07.csv<br>ml_pred_m2.csv</p><p>Her biri 1.500 × 4</p></div><div><h3>Aktarım kuralları</h3>'
              '<p class="small">Başlık satırı yok<br>İndeksler 1–10<br>Her satırda dört farklı kişi<br>Satır sırası kaynak testle aynı</p></div></div>'
              '<p class="callout">simulation_results.mat EEE tarafında kalıyor.</p>',
              '<p>“Seçtiğimiz kullanıcıları üç ayrı CSV olarak geri veriyoruz. Her dosyada bin beş yüz satır ve dört sütun var. Her satır, kaynak test dosyasındaki aynı slotun seçimini içeriyor. İndeksler birden ona kadar ve başlık satırı yok. EEE tarafı bu seçimleri elindeki karmaşık kanallarla fiziksel olarak değerlendirecek.”</p>'
              '<p>1 tabanlı indekslere MATLAB tarafında tekrar +1 yapılmamalı. Satır sırasını korumak, sütunları sayısal olarak sıralamakla aynı şey değildir. Biz sütunları azalan skor sırasıyla yazarız; hiçbir slotun yerini değiştirmeyiz.</p>'),
        slide("Test sonuçları", '<h2>Test sonuçları</h2>' + table +
              '<p class="callout">Örtüşme, dört seçimden ortalama kaçının PF-SUS ile ortak olduğunu gösteriyor.</p>'
              '<p class="fine">Süre: predict_proba + Top-4. 1.500 slotluk batch süresinin slot başına medyan maliyeti.</p>',
              '<p>“Dört kişilik grubun tamamını aynı seçme oranımız m1’de %6, m07’de %7,8, m2’de %6. Ortalama kullanıcı örtüşmesi ise yaklaşık %62–65. Örneğin m1’de ortalama 2,53 kullanıcı referans grupla ortak. Bu sonuçlar PF-SUS politikasını taklit başarısıdır; doğrudan adalet yüzdesi değildir.”</p>'
              '<p>Süre ölçümünden normalizasyon, dosya okuma/yazma, eğitim ve fiziksel hesap çıkarıldı. Isınma sonrası 31 tekrarın medyan batch süresi 1.500’e bölündü. Tek slot çevrimiçi gecikmesiyle karıştırmayın. EEE algoritmasının farklı makinedeki süresiyle doğrudan hız üstünlüğü iddia etmeyin.</p>'),
        slide("Adaletin fiziksel değerlendirmesi", '<h2>Adaletin fiziksel değerlendirmesi</h2><div class="columns"><div><h3>CSV’den ölçtüğümüz</h3>'
              '<p>Referans seçimle tam eşleşme</p><p>Kullanıcı örtüşmesi</p><p>Tahmin maliyeti</p></div><div><h3>MATLAB’da değerlendirilecek</h3>'
              '<p>Kullanıcı başına gerçekleşen verim</p><p>Uzun vadeli adalet</p><p>Toplam Sum Rate</p></div></div>'
              '<p class="callout">ML kararlarıyla T_avg güncellenen kapalı çevrim değerlendirme gerekli.</p>',
              '<p>“Etiketleri taklit etmek, sistemin uzun vadede adil olduğunu tek başına kanıtlamıyor. MATLAB tarafında kullanıcıların aldığı gerçek simülasyon verimlerini hesaplayıp adalet ölçüsünü değerlendireceğiz. Ayrıca T_avg’nin ML’nin kendi seçimleriyle güncellendiği kapalı çevrim deney gerekiyor.”</p>'
              '<p>CSV’deki T_avg değerleri referans politikanın oluşturduğu geçmişten gelir. ML farklı kullanıcı seçince gelecekteki T_avg de değişebilir. Sabit kayıtlı durumlar üzerinde test ile kendi durumunu oluşturan çevrimiçi politika testi aynı değildir.</p>'
              '<p>Jain gibi throughput adalet ölçüleri kullanıcı başına uzun dönem verimden hesaplanabilir; seçim sayısını ölçmek bunun yerine geçmez. PF hedefi ve raporlanacak adalet ölçüsünü EEE tarafıyla birlikte kesinleştirin. CSV’de rate olmadığı için Sum Rate/Jain/optimality gap üretmedik.</p>', speaker="EEE ve CENG"),
        slide("Sonuç ve sonraki çalışma", '<h2>Sonuç ve sonraki çalışma</h2><div class="columns"><div><h3>Hazır altyapı</h3>'
              '<p>EEE CSV veri sözleşmesi</p><p>Denetimli MLP ve Top-4 çıktıları</p><p>Tekrarlanabilir eğitim ve teslim paketi</p></div>'
              '<div><h3>Sonraki adım</h3><p>MATLAB fiziksel değerlendirmesi</p><p>Kapalı çevrim adalet kontrolü</p><p>Referans taklit başarısının geliştirilmesi</p></div></div>'
              '<p class="callout">Hedefimiz, adalet odaklı referans politikayı öğrenen ve EEE hesabına bağlanabilen bir model.</p>',
              '<p>“Veriyi okuyan, model eğiten, test sırasını koruyan ve seçilen dört kullanıcıyı MATLAB’a geri veren bir altyapı kurduk. İlk modelin taklit başarısını ölçtük. Sonraki adım, bu seçimlerin fiziksel sistemdeki verimini ve uzun vadeli adaletini EEE tarafında değerlendirmek ve modeli geliştirmek.”</p>'
              '<p>Bu aşamada “ML adaleti sağladı” veya “PF-SUS’tan daha iyi” demeyin. Ölçtüğümüz şey seçim benzerliği. Henüz eksik olan fiziksel değerlendirmeyi açıkça belirtin.</p>'),
        slide("Kısa kavram sözlüğü", '<h2>Kısa kavram sözlüğü</h2><div class="columns"><div><h3>Denetimli öğrenme</h3>'
              '<p class="small">Girdileri ve referans cevapları birlikte vererek eğitim</p><h3>PF-SUS</h3><p class="small">EEE’nin adalet odaklı referans seçim politikası</p>'
              '<h3>T_avg</h3><p class="small">Kullanıcının geçmiş ortalama verimi</p></div><div><h3>Top-4</h3><p class="small">En yüksek skorlu dört farklı kullanıcı</p>'
              '<h3>Tam eşleşme</h3><p class="small">Dört kişilik grubun birebir aynı olması</p><h3>Örtüşme</h3><p class="small">Ortak seçilen kişi sayısının dörde oranı</p></div></div>',
              '<p>Sunumdan önce ana akışı söyle: EEE fiziksel modelden X ve PF-SUS etiketi Y üretir. CENG, MLP’yi X/Y üzerinde eğitir. Test slotlarının sırasını koruyup Top-4 kullanıcıları geri verir. EEE elindeki kanallarla verim/adaleti değerlendirir.</p>', backup=True),
        slide("Olası sorular", '<h2>Olası sorular</h2><div class="questions"><p>Adaleti nasıl ölçtünüz?</p><p>Neden tam eşleşme yalnız %6–7,8?</p>'
              '<p>Neden 0,5 eşiği kullanmıyorsunuz?</p><p>Test dosyalarını neden karıştırmıyorsunuz?</p><p>MLP, PF-SUS’tan daha iyi mi?</p></div>',
              '<h3>Adaleti nasıl ölçtünüz?</h3><p>“Henüz fiziksel adalet ölçümünü tamamlamadık. Modelin adalet odaklı PF-SUS etiketlerine benzerliğini ölçtük; gerçekleşen verimler ve kapalı çevrim değerlendirmesi MATLAB tarafında.”</p>'
              '<h3>Neden tam eşleşme düşük?</h3><p>“Dört kişinin tamamının aynı olması katı bir ölçüt. Ortalama 2,47–2,62 kullanıcı ortak çıkıyor. Bu, başlangıç modelinin referansı tam öğrenmediğini ve geliştirmenin gerekli olduğunu gösteriyor.”</p>'
              '<h3>Neden threshold yok?</h3><p>“Eşik değişken sayıda kişi seçer. Sistem tam dört kullanıcı istiyor; bu yüzden Top-4 uyguluyoruz.”</p>'
              '<h3>Neden sıra önemli?</h3><p>“Her CSV satırı EEE tarafındaki belirli kanal slotuyla aynı sırada. Satırlar kayarsa yanlış kanalda yanlış kullanıcı grubu değerlendirilir.”</p>'
              '<h3>Daha iyi mi?</h3><p>“Henüz bu sonucu çıkaramayız. Şu an referansı taklit ediyoruz; fiziksel sonuçlar ve karşılaştırılabilir süre ölçümleri gerekli.”</p>', backup=True),
        slide("Teknik kayıt ve kaynaklar", '<h2>Teknik kayıt ve kaynaklar</h2><div class="columns"><div><h3>Model</h3>'
              '<p class="small">100, 128, 64, 10 katman yapısı<br>ReLU, %15 dropout<br>BCEWithLogitsLoss, AdamW<br>21.834 parametre, seed 42</p>'
              '</div><div><h3>Kaynaklar</h3><p class="small">EEE’nin dört CSV dosyası<br>model/training.json<br>metrics.json<br>row_alignment.json</p>'
              '<p class="fine">Kaynak ve tahmin dosyalarının SHA-256 kayıtları tutuluyor.</p></div></div>',
              '<p>Fiziksel katmanın bildirilen bileşenleri: Path Loss, Shadowing, Nakagami-m, ZFBF, Water-Filling ve PF-SUS. Bunları CSV’den yeniden doğruladığımızı iddia etmiyoruz. Model MATLAB kaynak/.mat dosyasını gerektirmeden sağlanan 100 özellikten kullanıcı seçiyor.</p>'
              '<p>Yazılım geliştirmede AI desteği kullanıldı. Kontrol edilmemiş bir fiziksel varsayımı veya yapılmamış bir doğrulamayı yapılmış gibi anlatmayın. Yazılım testleri veri/indeks/satır/split/checkpoint akışını kapsar; fiziksel adalet garantisi yerine geçmez.</p>', backup=True),
    ]
    template = (ROOT / "tools/briefing_template.html").read_text(encoding="utf-8")
    prefix = template.split("const EVIDENCE =", 1)[0]
    suffix = "let index=" + template.split("let index=", 1)[1]
    content = prefix + "const EVIDENCE=" + json.dumps(report, ensure_ascii=False) + ";\nconst esc=s=>String(s).replace(/[&<>\"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','\"':'&quot;',\"'\":'&#39;'}[c]));\nconst slides=" + json.dumps(slides, ensure_ascii=False).replace("</", "<\\/") + ";\n" + suffix
    content = content.replace("ENG401 / Sentetik simülasyon", "ENG401 / EEE PF-SUS verisi")
    out = ROOT / "sunum/PF_SUS_Sunum.html"
    out.write_text(content, encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
