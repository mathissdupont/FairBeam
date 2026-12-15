# FairBeam

**ENG401 • Çok kullanıcılı kablosuz sistemlerde hız ve adalet**

Dört antenli bir baz istasyonuna bağlı on kullanıcıdan her zaman aralığında dördünü seçiyoruz. Hızlı bağlantıları tercih etmek toplam verimi artırabiliyor. Peki bu sırada en zayıf bağlantıya sahip kullanıcı ne kadar hizmet alıyor?

[İnteraktif deney](FairBeam.html) · [Türkçe final raporu](output/pdf/FairBeam_Final_TR.pdf) · [İngilizce sunum](output/pdf/PF_SUS_Presentation_EN.pdf) · [Türkçe konuşma metni](output/pdf/PF_SUS_Turkce_Konusma_Metni.pdf) · [Prova ve soru-cevap](output/pdf/PF_SUS_Presentation_Notes_TR.pdf)

## İlk bakış

Projeyi indirdikten sonra **FairBeam.html** dosyasını tarayıcıda açın. Kurulum ve internet gerekmez. Kanal koşulunu ve slotu değiştirerek altı yöntemin aynı anda kimleri seçtiğini görebilirsiniz. PDF raporunda ilk slot örneği, üç testin özeti ve süreler yer alır.

1. **Kanal simülasyonu.** Elektrik ve elektronik ekibinin [MATLAB kodu](sunum/sources/dataset_generation.m) mesafe, gölgeleme ve sönümlemeyi modeller. H matrisinin her satırı bir kullanıcının dört antenle olan bağlantısını temsil eder. PF-SUS algoritması kanal uyumunu ve geçmişte alınan hizmeti dikkate alarak örnek seçimler üretir.
2. **Öğrenme.** [PyTorch modeli](src/pf_sus.py) bu örneklerden kullanıcı puanları öğrenir. Yalın MLP en yüksek dört puanı seçer. Hibrit yöntemde en yüksek altı puanı alıp bu altı adaydan oluşan 15 dörtlüyü fiziksel hızlarıyla karşılaştırırız.
3. **Karşılaştırma.** [Python deneyi](src/pf_replay.py) kayıtlı kanalları yeniden kurar. Her yönteme aynı kanalı, ZF huzmelemeyi ve water-filling güç kuralını uygular. Modelin kendi seçimleriyle oluşan geçmişi izler ve her slotta 210 olası dörtlüyü de tarar.

## Hangi sonuç daha iyi?

m = 1,0 için 1.500 slotun ortalaması aşağıdadır. Hız birimi bit/s/Hz. Jain indeksi 1’e yaklaştıkça kullanıcıların ortalama hızları birbirine yaklaşır.

| Yöntem | Toplam hız | Jain | En düşük kullanıcı hızı |
| --- | ---: | ---: | ---: |
| Sırayla seçim | 8,137 | 0,574 | 0,064 |
| Saf SUS | 16,154 | 0,400 | 0,019 |
| PF-SUS referansı | 11,346 | 0,683 | 0,206 |
| MLP, kayıtlı geçmiş | 8,524 | 0,566 | 0,063 |
| MLP, kendi geçmişi | 8,074 | 0,602 | 0,067 |
| **Hibrit MLP** | **11,598** | **0,661** | **0,182** |
| Tam PF taraması | 12,833 | 0,693 | 0,254 |
| En yüksek toplam hız | 17,834 | 0,397 | 0,009 |

**Hız hedefi** için 210 grubun toplam hızlarını karşılaştırıyoruz. **Oransal adalet (PF) hedefi** için grubun her üyesinin hızını kendi geçmiş hızına bölüyor ve bu oranları topluyoruz. İki tarama da sabit güç dağıtım kuralı altında, tek bir karar anında kendi hedefini en büyük yapan grubu bulur. Uzun vadede en yüksek Jain indeksini garanti etmez. PF-SUS, öğrenme etiketlerini üreten sezgisel yöntemdir.

Üç testte hibrit yöntem kendi geçmişiyle çalışan MLP’ye göre toplam hızı %43,6–44,7 artırdı. Jain indeksi de yükseldi. PF-SUS ile kıyaslandığında hibrit yöntemin toplam hızı daha yüksek, Jain indeksi biraz daha düşük kaldı. 15 gruba inmek bu CPU’da süre avantajı sağlamadı. Tam PF taraması, karşılaştırılan yöntemler arasında her üç koşulda da en yüksek Jain indeksini verdi.

[Sayısal sonuçlar ve kullanıcı başına hızlar](results/replay.json) · [Slot sırasındaki seçimler](results/)

## Sunum için kısa rota

İngilizce sunumda 28 ana slayt ve 11 teknik yedek var. Kısa anlatım için 1, 2, 5, 8, 9, 11, 14, 19, 21, 23, 24, 25, 26 ve 28. slaytları kullanabilirsiniz. **24–26. slaytlarda** hibrit yöntemi, süreyi ve iki optimizasyon hedefini anlatın. Ardından FairBeam.html içinde aynı slotta farklı yöntemlerin seçimlerini gösterin. [Tarayıcı sunumunda](sunum/PF_SUS_Sunum.html) ok tuşlarıyla ilerleyebilir, N ile notları açabilirsiniz.

## Yeniden çalıştırma

Windows’ta Python 3.12 ile önce **Kurulum.cmd**, sonra **PF_SUS Paneli Ac.cmd** dosyasını açın. Hazır tahminler doğrudan yüklenir. **Kapalı çevrim ve optimum** düğmesi hesapları tekrar yapar. WinError 126 oluşursa [Microsoft Visual C++ x64 çalışma zamanı](https://aka.ms/vs/17/release/vc_redist.x64.exe) gerekir.

PowerShell üzerinden çalıştırmak için proje kökünde şu komutları kullanın.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py replay
.\.venv\Scripts\python.exe main.py gui --pf
.\.venv\Scripts\python.exe -m pytest -q
```

Linux veya macOS üzerinde sanal ortamın Python yolu `.venv/bin/python` olur. GUI testleri Tk ve bir ekran oturumu gerektirir. Komut satırı karşılaştırması MATLAB gerektirmez.

Hazır modeli koruyarak yeniden eğitmek ve değerlendirmek için ayrı klasörler kullanın.

```powershell
.\.venv\Scripts\python.exe main.py pf-sus --input-dir outputs/pf_sus/inputs --out outputs/yeni
.\.venv\Scripts\python.exe main.py replay --bundle outputs/yeni --out outputs/yeni/replay
```

- `outputs/pf_sus/` kayıtlı deneyin dört CSV dosyasını, modeli, ölçekleyiciyi, eğitim kaydını ve MATLAB için üç tahmin dosyasını içerir. `teslim/ml_pred_*.csv` dosyalarında 1.500 satır ve dört farklı 1 tabanlı kullanıcı indeksi vardır. Başlık yoktur. MATLAB tarafında tekrar 1 eklemeyin.
- `results/` sunumda kullanılan karşılaştırmadır. `main.py replay` varsayılan olarak `outputs/replay/` altına yazar. Her senaryo için `ml_closed`, `hybrid`, `max_pf` ve `max_rate` seçimlerini aynı satır düzeninde üretir. JSON içinde spektral verim, Jain, kullanıcı hızları ve karar süreleri bulunur. Yeniden ölçülen süreler değişebilir.
- Windows’ta yayın dosyalarını üretmek için `requirements-presentation.txt` bağımlılıklarını kurun. Sırayla `python tools/build_report.py`, `python tools/build_pf_pdf.py`, `python tools/build_pf_briefing_en.py` ve `python tools/check_pf_pdf.py` çalıştırın. Rapor PDF’si Chrome veya Edge, sunum üretimi Windows yazı tiplerini kullanır. Betikler kayıtlı final deneyini okur.
- İlk 8 kullanıcılı prototipin [ayrı kılavuzu](docs/prototip.md) bulunur. Prototipin isteğe bağlı verilerini kullanmak için önce simülasyon komutunu çalıştırın.

## Deneyin kapsamı

Girdiler MATLAB sütun sırasıyla 40 gerçek ve 40 sanal kanal bileşeni, 10 norm ve 10 geçmiş hız değeridir. Son 10 sütun PF-SUS referans maskesidir. İlk 4.800 satır eğitim, son 1.200 satır doğrulama içindir. Normalizasyon yalnız eğitim satırlarından öğrenilir. [Model ayarları](configs/pf_sus.json) ve [eğitim kaydı](outputs/pf_sus/model/training.json) deneyle birlikte saklanır.

Kayıtlı geçmiş testinde MLP her slotta referans geçmişini görür. Kapalı çevrimde ilk durum ortak alınır ve her yöntem kendi gerçekleşen hızlarıyla geçmişini günceller. Kod, 4.500 PF-SUS etiketini ve 4.497 hız geçişini kontrol eder. MATLAB kaynakları fiziksel modelin temelidir. Final sonuçları Python ile hesaplanmıştır. Özgün MATLAB değerlendirmesindeki toplu tahmin süresinden çevrimiçi hızlanma oranı çıkarılmamalıdır.

Testler aynı kullanıcı yerleşimi, gölgeleme ve 10 dB SNR altında m = 1,0 / 0,7 / 2,0 koşullarını kapsar. Hibrit yöntem mevcut sonuçlar görüldükten sonra geliştirildi. Yeni kanal örnekleri ve farklı yerleşimler üzerinde bağımsız doğrulama gerekir. Bu sayılar simülasyon sonuçlarıdır.
