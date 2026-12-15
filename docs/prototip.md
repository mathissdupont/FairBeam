# İlk prototip ve isteğe bağlı simülatör

Bu kılavuz 8 adaylı ilk sürümü anlatır. [Final sürümüne dönün](../README.md). Komutları proje kökünde çalıştırın.

EEE verisini kod yazmadan giren Türkçe masaüstü paneli ve modüler Python/PyTorch altyapısı. EEE sonuçlarının forma/dosyaya girildiği ana akışa ek olarak **isteğe bağlı Rayleigh/ZF referans simülatörü** vardır. Simülatörün verisi ve sonuçları `synthetic_simulation` olarak işaretlenir; EEE'nin gerçek sistem hesabı ve ölçümleri ayrı tutulur.

## Hazır veri seti ve görsel panel

Önce aşağıdaki yeniden üretim komutuyla `outputs/simulation` klasörünü oluşturun. Ardından `Simulasyonu Ac.cmd` dosyasına çift tıklayın. Hazır 10.000 örnekli Rayleigh/ZF veri seti, eğitilmiş model ve görsel analiz sekmesi birlikte açılır. Standart panelde “Hazır simülasyonu aç” düğmesi de aynı işlemi yapar.

- **Senaryo:** H kanal gücü haritası, kullanıcı başına kanal gücü, referans/ML seçimleri, ML skorları ve normalize kanal benzerliği. Oklarla veya örnek numarasıyla senaryolar arasında gezilir. “ML seçimini göster” mevcut modelin gerçek tahminini getirir.
- **Veri seti:** SNR dağılımı, referans kullanıcı seçim sayıları, grup bazlı ayrım ve kanal gücü dağılımı.
- **Eğitim:** Training/validation kayıpları ve validation exact accuracy.
- **Karşılaştırma:** Aynı test senaryolarındaki altı yöntemin Sum Rate, süre, optimality gap ve ML doğruluğu.
- **SNR analizi:** Sum Rate ve optimality gap eğrileri. Eksik veriler çizilmez.

Her görünüm “Grafiği PNG kaydet” ile dışa aktarılabilir. `outputs/simulation/visuals/` klasöründe ayrıca beş hazır görsel bulunur. “Veri oluştur ve eğit” ile grup sayısı ve SNR listesini girerek yeni bir klasörde simülasyon oluşturabilirsiniz. M/K/S için önce Kanal verileri sekmesindeki parametreleri uygulayın. Bu işlem arka planda veri üretir, modeli eğitir, ortak test kümesinde altı yöntemi değerlendirir ve görselleri hazırlar.

Hazır dosyalar:

| Yol | İçerik |
| --- | --- |
| `outputs/simulation/data/wireless_simulation.csv` | 10.000 örneğin okunabilir kanal verisi ve referans etiketleri |
| `outputs/simulation/data/wireless_simulation.npz` | Aynı veri setinin sıkıştırılmış sürümü |
| `outputs/simulation/data/metadata.json` | Seed, boyutlar, SNR, varsayımlar, model sürümü, kaynaklar ve parmak izi |
| `outputs/simulation/model/model.pt` | Hazır MLP ve training/validation/test kimlikleri |
| `outputs/simulation/evaluation/simulation_results.csv` | Aynı test kümesindeki altı algoritmanın hesaplanan sonuçları |
| `outputs/simulation/evaluation/metrics.json` | Genel ve SNR bazında test metrikleri |
| `outputs/simulation/summary.json` | Kısa sonuç özeti |

## Simülasyon modeli ve EEE doğrulaması

Varsayılan üretim: **M=4, K=8, S=3; 2.000 bağımsız kanal grubu × SNR=[0,5,10,15,20] dB = 10.000 örnek; seed=42.** 1.400 grup/7.000 örnek training, 300 grup/1.500 örnek validation, 300 grup/1.500 örnek test. Aynı H'nin tüm SNR türevleri aynı gruptadır.

`src/simulation.py` tek hücreli, düz sönümlemeli, bağımsız `CN(0,1)` katsayılı Rayleigh kanallar üretir. Kullanıcı başına tek alıcı anten, kusursuz CSI, birim AWGN varyansı ve Gaussian sinyalleme varsayılır. Yol kaybı, gölgelenme, uzaysal korelasyon, CSI hatası, hücreler arası girişim, modülasyon/kodlama kayıpları modellenmez. AWGN örnekleri üretilmez; teorik Sum Rate hesabında gürültü varyansı kullanılır.

Seçilen kullanıcıların `G = H[selected_users, :]` kanalı için:

```text
W = Gᴴ (G Gᴴ)⁻¹
w_i = W[:, i] / ||W[:, i]||
rho = 10^(snr_db/10) = toplam iletim gücü / gürültü varyansı
P_i = rho / S
SINR_i = (rho/S) / [(G Gᴴ)⁻¹]ᵢᵢ
Sum Rate = Σ log2(1 + SINR_i)  [bit/s/Hz]
```

Burada **her ZF sütunu ayrı birim norma getirilir ve her kullanıcıya eşit iletim gücü verilir**. Ortak skalerle normalize edilen ZF veya water-filling ile aynı güç dağıtımı değildir. Rank kaybı / kötü koşullu Gram matrisi (`min_eigenvalue <= 1e-10 * max_eigenvalue`) olan kullanıcı grupları uygulanamaz kabul edilerek 0 rate alır.

Her örneğin referans etiketi, `C(8,3)=56` kullanıcı grubunun **bu ZF + eşit güç modeli altında** taranmasıyla hesaplanır. Bu, tüm olası haberleşme stratejileri arasında kapasite optimumu anlamına gelmez. Referans Sum Rate rastgele doldurulmaz.

Referans ZF ifadesi için [Nguyen & Le-Ngoc, Bölüm 3.1](https://link.springer.com/article/10.1186/1687-6180-2014-85); kullanıcı seçimi ve Gram-Schmidt/SUS yaklaşımı için [Castañeda ve ark.](https://pmc.ncbi.nlm.nih.gov/articles/PMC3915497/) kullanılmıştır. Bu projedeki SUS, alpha=0.4 eşikli açık bir varyanttır; eşik nedeniyle aday kalmazsa tam S kullanıcıya ulaşmak için filtre gevşetilir. Kaynak makalelerin deneylerini birebir tekrar ettiği iddia edilmez.

Karşılaştırılan yöntemler: Random Selection, Strongest Channel First, rate tabanlı artımlı Greedy Selection, belirtilen SUS varyantı, Exhaustive Search, MLP. Baseline seçim süreleri aynı makinede, kanal bağımlı işler yeniden hesaplanarak ölçülür. Son seçimin Sum Rate değerlendirmesi seçim zamanlayıcısı dışındadır; Greedy/Exhaustive içindeki karar amaçlı rate hesapları süreye dahildir. Tek ölçümlü prototip benchmark gürültülü olabilir.

**EEE ekibi öncelikle SNR tanımını, kanal yönünü/ölçeğini, ZF normalizasyonunu, eşit güç varsayımını ve rank politikasını doğrulamalı.** Gerçek EEE verilerinin değerlendirmesinde simülatör otomatik kullanılmaz. `evaluate_sum_rate` entegrasyonu ve manuel CSV/form yolu korunur.

Yeniden üretim:

```powershell
.\.venv\Scripts\python.exe main.py --config configs/simulation.json simulate --groups 2000 --snr 0 5 10 15 20 --out outputs/simulation
.\.venv\Scripts\python.exe main.py gui --bundle outputs/simulation
```

`configs/simulation.json`, ham H/SNR girdilerine kullanıcı güçlerini ve normalize kanal korelasyonlarını ekler (`feature_set=channel`, varsayılan boyutlarda **101 girdi**). MLP yine 64→32 gizli katmanlı basit modeldir. `feature_set=raw` eski 65 girdili modeli korur. Raporlanan başarı bağımsız test gruplarına aittir; modelin referans algoritmadan daha iyi olduğu varsayılmaz.

Fiziksel hesap gerektirmeyen ek bir öğrenilebilir sayısal demo da `main.py demo --out outputs/demo` ile üretilebilir. Bu ayrı `synthetic_demo` kaynağına sahiptir; etiketleri açık bir örnek öğretmen kuralından gelir ve Sum Rate içermez. Üretim tipi görsel panelde seçilebilir. Eski `software_fixture`, yalnız yazılım testi için korunur.

## EEE için kullanım

**`Paneli Ac.cmd` dosyasına çift tıklayın.** Başka bir bilgisayarda önce Python 3.12 kurup `Kurulum.cmd` dosyasını bir kez çalıştırın. Panel Tkinter kullanır; tarayıcı veya sunucu gerekmez.

1. **Kanal verileri:** M, K, S ve varsayılan SNR değerlerini ayarlayıp “Parametreleri uygula”ya basın. Başlangıç: M=4, K=8, S=3, SNR=10 dB. Parametre alanını değiştirmek tek başına sistemi değiştirmez.
2. Senaryo kimliği ve temel kanal/grup kimliği girin. Aynı temel kanalın farklı SNR veya benzeri türevleri **aynı grup kimliğine**, farklı senaryo kimliklerine sahip olmalı. Farklı fiziksel deneyler/gruplar için bağımsız kimlikler kullanın.
3. H matrisinin gerçek ve sanal bileşenlerini tablolara yazın. Excel/MATLAB'dan kopyalanan sekmeyle ayrılmış sayısal tablolar **Ctrl+V** ile yapıştırılabilir: soldaki M sütun gerçek, sağdaki M sütun sanal. Ayrı K×M tabloları ilgili ilk hücreye yapıştırabilirsiniz. Sayılarda ondalık nokta kullanın.
4. Eğitim için referans kullanıcıları örneğin **1, 3, 6** olarak girin; varsa referans Sum Rate ve yöntemi ekleyin. “Senaryoyu ekle / güncelle” ardından “Veri setini kaydet”e basın. Listeden çift tıklamak mevcut örneği düzenler. Etiketsiz tahmin verileri ayrı bir dosyada tutulur.
5. Toplu veri için “Boş CSV şablonu al”, “CSV / NPZ yükle” seçeneklerini kullanın. Şablon yalnız başlık içerir; örnek fiziksel değer uydurmaz. Tek tek veri girişi küçük kontroller içindir; eğitim için toplu veri önerilir.
6. **Eğitim ve ML seçimi:** En az 7 bağımsız grup yükleyin (anlamlı öğrenme için çok daha fazla veri gerekir), “Modeli eğit”e basın ve kayıt klasörü seçin. Eğitim arka planda çalışır. Önceden eğitilmiş `model.pt` dosyası da seçilebilir.
7. “Test seçimlerini EEE’ye aktar” ile bir klasör seçin. `test_channels.csv`, `predictions.json` ve `eee_results.csv` oluşur. **MLP satırlarındaki kullanıcıları değiştirmeden**, EEE fiziksel hesabında bu grupların Sum Rate değerini hesaplayın.
8. **EEE sonuçları:** Aynı eğitim verisi ve model açıkken “Test senaryolarını getir”e basın; senaryo ve algoritma seçerek sonuçları doğrudan girin. MLP kullanıcıları sabitlenir. Geleneksel yöntemler için seçilen kullanıcıları da girin. “Bu sonucu dosyaya kaydet” mevcut senaryo/yöntem satırını günceller. Alternatif olarak `eee_results.csv` dosyasını doldurup seçin.
9. “Karşılaştır ve grafikleri oluştur” ile `outputs/evaluation/` altında JSON/CSV ölçümlerini ve beş PNG grafiğini oluşturun. Eksik ölçümler “veri bekleniyor” olarak kalır. “Çıktı klasörünü aç” ile erişin.

EEE'nin Python kodu yazması gerekmez. **Fiziksel hesap sonucunu EEE'nin mevcut simülasyonundan, MATLAB çalışmasından veya başka bir hesap aracından sağlaması gerekir.** Sadece H ve referans seçimler geldiyse model eğitilir/tahmin yapar; gerçek ML Sum Rate sonucu beklemede kalır.

## CENG kurulumu ve komutlar

Python 3.11+ desteklenir; Windows kurulum betiği Python 3.12 kullanır. Bu projede doğrulanan ortam Python 3.12'dir.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py gui
.\.venv\Scripts\python.exe main.py template --out data/raw/eee_template.csv
.\.venv\Scripts\python.exe main.py prepare data/raw/eee_data.csv
.\.venv\Scripts\python.exe main.py train data/processed/prepared.npz
.\.venv\Scripts\python.exe main.py export-eee data/processed/prepared.npz
.\.venv\Scripts\python.exe main.py evaluate data/processed/prepared.npz --results outputs/export-eee/eee_results.csv
.\.venv\Scripts\python.exe main.py predict data/raw/new_channels.csv
.\.venv\Scripts\python.exe -m pytest -q
```

`--config configs/experiment.json` seçeneği **alt komuttan önce** gelir. M/K/S değiştiğinde yeni model gerekir. SNR senaryo bazında değişebilir. Her deney için `train --out outputs/models/deney_adi` kullanın; CLI açıkça belirtilen çıktı dosyalarını yeniler. Panel veri/model değişikliklerinde gerekli onayı gösterir.

## Veri sözleşmesi

Bir dosyada M/K/S sabittir; N senaryo bulunur. H boyutu `[N, K, M]`; satırlar kullanıcı, sütunlar baz istasyonu antenidir. Veriler sonlu olmalı. M/K/S tam sayı, `1 <= S <= min(M,K)` olmalı. Her örnek için benzersiz `sample_id`, boş olmayan `group_id`, `snr_db` gerekir. Aynı H'yi farklı grup kimliğiyle vermek reddedilir; tam eşit olmayan türevleri doğru gruplamak veri sağlayıcısının sorumluluğudur.

**CSV:** UTF-8, virgülle ayrılmış sütunlar; ondalık nokta. Panelin ürettiği şablonu kullanın:

| Alan | Anlam |
| --- | --- |
| sample_id, group_id | Senaryo ve ortak temel kanal kimliği |
| M, K, S, snr_db | Sistem boyutları ve senaryonun SNR değeri |
| selected_users | `1;3;6` gibi **1 tabanlı**, S farklı kullanıcı; eğitimde zorunlu |
| reference_sum_rate | bit/s/Hz; yoksa boş |
| reference_algorithm | Örn. `Greedy Selection`, `Exhaustive Search`; yoksa `unspecified` |
| provenance | `eee`, `synthetic_simulation`, `synthetic_demo` veya `software_fixture`; eksikse `eee` |
| h_re_u1_a1 … h_re_uK_aM | Gerçek kanal bileşenleri |
| h_im_u1_a1 … h_im_uK_aM | Sanal kanal bileşenleri |

Bir CSV'nin tüm satırları etiketli veya tümü etiketsiz olmalı. `selected_mask` CSV'de kullanıcı listesinden hesaplanır. Eksik katsayı, yinelenen kimlik, yanlış boyut/indeks/maske, NaN/sonsuz değerler reddedilir.

**NPZ:** `allow_pickle=False` ile okunur; object dizileri desteklenmez. Alanlar: kompleks `H [N,K,M]`, sayısal `snr_db [N]`, metin `sample_id [N]`, metin `group_id [N]`, skaler `M/K/S`; isteğe bağlı `selected_mask [N,K]`, `selected_users [N,S]`, `reference_sum_rate [N]`, metin `reference_algorithm [N]`, skaler metin `provenance`. NPZ `selected_users` ve Python/JSON arayüzleri **0 tabanlıdır**; JSON `index_base=0` belirtir. NPZ'de maske veya kullanıcı listesi etiket olarak kabul edilir; ikisi verilirse birebir uyuşmalı. Eksik Sum Rate NPZ'de `NaN`, CSV'de boş hücredir.

## EEE fiziksel değerlendirme arayüzü

`src/integration.py` şu imzayı tanımlar:

```python
evaluate_sum_rate(H, selected_users, snr_db, config) -> float
```

H `[K,M]`, kullanıcılar 0 tabanlı, çıktı sonlu ve negatif olmayan bit/s/Hz değeridir. Varsayılan implementasyon `NotImplementedError` üretir. CENG ileride `src.evaluation.evaluate(..., evaluator=eee_function)` ile EEE fonksiyonunu bağlayabilir. Fonksiyon hazır olana kadar dosya/form yolu tam olarak çalışır.

EEE sonuç CSV'sinin alanları: `sample_id,scenario_hash,algorithm,selected_users,sum_rate,selection_time_ms,machine_id`. Panel/`export-eee` bu şablonu üretir. Algoritmalar: Random Selection, Strongest Channel First, Greedy Selection, SUS, Exhaustive Search, MLP User Selection. Gerçek EEE akışında geleneksel yöntemlerin dış sonuçları okunur; isteğe bağlı simülatör kendi etiketli verisi üzerinde bu yöntemleri hesaplayabilir. Boş şablon satırları beklemede kalır; girilen sonuçlarda tam S kullanıcı gerekir.

`scenario_hash`, H/SNR/M/K/S eşleşmesini denetler; MLP için kullanıcı listesi de mevcut model tahminiyle eşleşmelidir. Eski fiziksel hesap farklı bir seçime bağlanamaz. Her algoritmanın ortalaması **aynı test senaryolarının tümü** için sonuç gelince yayınlanır; kısmi sonuçların kapsamı `rate_samples` ile belirtilir.

## Model ve deney kuralları

- Girdi: H gerçek bileşenleri, H sanal bileşenleri, SNR; toplam **2×K×M+1** özellik (başlangıçta 65). Etiket/Sum Rate özelliklere alınmaz.
- MLP: 64 → 32 ReLU gizli katmanları, K logit, BCEWithLogitsLoss. Görüntülenen K skor sigmoid ile 0–1 aralığındadır; seçim logit sıralamasında tam S kullanıcıdır. Eşit skorlarda küçük indeks önce gelir. Skorlar kalibre edilmiş olasılık iddiası taşımaz.
- Bağımsız gruplar yaklaşık %70 eğitim, %15 validation, %15 test oranında ayrılır. Küçük/veri büyüklükleri eşit olmayan gruplarda örnek oranları farklı olabilir. `training.json` gerçek grup/örnek sayılarını kaydeder.
- Normalizasyon yalnız eğitim örneklerine uydurulur. Seed, deterministik PyTorch, early stopping ve en iyi validation checkpoint kullanılır. `model.pt` normalizasyonu ve test kimliklerini içerir.
- Eğitim klasörüne `training_data.npz` kopyası da kaydedilir; paneldeki kaydedilmemiş girişlerle eğitilmiş bir modelin verisi böylece yeniden açılabilir. `evaluate` / `export-eee` eğitim veri dosyasını (veya bu kopyayı) bekler ve kayıtlı test ayrımını seçer. Parmak izi, aynı kanal/etiket senaryolarını doğrular. `predict` bağımsız yeni veriler içindir; otomatik olarak test başarısı iddiasında bulunmaz.
- Exact Selection Accuracy: referans kullanıcı kümesiyle birebir eşleşme oranı. Referans optimum değilse bu metrik optimuma ulaşma oranı değildir.
- Optimality Gap: yalnız **EEE'nin açıkça Exhaustive Search olarak bildirdiği**, pozitif optimum Sum Rate mevcutsa `(optimum - rate) / optimum × 100`. Optimum sıfırsa yüzdesel fark tanımsız kalır. Herhangi bir yöntem bildirilen optimumu aşarsa veri tutarlılığı hatası verilir.
- Süre: CPU'da ısınma sonrası tek örnek; özellik çıkarımı + normalizasyon + MLP inference + top-S. Eğitim ve fiziksel Sum Rate hesabı hariçtir. CPU thread sayısı config'te belirtilir. Tekrarlı istatistiksel benchmark henüz yoktur; ilk prototip süreleri gürültülü olabilir.
- Baseline süreleri ancak aynı makine/ortam/ölçüm kapsamı için aynı `machine_id` sağlanırsa karşılaştırmaya girer. ML ölçüm kimliği dışa aktarılan sonuçlarda ve panelde görünür. Farklı makineden gelen süreler grafikte beklemede kalır. Kimliği eşitlemek için farklı bilgisayarların adını değiştirmeyin; ölçümleri aynı ortamda tekrar alın.

## Yazılım testi / fixture

```powershell
.\.venv\Scripts\python.exe main.py fixture
.\.venv\Scripts\python.exe main.py train data/raw/software_fixture.npz --out outputs/models/software_fixture
.\.venv\Scripts\python.exe main.py evaluate data/raw/software_fixture.npz --model outputs/models/software_fixture/model.pt --out outputs/software_fixture
```

Fixture keyfi sayısal kanal girdileri ve keyfi seçim etiketleridir; **kablosuz simülasyon, fiziksel referans veya bilimsel deney sonucu değildir**. Sum Rate üretilmez. `software_fixture` kaynağı dosya/model/raporlarda korunur ve grafikler etiketlenir. Testler kapsamındaki sabit oran değerleri de yalnız doğrulama amaçlıdır.

## Yapı ve mevcut kapsam

`src/config.py`: ayarlar; `data.py`: CSV/NPZ doğrulama ve grup ayrımı; `features.py`: girdi/normalizasyon; `model.py`: MLP; `training.py`: eğitim/checkpoint/tahmin/süre; `integration.py`: EEE arayüzü; `evaluation.py`: dış sonuçlar ve metrikler; `plots.py`: Matplotlib grafikleri; `gui.py`: Türkçe masaüstü paneli; `main.py`: CLI.

Tamamlananlar: veri girişi/yükleme/doğrulama, özellik çıkarımı, eğitim/validation/test ayrımı, model kaydı/yüklenmesi, tam S kullanıcı seçimi, EEE sonuç formu ve dosya akışı, eksik veri durumu, karşılaştırma grafikleri, etiketli Rayleigh/ZF veri üretimi ve interaktif masaüstü görsel analiz sekmesi. Simülasyon sonuçları hesaplanır; gerçek EEE ölçümü olarak sunulmaz.

EEE'den beklenenler: doğrulanmış H/SNR/grup kimlikleri, referans seçimler ve yöntemin kimliği; karşılaştırma için aynı test senaryolarında geleneksel yöntemlerin seçim/Sum Rate sonuçları; ML'nin dışa aktarılan seçimleri için fiziksel Sum Rate; kıyaslanacaksa ortak ortamda seçim süreleri. Python evaluator isteğe bağlı sonraki entegrasyondur.

Sonraki aşama: EEE ile küçük bir gerçek veri aktarımını uçtan uca doğrulamak, birim/anten/kullanıcı sırasını sabitlemek, yeterli bağımsız kanalla eğitim yapmak ve ortak test kümesinde SNR bazlı deneylere geçmek. Farklı K/M/S deneyleri ayrı config ve model klasörlerinde yürütülür; otomatik deney taraması henüz yoktur.
