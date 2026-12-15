"""Plain English slide copy with separate Turkish rehearsal explanations."""
from __future__ import annotations


def short_presentation_content(report: dict) -> list[dict]:
    slides = [
        dict(title="Fairness-Aware\nUser Selection", kind="cover", subtitle="FairBeam | Learning and evaluating PF-SUS decisions",
             english="Our project selects four users from ten candidates. We use channel information and each user's past average throughput. The reference selections come from a PF-SUS scheduling policy. We train a small neural network to learn those selections, then return its predictions for evaluation in the physical simulator.",
             turkish="Bu projenin yaptığı şey, on aday kullanıcı arasından dört kişi seçmek. Model veri göndermiyor; kime hizmet verileceğini seçiyor. Referans seçimleri hazır veri setinden alıyoruz. Bu aşamadaki çalışma, bu seçimleri öğrenip yeniden üretebilen bir model kurmak.",
             remember="Temel cümle: On kullanıcıdan dördünü seçiyoruz. Model, referans politikanın kararlarını öğreniyor."),
        dict(title="User selection problem", kind="problem",
             statements=["The system has 10 candidate users and 4 transmit antennas.",
                         "We select 4 users in each scheduling slot.",
                         "The simulator uses path loss, shadowing and Nakagami-m fading."],
             english="The system has four transmit antennas and ten candidate users. In each scheduling slot, we select four users. A slot is one scheduling interval. Selecting users only from current channel quality may repeatedly favor the same users. Our reference policy also considers past service.",
             turkish="Anten sayısı dört, aday kullanıcı sayısı on. Her karar anında dört kullanıcı seçiliyor. Slot, karar verilen kısa zaman aralığı. Sağlanan kodda mesafeler 30-150 m, yol kaybı üssü 3 ve gölgeleme standart sapması 4 dB. Kullanıcıların büyük ölçekli kazançları tüm senaryolarda aynı kalıyor; küçük ölçekli kanal her slotta değişiyor. Bu nedenle farklı kullanıcı konumlarına genelleme henüz gösterilmiş sayılmaz.",
             remember="M anten sayısı, K aday sayısı, S seçilecek kişi sayısıdır. Burada M=4, K=10, S=4."),
        dict(title="Why include past service?", kind="fairness",
             statements=[("Channel information", "Describes the wireless link at the current slot."),
                         ("Past average throughput", "Summarizes how much service each user has received."),
                         ("PF-SUS reference", "Provides the user groups that the model learns to select.")],
             english="Channel information tells us about the link now. Past average throughput tells us how much service a user has received over time. Proportional-fair scheduling uses both current opportunities and past throughput. The supplied PF-SUS policy provides our reference groups. Learning these groups does not by itself prove that the learned policy is fair over time.",
             turkish="H kanalın mevcut durumunu, T_avg kullanıcının geçmiş ortalama hızını anlatır. Sağlanan kodda PF puanı r_est/T_avg'dir: aynı tahmini anlık hıza karşılık geçmiş hızı düşük olanın önceliği artar. SUS, seçilmiş kanallara yeterince farklı yönlerde kalan adayları gözetir. Eşik alpha=0,50. Geçmiş hız her slotta 0,98 eski ortalama + 0,02 gerçekleşen hız olarak güncellenir. Bu nedenle yalnız kimin daha çok seçildiğine bakmak adaleti anlatmaz.",
             remember="Adalet, kullanıcıları her zaman eşit sayıda seçmek demek değildir. Kullanıcı başına elde edilen hizmet de önemlidir."),
        dict(title="Dataset and evaluation", kind="dataset",
             english="The training file contains six thousand rows. We use the first four thousand eight hundred for training and the last one thousand two hundred for validation. We have three separate test files, each with fifteen hundred rows. The test order is m one, m zero point seven, and m two. We preserve the row order within every test file.",
             turkish="Eğitim için verilen 6.000 satırı 4.800 eğitim ve 1.200 doğrulama örneği olarak ayırdık. Doğrulama en iyi modeli seçmek içindir; test dosyaları bu seçime katılmadı. Kaynak kod her senaryoda 100 ısınma slotundan sonra kayıt yapıyor. T_avg değeri slot kararından önce CSV'ye yazılıyor, ardından gerçekleşen PF hızıyla güncelleniyor. Böylece girdide o slotun gelecekteki sonucu yer almıyor. Kanal satırı sırası korunmalıdır.",
             remember="Test sırası m1, m07, m2. Dosya içindeki satırların yerini değiştirmiyoruz. m, verilen kanal test koşulunun parametresidir."),
        dict(title="Model inputs and reference labels", kind="features",
             english="Each row has one hundred input features. These include the real and imaginary channel components, ten channel norms, and ten past average throughput values. The target is a binary vector for ten users. A one means that the reference policy selected that user. Every row has exactly four ones.",
             turkish="Bir satır tek bir karar anını temsil eder. İlk 100 sayı modelin girdisidir. Son 10 sayı ise cevaptır: kullanıcı seçildiyse 1, seçilmediyse 0. Örneğin 1,0,0,1,0,0,1,0,0,1 maskesi 1,4,7 ve 10 numaralı kullanıcıların seçildiğini gösterir. Bu örnek eğitim dosyasının ilk satırından alınmıştır.",
             remember="Sanal bileşen, kompleks sayının matematiksel parçasıdır. Sahte veri anlamına gelmez. Norm, kanal büyüklüğünü özetler."),
        dict(title="How the MLP selects users", kind="model",
             english="We use a multilayer perceptron, or MLP. It has one hundred inputs, two hidden layers with one hundred twenty-eight and sixty-four neurons, and ten output scores. We train it using reference selection labels. At prediction time, we take the four highest scores. This guarantees four distinct selected users in every row.",
             turkish="MLP, sayısal girdilerden çıktılar öğrenen bir yapay sinir ağıdır. Denetimli öğrenme ise doğru kabul ettiğimiz cevapları da göstererek eğitim yapmamızdır. Bu projede cevaplar PF-SUS seçimleridir. Model on kullanıcıya on puan verir. Puanı en yüksek dört kişiyi seçeriz. 0,5 eşiği kullansaydık seçilen kişi sayısı değişebilirdi.",
             remember="MLP modelin adıdır; denetimli öğrenme eğitim biçimidir. Top-4, en yüksek dört skorun seçilmesidir."),
        dict(title="Training and model selection", kind="loss",
             english=f"We monitor training loss and validation loss. Loss measures the disagreement between the model scores and the reference labels. The lowest validation loss occurs at epoch {report['best_epoch']}. We keep that model. Training stops after epoch {report['epochs_run']} because validation loss no longer improves. The later rise in validation loss shows that more training alone does not solve the problem.",
             turkish="Eğitim hatası modelin çalıştığı örneklerdeki uyumunu, doğrulama hatası ise ayrı tutulan örneklerdeki uyumunu gösterir. Epoch, eğitim verisinden bir tam geçiştir. En iyi doğrulama sonucu 7. turda geldi. Sonraki 20 turda iyileşme olmayınca 27. turda durduk. Son modeli değil, 7. turdaki en iyi modeli sakladık.",
             remember="StandardScaler yalnız 4.800 eğitim satırından öğrenildi. Doğrulama ve testte aynı dönüşüm kullanıldı."),
        dict(title="Test results", kind="results",
             english="We report two measures. Full-set accuracy requires all four selected users to match the reference group. It ranges from six to seven point eight percent. Average overlap counts how many reference users are recovered. It ranges from about sixty-two to sixty-five percent. This means roughly two point five correct reference users out of four. These are imitation results, not fairness scores.",
             turkish="Tam eşleşme, dört kişinin dördünün de doğru olmasını ister. Bir kişi bile farklıysa o satır tam eşleşme sayılmaz. Örtüşme ise kaç kişinin ortak olduğuna bakar. Bu yüzden tam eşleşme yaklaşık %6 iken örtüşme %63 olabilir. Örneğin referans {1,4,7,10}, tahmin {1,4,5,10} ise üç kişi ortaktır: örtüşme %75, tam eşleşme 0'dır. Bu küme örneği yalnız açıklama içindir.",
             remember="%63 örtüşme, %63 adalet demek değildir. Dört seçimden ortalama yaklaşık 2,5'inin referansla aynı olması demektir."),
        dict(title="From predictions to system evaluation", kind="handoff",
             english="We export three prediction files. Each has fifteen hundred rows and four user indices. The indices are one-based, from one to ten. Each row corresponds to the same slot in the original test file. The physical simulator uses these groups to evaluate system performance. We reconstructed the channels in Python and checked every reference selection.",
             turkish="Üç tahmin CSV'si, ilgili testte hangi dört kullanıcının seçildiğini gösterir. Satırları karıştırırsak seçim yanlış kanal üzerinde değerlendirilir. İndeksler zaten 1'den 10'a kadar; tekrar +1 yapılmaz. Kanal matrisini CSV sütunlarından MATLAB sırasıyla kurduk ve 4.500 referans seçiminin tamamını doğruladık.",
             remember="Uzun vadeli testte T_avg, modelin kendi seçimleriyle güncellenmelidir. Hazır referans geçmişinde tahmin yapmak bu testin tamamı değildir."),
        dict(title="What did we learn?", kind="conclusion",
             statements=["The MLP recovers about 2.5 of 4 reference users per slot.",
                         "Scoring 15 shortlisted groups improves rate and fairness over the standalone MLP.",
                         "The hybrid trades some fairness for higher rate relative to PF-SUS."],
             english="The learned shortlist helps recover part of the performance lost by taking the top four scores directly. The hybrid is still slower than PF-SUS on our CPU. We need fresh test layouts to assess generalization.",
             turkish="Hibrit yaklaşım yalın modele göre iki ölçütte de ilerliyor. PF-SUS ile karşılaştırıldığında hız artarken adalet biraz düşüyor. Hesaplama süresi avantajı gözlemedik.",
             remember="Tek bir kazanan yok. Karar, hız ve adalet hedeflerine bağlı."),
        dict(title="Key terms", kind="glossary", backup=True,
             english="This page summarizes the terms used in the presentation.",
             turkish="Bu sayfa sözlü sorular için kısa bir sözlüktür. Ana sunumu bitirdikten sonra gerekirse açılabilir.", remember="Terimlerin tanımını kendi cümlelerinizle açıklamayı deneyin."),
        dict(title="Implementation and timing", kind="timing", backup=True,
             english="The model is implemented in PyTorch. We use a standard scaler fitted only on training data. Prediction time includes the probability calculation and Top-4 selection. We time a batch of fifteen hundred slots and divide the batch time by fifteen hundred. The reported value is the median of thirty-one repetitions after warm-up.",
             turkish="Bu süre, tek bir kullanıcı seçimi için çevrimiçi gecikme ölçümü değildir. 1.500 örnek birlikte işlenip süre 1.500'e bölünür. Normalizasyon, dosya okuma-yazma ve eğitim bu süreye dahil değildir. Karşılaştırma yapılacaksa aynı donanım ve aynı süre kapsamı kullanılmalıdır.",
             remember="100-128-64-10 katmanları, ReLU, %15 dropout, BCEWithLogitsLoss ve AdamW. Ayrıntılar soru gelirse kullanılır."),
        dict(title="Evidence and references", kind="sources", backup=True,
             english="The imitation results come from the supplied CSV files and saved model records. The system comparisons come from three supplied simulator screenshots. Their displayed values are approximate visual readings. Scheduling references explain the general ideas; they do not independently verify this simulator implementation.",
             turkish="Taklit başarısının sayıları modelin kayıtlarından, fiziksel karşılaştırmalar ise sonradan gelen üç simülatör ekran görüntüsünden geliyor. Bu iki kaynağı ayırıyoruz. Akademik kaynaklar genel kavramları açıklıyor; sağlanan uygulamanın doğruluğunu tek başına kanıtlamıyor.",
             remember="Ölçülen sonuçlarla planlanan değerlendirmeleri ayrı tutun."),
    ]
    slides[9:9] = [
        dict(title="Recorded-history results at m = 1", kind="physical",
             english="We replayed the stored channels in Python. With the original history as input, the MLP reaches 8.52 bits per second per hertz. PF-SUS reaches 11.35 and has a higher Jain index. Pure SUS achieves higher rate with less equal service.",
             turkish="Bu grafikteki MLP, her adımda PF-SUS geçmişini alıyor. Kapalı çevrim sonuçları 26. slaytta.",
             remember="Jain, kullanıcıların zaman ortalamalı hızlarından hesaplanır."),
        dict(title="Results across channel conditions", kind="channels",
             english="The supplied results cover three Nakagami-m conditions. The model remains below PF-SUS in all three. Its reported sum rate is around eight point three to eight point five bits per second per hertz. The comparison suggests a similar performance gap across these tests, but it does not show that the model generalizes well in every channel condition.",
             turkish="m=1, m=0,7 ve m=2 testleri farklı sönümleme koşullarını temsil ediyor. Model üçünde de PF-SUS'un altında. Grafik sırasını dosya sırasıyla karıştırmıyoruz: sunumda m1, m07, m2 olarak düzenliyoruz. m=2 için Rician kanalıyla aynı model olduğu iddiasını yapmıyoruz; burada veri setinin Nakagami parametresini söylüyoruz.",
             remember="Kısa yorum: Üç koşulda da benzer fark var. Bu, yüksek genelleme başarısı kanıtı değildir."),
    ]
    slides.insert(6, dict(title="Key implementation steps", kind="code",
        english="These are the three implementation steps that matter most. First, the scaler learns its parameters only from training rows. Second, the loss compares the model scores with the reference selection labels. Third, a Top-4 operation selects exactly four users. We export the selected indices as one-based user numbers for the simulator.",
        turkish="Bu kodların ilkinde fit yalnız eğitim satırlarına uygulanır. İkincisinde kayıp fonksiyonu modelin cevaplarıyla referans etiketleri karşılaştırır; eğitim bu hatayı azaltmaya çalışır. Son satır, skorları büyükten küçüğe sıralayıp ilk dört indeksini alır. Kodun tamamını ezberlemek yerine bu üç satırın neden gerektiğini açıklayın.",
        remember="axis=1 her satırı ayrı işler. [:, :4] her satırdan dört kullanıcı alır. kind='stable' eşit skorlarda sıralamayı tutarlı tutar."))
    next(s for s in slides if s["kind"] == "physical")["turkish"] += " Karşılaştırma kodu bu grafiğin m=1 testine ait olduğunu doğruluyor. Referans ve ML için aynı calc_zfbf_wf fiziksel hesabı kullanılıyor; Jain her ikisinde de kullanıcı başına ortalama hızdan hesaplanıyor."
    next(s for s in slides if s["kind"] == "timing")["turkish"] += " performance_eval.m, ML süresini yeniden ölçmüyor: Python'dan gelen 0.00186047 değerini ml_time_ms alanından okuyor. Bu nedenle grafikteki oran eşdeğer iki gecikme ölçümü olarak yorumlanmamalı."
    return slides


def presentation_content(report: dict) -> list[dict]:
    from pf_detailed_content import detailed_content
    return detailed_content(report, short_presentation_content(report))
