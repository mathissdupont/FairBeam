"""Short, source-traceable excerpts for the existing presentation pages."""
from __future__ import annotations


def add_code_excerpts(slides):
    by_title = {s["title"]: s for s in slides}
    s = by_title["Why Nakagami-m?"]
    s["snippet"] = ["g = gen_gamma_custom(m_val, K, M);", "r = sqrt(g / m_val);"]
    s["snippet_source"] = "sunum/sources/dataset_generation.m"
    s["snippet_caption"] = "The square root of normalized Gamma power gives the Nakagami amplitude."
    s["takeaway"] = ""
    s["row_height"] = 48
    s["turkish"] += " Kodda ilk satır Gamma örneğini üretir. İkinci satır gücü m ile normalize edip genliğe dönüştürür. Burada m'yi değiştirerek farklı sönümleme koşulları kuruyoruz."

    s = by_title["PF-SUS priority and selection"]
    s.update(kind="annotated_code", intro="Current channel geometry and past service jointly determine priority.",
        code_sections=[
            dict(label="1. Project the channel and calculate priority", source="sunum/sources/dataset_generation.m",
                 lines=["g = g - (g * qj') * qj;", "gnorm2 = real(g * g');",
                        "r_est = log2(1 + (P_tot / (M * n_var)) * gnorm2);",
                        "score = r_est / max(T_avg(u), 1e-6);"],
                 caption="Projection favors separable directions. Low past throughput raises the PF score."),
            dict(label="2. Update history after the achieved rates are known", source="sunum/sources/dataset_generation.m",
                 lines=["T_avg = (1 - 1/t_c) * T_avg + (1/t_c) * r_pf;"],
                 caption="At t_c=50, the next state combines 98% old history with 2% current service.")],
        footnote="Selected lines from dataset_generation.m: run_sus and run_scenario.")
    s["english"] += " The first lines remove already selected channel directions. After the rate calculation, the last line updates service history for the next slot."
    s["turkish"] += " Ekrandaki üst blokta projeksiyon, kalan kanal enerjisi ve PF puanı var. Alt blok, gerçekleşen hızlarla geçmişi güncelliyor. Bu iki blok kaynakta farklı fonksiyonlarda; burada karar ile hafızanın bağlantısını göstermek için birlikte yer alıyor."

    s = by_title["Why an MLP?"]
    s.update(kind="annotated_code", intro="A fixed numerical state needs a nonlinear mapping to ten user scores.",
        code_sections=[dict(label="Implemented network construction", source="src/pf_sus.py",
            lines=["widths = [config.input_size, *config.hidden_sizes, config.K]",
                   "layers: list[nn.Module] = []",
                   "for i, (a, b) in enumerate(zip(widths, widths[1:])):",
                   "    layers.append(nn.Linear(a, b))",
                   "    if i < len(widths) - 2:",
                   "        layers.extend([nn.ReLU(), nn.Dropout(config.dropout)])",
                   "self.network = nn.Sequential(*layers)"],
            caption="Configuration: 100-128-64-10. Hidden layers use ReLU and 15% dropout.")],
        footnote="Source: src/pf_sus.py, PFMLP. This is the initial baseline; model-family comparisons remain open.")
    s["turkish"] += " Kodda widths, 100-128-64-10 boyutlarını taşıyor. Döngü yan yana katmanları Linear ile bağlıyor. Son katman dışındakilere ReLU ve dropout ekleniyor. Sequential bu katmanları sırayla çalıştırıyor."
    s["english"] += " The code creates each linear layer from the saved widths and adds activation and dropout only to the hidden layers."

    s = by_title["Top-4 selection example"]
    s["snippet"] = ['return np.argsort(-values, axis=1, kind="stable")[:, :4]']
    s["snippet_source"] = "src/pf_sus.py"
    s["snippet_caption"] = "Rank each row by score and return exactly four distinct user indices."
    s["takeaway"] = ""
    s["row_height"] = 40

    s = by_title["Key implementation steps"]
    s.update(kind="annotated_code", code_sections=[
        dict(label="1. Learn scaling parameters from training rows", source="src/pf_sus.py",
             lines=["scaler = StandardScaler().fit(table.X[train_ids])"],
             caption="Validation and test inputs use the same fitted transformation."),
        dict(label="2. Calculate the loss and update model weights", source="src/pf_sus.py",
             lines=["criterion = nn.BCEWithLogitsLoss()", "loss = criterion(model(bx), by)",
                    "loss.backward()", "optimizer.step()"],
             caption="Training reduces disagreement between predicted scores and reference labels."),
        dict(label="3. Enforce the four-user selection constraint", source="src/pf_sus.py",
             lines=['return np.argsort(-values, axis=1, kind="stable")[:, :4]'],
             caption="Sort scores in descending order, then keep the first four indices.")],
        footnote="Selected lines from src/pf_sus.py: train_pf and top4. Complete loops remain in the source.")
    s["turkish"] += " loss.backward hata değişiminin ağırlıklara etkisini hesaplar, optimizer.step ağırlıkları günceller. Ekranda farklı fonksiyonlardan seçilmiş satırlar var; bu tek başına çalıştırılacak tam eğitim programı değil."

    s = by_title["Physical-layer source excerpts"]
    s.update(kind="annotated_code", code_sections=[
        dict(label="1. Compute effective zero-forcing gains", source="sunum/sources/performance_eval.m",
             lines=["Hs = H(S, :);", "W0 = Hs' / (Hs * Hs' + 1e-12 * eye(L));",
                    "gains = 1 ./ (n_var * sum(abs(W0).^2, 1));"],
             caption="The chosen users define Hs. The normalized beamforming columns determine the gains."),
        dict(label="2. Allocate power and calculate achieved rates", source="sunum/sources/performance_eval.m",
             lines=["mu = (P_tot + sum(1 ./ gains(idx))) / numel(idx);",
                    "p_try = mu - (1 ./ gains(idx));",
                    "full_rates(S) = log2(1 + p .* gains)';"],
             caption="The active-set loop removes nonpositive power candidates before assigning p.")],
        footnote="Non-consecutive MATLAB excerpts. The full water-filling loop remains in calc_zfbf_wf.")
    s["english"] = "The upper block calculates effective zero-forcing gains for the chosen group. The lower block shows the water level, candidate powers and final rate formula. The complete active-set loop assigns valid nonnegative powers before calculating the rates. Reference and learned selections use this same function."
    s["turkish"] = "Üst blok seçilen kullanıcıların Hs kanalını alıp ZF ağırlıklarını ve etkin kazançları hesaplıyor. Alt blokta su seviyesi mu ve aday güçler var. Tam kodda negatif veya sıfır güç adayı olan kanallar devre dışı bırakılıp güç dağılımı yeniden hesaplanıyor. Pozitif güçler p'ye atandıktan sonra son satır Shannon hızını hesaplıyor. Burada döngüden seçilmiş, art arda olmayan satırlar gösteriliyor."
    return slides
