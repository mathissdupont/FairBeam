%% Referans Algoritmalar ve ML Modelinin Ortak Fiziksel Katmanda Karsilastirilmasi
clear; clc; close all;
load('simulation_results.mat');            % Test kanal matrisleri ve referans sonuclarin yuklenmesi

ml_time_ms = 0.00186047;                       % ML modelinin slot basina ortalama cikarim suresi (ms)

%% 1. ML Tahminlerinin ZFBF + Water-Filling Fiziksel Katmaninda Degerlendirilmesi
[ml_m1_sr,  ml_m1_jain,  ml_m1_min]  = eval_ml_file('ml_pred_m1.csv',  H_test_m1,  P_total, noise_var);
[ml_m07_sr, ml_m07_jain, ml_m07_min] = eval_ml_file('ml_pred_m07.csv', H_test_m07, P_total, noise_var);
[ml_m2_sr,  ml_m2_jain,  ml_m2_min]  = eval_ml_file('ml_pred_m2.csv',  H_test_m2,  P_total, noise_var);

%% 2. Sayisal Performans Karsilastirma Tablosu
fprintf('\n==========================================================================\n');
fprintf('  PERFORMANS KARSILASTIRMASI (m = 1.0, M = %d, K = %d)\n', M, K);
fprintf('==========================================================================\n');
fprintf('%-15s | %-16s | %-12s | %-13s | %-10s\n', 'Yontem', 'Sum-Rate(bps/Hz)', 'Jain Adalet', 'En Zayif Kisi', 'Sure (ms)');
fprintf('--------------------------------------------------------------------------\n');
fprintf('%-15s | %16.2f | %12.3f | %13.3f | %10s\n',   'Round Robin', res_m1.rr_sr,  res_m1.rr_jain,  res_m1.rr_min,  '-');
fprintf('%-15s | %16.2f | %12.3f | %13.3f | %10s\n',   'Saf SUS',     res_m1.sus_sr, res_m1.sus_jain, res_m1.sus_min, '-');
fprintf('%-15s | %16.2f | %12.3f | %13.3f | %10.4f\n', 'PF-SUS',      res_m1.pf_sr,  res_m1.pf_jain,  res_m1.pf_min,  res_m1.pf_time_ms);
fprintf('%-15s | %16.2f | %12.3f | %13.3f | %10.4f\n', 'ML Modeli',   ml_m1_sr,      ml_m1_jain,      ml_m1_min,      ml_time_ms);
fprintf('==========================================================================\n');
fprintf('ML / PF-SUS Kapasite Orani (m=1.0): %%%.1f | Hesaplama Hizlanmasi: %.1fx\n', ...
        (ml_m1_sr / res_m1.pf_sr)*100, res_m1.pf_time_ms / max(ml_time_ms, 1e-6));

fprintf('\n--- NAKAGAMI-m GENELLEME PERFORMANSI ---\n');
fprintf('m = 0.7 (Agir):   PF-SUS = %.2f bps/Hz (J=%.3f) | ML = %.2f bps/Hz (J=%.3f) [%%%.1f]\n', ...
        res_m07.pf_sr, res_m07.pf_jain, ml_m07_sr, ml_m07_jain, (ml_m07_sr/res_m07.pf_sr)*100);
fprintf('m = 1.0 (Rayl.):  PF-SUS = %.2f bps/Hz (J=%.3f) | ML = %.2f bps/Hz (J=%.3f) [%%%.1f]\n', ...
        res_m1.pf_sr,  res_m1.pf_jain,  ml_m1_sr,  ml_m1_jain,  (ml_m1_sr/res_m1.pf_sr)*100);
fprintf('m = 2.0 (Rician): PF-SUS = %.2f bps/Hz (J=%.3f) | ML = %.2f bps/Hz (J=%.3f) [%%%.1f]\n', ...
        res_m2.pf_sr,  res_m2.pf_jain,  ml_m2_sr,  ml_m2_jain,  (ml_m2_sr/res_m2.pf_sr)*100);

%% 3. Grafik 1: Toplam Veri Hizi (Sum-Rate) ve Kullanici Adaleti (Jain Indeksi)
f1 = figure('Position', [100 100 900 400], 'Color', 'w');
names = categorical({'Round Robin', 'Saf SUS', 'PF-SUS', 'ML Modeli'});
names = reordercats(names, {'Round Robin', 'Saf SUS', 'PF-SUS', 'ML Modeli'});

subplot(1, 2, 1);                          % Sol panel: Ortalama Sum-Rate karsilastirmasi
b1 = bar(names, [res_m1.rr_sr, res_m1.sus_sr, res_m1.pf_sr, ml_m1_sr]);
b1.FaceColor = 'flat';
b1.CData = [0.6 0.6 0.6; 0.85 0.33 0.1; 0.0 0.45 0.74; 0.47 0.67 0.19];
ylabel('Ortalama Sum-Rate (bps/Hz)');
title('Toplam Veri Hizi (m = 1.0)');
grid on;

subplot(1, 2, 2);                          % Sag panel: Jain Adalet Indeksi karsilastirmasi
b2 = bar(names, [res_m1.rr_jain, res_m1.sus_jain, res_m1.pf_jain, ml_m1_jain]);
b2.FaceColor = 'flat';
b2.CData = [0.6 0.6 0.6; 0.85 0.33 0.1; 0.0 0.45 0.74; 0.47 0.67 0.19];
ylabel('Jain Adalet Indeksi (0 - 1)');
ylim([0 1]);
title('Kullanici Adaleti (m = 1.0)');
grid on;
saveas(f1, 'grafik1_adalet_hiz.png');

%% 4. Grafik 2: Farkli Nakagami-m Kanal Kosullarinda Genelleme Performansi
f2 = figure('Position', [120 120 750 420], 'Color', 'w');
m_labels = categorical({'m = 0.7 (Agir)', 'm = 1.0 (Rayleigh)', 'm = 2.0 (Rician Benzeri)'});
m_labels = reordercats(m_labels, {'m = 0.7 (Agir)', 'm = 1.0 (Rayleigh)', 'm = 2.0 (Rician Benzeri)'});
Y_gen = [res_m07.pf_sr, ml_m07_sr; res_m1.pf_sr, ml_m1_sr; res_m2.pf_sr, ml_m2_sr];
bar(m_labels, Y_gen);
ylabel('Ortalama Sum-Rate (bps/Hz)');
legend('PF-SUS (Referans)', 'ML Modeli (m=1 Egitimli)', 'Location', 'northwest');
title('Gorulmemis Nakagami-m Kanal Kosullarinda Genelleme Performansi');
grid on;
saveas(f2, 'grafik2_nakagami_genelleme.png');

%% 5. Grafik 3: Hesaplama Karmasikligi ve Karar Suresi Karsilastirmasi
f3 = figure('Position', [140 140 520 380], 'Color', 'w');
t_names = categorical({'PF-SUS (Algoritmik)', 'ML Modeli (Cikarim)'});
t_names = reordercats(t_names, {'PF-SUS (Algoritmik)', 'ML Modeli (Cikarim)'});
b3 = bar(t_names, [res_m1.pf_time_ms, ml_time_ms]);
b3.FaceColor = 'flat';
b3.CData = [0.0 0.45 0.74; 0.47 0.67 0.19];
ylabel('Slot Basina Ortalama Karar Suresi (ms)');
title('Hesaplama Gecikmesi Karsilastirmasi');
grid on;
saveas(f3, 'grafik3_sure_kiyas.png');

%% ======================== YARDIMCI FONKSIYONLAR =========================

function [mean_sr, jain, min_user] = eval_ml_file(csv_name, H_store, P_tot, n_var)
    ml_idx = readmatrix(csv_name);         % ML modelinin sectigi kullanici indekslerinin okunmasi
    if min(ml_idx(:)) == 0
        ml_idx = ml_idx + 1;               % 0-tabanli indekslemeyi MATLAB 1-tabanina donusturme
    end
    [K, ~, N_slots] = size(H_store);
    R_ml = zeros(K, N_slots);              % ML secimlerinin gerceklesen veri hizlari matrisi

    for t = 1:N_slots
        S = unique(ml_idx(t, :), 'stable'); % Tekrarli indekslerin temizlenmesi
        S = S(S >= 1 & S <= K);             % Gecerli kullanici araligi kontrolu
        R_ml(:, t) = calc_zfbf_wf(H_store(:, :, t), S, P_tot, n_var); % Ortak fiziksel katman hesabi
    end

    mean_sr = mean(sum(R_ml, 1));          % Ortalama toplam veri hizi (Sum-Rate)
    r_bar = mean(R_ml, 2);                 % Kullanici bazli ortalama veri hizlari
    jain = (sum(r_bar)^2) / (K * sum(r_bar.^2) + 1e-12); % Jain Adalet Indeksi
    min_user = min(r_bar);                 % En dusuk ortalama hiza sahip kullanici degeri
end

function full_rates = calc_zfbf_wf(H, S, P_tot, n_var)
    K = size(H, 1);
    L = numel(S);
    Hs = H(S, :);                          % Secili kullanicilarin alt kanal matrisi
    W0 = Hs' / (Hs * Hs' + 1e-12 * eye(L));% Zero-Forcing on kodlama (sozde-ters) matrisi
    gains = 1 ./ (n_var * sum(abs(W0).^2, 1)); % Etkin paralel kanal kazanclari

    % KKT Su Doldurma (Water-Filling) guc tahsisi
    active = true(1, L);
    p = zeros(1, L);
    while any(active)
        idx = find(active);
        mu = (P_tot + sum(1 ./ gains(idx))) / numel(idx);
        p_try = mu - (1 ./ gains(idx));
        if all(p_try > 0)
            p(idx) = p_try;
            break;
        else
            [~, min_pos] = min(p_try);
            active(idx(min_pos)) = false;
            p(idx(min_pos)) = 0;
        end
    end
    full_rates = zeros(K, 1);
    full_rates(S) = log2(1 + p .* gains)'; % Shannon kapasite hesabi (bps/Hz)
end
