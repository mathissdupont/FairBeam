%% MU-MIMO Sistem Simulasyonu, Kullanici Secim Algoritmalari ve Veri Seti Uretimi
clear; clc; close all;
rng(42);                                   % Tekrarlanabilir simulasyon sonuclari icin sabit rastgelelik tohumu

%% 1. Sistem ve Algoritma Parametreleri
K = 10;                                    % Kapsama alanindaki toplam aktif kullanici sayisi
M = 4;                                     % Baz istasyonu verici anten sayisi (es zamanli veri akisi)
SNR_dB = 10;                               % Referans sinyal-gurultu orani (dB)
P_total = 10^(SNR_dB / 10);                % Lineer olcekte toplam baz istasyonu iletim gucu
noise_var = 1.0;                           % Toplanabilir Beyaz Gauss Gurultusu (AWGN) varyansi

alpha = 0.50;                              % SUS algoritmasi yari-diklik (ortogonallik) esik degeri
t_c = 50;                                  % Proportional Fair (PF) ortalama hiz pencere sabiti

N_warmup = 100;                            % PF gecmis hiz belleginin dengeye oturma (isinma) slot sayisi
N_train  = 6000;                           % Egitim veri seti zaman dilimi (slot) sayisi
N_test   = 1500;                           % Her bir test senaryosu icin zaman dilimi (slot) sayisi

%% 2. Buyuk Olcekli Sonumleme: Path Loss ve Log-Normal Shadowing
d_users = linspace(30, 150, K)';           % Kullanicilarin baz istasyonuna uzakliklari (30 m - 150 m)
d_ref   = 80;                              % Yol kaybi referans mesafesi (m)
gamma_pl = 3.0;                            % Kentsel ortam yol kaybi ussu (Path Loss Exponent)
sigma_sh = 4.0;                            % Log-normal golgeleme (Shadowing) standart sapmasi (dB)
shadow_dB = sigma_sh * randn(K, 1);        % Her kullanici icin rastgele golgeleme zayiflamasi (dB)

beta_vec = ((d_users / d_ref).^(-gamma_pl)) .* (10.^(shadow_dB / 10)); % Toplam buyuk olcekli kanal kazanci

%% 3. Veri Seti Sutun Basliklarinin Olusturulmasi
col_names = cell(1, 2*K*M + 3*K);          % Ozellikler (Re_H, Im_H, Norm, T_avg) + Etiketler (Label)
idx = 1;
for c = 1:(K*M), col_names{idx} = sprintf('Re_H_%d', c);   idx = idx + 1; end % Kanal matrisi reel bilesenleri
for c = 1:(K*M), col_names{idx} = sprintf('Im_H_%d', c);   idx = idx + 1; end % Kanal matrisi sanal bilesenleri
for c = 1:K,     col_names{idx} = sprintf('Norm_%d', c);   idx = idx + 1; end % Kullanici kanal normlari
for c = 1:K,     col_names{idx} = sprintf('T_avg_%d', c);  idx = idx + 1; end % Gecmis ortalama veri hizlari
for c = 1:K,     col_names{idx} = sprintf('Label_%d', c);  idx = idx + 1; end % Secilen kullanici ikili vektoru

%% 4. Egitim Veri Seti Uretimi (Nakagami m = 1.0 - Rayleigh Kanali)
[train_data, ~, ~] = run_scenario(K, M, 1.0, beta_vec, P_total, noise_var, ...
                                  alpha, t_c, N_warmup, N_train, false);
writetable(array2table(train_data, 'VariableNames', col_names), 'train_PF_SUS.csv');

%% 5. Test Senaryolari Uretimi (m = 1.0 Rayleigh, m = 0.7 Agir Sonumleme, m = 2.0 Rician Benzeri)
[test_m1_data, H_test_m1, res_m1] = run_scenario(K, M, 1.0, beta_vec, P_total, ...
                                                 noise_var, alpha, t_c, N_warmup, N_test, true);
writetable(array2table(test_m1_data, 'VariableNames', col_names), 'test_m1.csv');

[test_m07_data, H_test_m07, res_m07] = run_scenario(K, M, 0.7, beta_vec, P_total, ...
                                                    noise_var, alpha, t_c, N_warmup, N_test, true);
writetable(array2table(test_m07_data, 'VariableNames', col_names), 'test_m07.csv');

[test_m2_data, H_test_m2, res_m2] = run_scenario(K, M, 2.0, beta_vec, P_total, ...
                                                 noise_var, alpha, t_c, N_warmup, N_test, true);
writetable(array2table(test_m2_data, 'VariableNames', col_names), 'test_m2.csv');

%% 6. Test Kanal Matrislerinin ve Referans Sonuclarin Kaydedilmesi
save('simulation_results.mat', 'K', 'M', 'P_total', 'noise_var', 'beta_vec', ...
     'H_test_m1', 'H_test_m07', 'H_test_m2', 'res_m1', 'res_m07', 'res_m2');

%% 7. Referans Algoritma Performans Ozeti
fprintf('\n====================================================================\n');
fprintf('  REFERANS ALGORITMA SONUCLARI (M = %d, K = %d, SNR = %d dB, m = 1.0)\n', M, K, SNR_dB);
fprintf('====================================================================\n');
fprintf('%-15s | %-16s | %-12s | %-15s\n', 'Algoritma', 'Sum-Rate(bps/Hz)', 'Jain Adalet', 'En Zayif Kisi');
fprintf('--------------------------------------------------------------------\n');
fprintf('%-15s | %16.2f | %12.3f | %15.3f\n', 'Round Robin', res_m1.rr_sr,  res_m1.rr_jain,  res_m1.rr_min);
fprintf('%-15s | %16.2f | %12.3f | %15.3f\n', 'Saf SUS',     res_m1.sus_sr, res_m1.sus_jain, res_m1.sus_min);
fprintf('%-15s | %16.2f | %12.3f | %15.3f\n', 'PF-SUS',      res_m1.pf_sr,  res_m1.pf_jain,  res_m1.pf_min);
fprintf('====================================================================\n');
fprintf('PF-SUS Ortalama Karar Suresi: %.4f ms/slot\n', res_m1.pf_time_ms);
fprintf('Nakagami-m PF-SUS Sum-Rate -> m=0.7: %.2f | m=1.0: %.2f | m=2.0: %.2f bps/Hz\n', ...
        res_m07.pf_sr, res_m1.pf_sr, res_m2.pf_sr);


%% ======================== YARDIMCI FONKSIYONLAR =========================

function [dataset, H_store, res] = run_scenario(K, M, m_val, beta, P_tot, n_var, alpha, t_c, N_warm, N_slots, eval_all)
    total_steps = N_warm + N_slots;        % Toplam simulasyon adimi (isinma + kayit)
    num_cols = 2*K*M + 3*K;                % Her satirdaki toplam sutun sayisi
    dataset = zeros(N_slots, num_cols);    % Veri seti matrisi on tahsisi

    if eval_all
        H_store = complex(zeros(K, M, N_slots)); % Test kanal matrislerinin saklanmasi
        R_pf  = zeros(K, N_slots);         % PF-SUS kullanici bazli hiz matrisi
        R_sus = zeros(K, N_slots);         % Saf SUS kullanici bazli hiz matrisi
        R_rr  = zeros(K, N_slots);         % Round Robin kullanici bazli hiz matrisi
    else
        H_store = [];
    end

    T_avg = ones(K, 1);                    % Baslangic gecmis ortalama hiz vektoru
    pf_total_time = 0;                     % PF-SUS toplam calisma suresi sayaci

    for step = 1:total_steps
        H = gen_nakagami_H(K, M, m_val, beta); % Anlik Nakagami-m + Path Loss + Shadowing kanali

        t_start = tic;                     % PF-SUS karar suresi olcum baslangici
        S_pf = run_sus(H, M, alpha, P_tot, n_var, T_avg); % PF-SUS ile M kullanici secimi
        dt = toc(t_start);                 % Slot basina karar suresi (saniye)

        r_pf = calc_zfbf_wf(H, S_pf, P_tot, n_var); % ZFBF + Water-Filling ile gerceklesen hizlar

        if step > N_warm
            s_idx = step - N_warm;         % Kayit indeksi
            pf_total_time = pf_total_time + dt;

            label_vec = zeros(1, K);       % Secilen kullanicilar icin ikili hedef vektoru
            label_vec(S_pf) = 1;           % Secilen M kullaniciya 1 atanmasi
            norms = sqrt(sum(abs(H).^2, 2))'; % Her kullanicinin kanal vektor normu (||h_k||)

            % Anlik kanal ozellikleri, guncelleme oncesi T_avg ve hedef etiketlerin kaydi
            dataset(s_idx, :) = [real(H(:))', imag(H(:))', norms, T_avg', label_vec];

            if eval_all
                H_store(:, :, s_idx) = H;
                R_pf(:, s_idx) = r_pf;

                % Saf SUS (Adalet mekanizmasi olmadan yalnizca toplam hiz odakli secim)
                S_sus = run_sus(H, M, alpha, P_tot, n_var, []);
                R_sus(:, s_idx) = calc_zfbf_wf(H, S_sus, P_tot, n_var);

                % Round Robin (Kanal kalitesinden bagimsiz sirali kaynak atamasi)
                S_rr = mod((s_idx - 1)*M + (0:M-1), K) + 1;
                R_rr(:, s_idx) = calc_zfbf_wf(H, S_rr, P_tot, n_var);
            end
        end

        % Ustsel hareketli ortalama ile gecmis ortalama hizin guncellenmesi
        T_avg = (1 - 1/t_c) * T_avg + (1/t_c) * r_pf;
    end

    res = struct();
    if eval_all
        [res.pf_sr,  res.pf_jain,  res.pf_min]  = calc_metrics(R_pf);
        [res.sus_sr, res.sus_jain, res.sus_min] = calc_metrics(R_sus);
        [res.rr_sr,  res.rr_jain,  res.rr_min]  = calc_metrics(R_rr);
        res.pf_time_ms = (pf_total_time / N_slots) * 1000; % Ortalama sure (ms)
    end
end

function H = gen_nakagami_H(K, M, m_val, beta)
    g = gen_gamma_custom(m_val, K, M);     % Gamma(m, 1) dagilimli rastgele matris
    r = sqrt(g / m_val);                   % Nakagami-m kanal genligi (Omega = 1 normalize)
    phase = exp(1j * 2 * pi * rand(K, M)); % [0, 2*pi] araliginda tekduze rastgele faz
    H = sqrt(beta) .* (r .* phase);        % Buyuk ve kucuk olcekli sonumlemenin birlestirilmesi
end

function out = gen_gamma_custom(a, rows, cols)
    % Marsaglia-Tsang yontemi ile Gamma dagilimi uretimi
    if a < 1
        out = gen_gamma_custom(a + 1, rows, cols) .* (rand(rows, cols).^(1/a));
        return;
    end
    d = a - 1/3;
    c = 1 / sqrt(9 * d);
    n = rows * cols;
    out = zeros(n, 1);
    rem_idx = (1:n)';
    while ~isempty(rem_idx)
        k = numel(rem_idx);
        z = randn(k, 1);
        v = (1 + c * z).^3;
        u = rand(k, 1);
        valid = (v > 0) & ((u < 1 - 0.0331*(z.^4)) | ...
                (log(u) < 0.5*(z.^2) + d*(1 - v + log(max(v, eps)))));
        out(rem_idx(valid)) = d * v(valid);
        rem_idx = rem_idx(~valid);
    end
    out = reshape(out, rows, cols);
end

function S = run_sus(H, M, alpha, P_tot, n_var, T_avg)
    K = size(H, 1);                        % Toplam kullanici sayisi
    cand = 1:K;                            % Aday kullanici havuzu (T)
    S = zeros(1, M);                       % Secilen kullanicilar kumesi (S)
    Q = complex(zeros(0, M));              % Secilenlerin birim dik taban vektorleri

    for i = 1:M
        if isempty(cand)
            cand = setdiff(1:K, S(1:i-1)); % Esik nedeniyle havuz bosalirsa kalanlardan tamamla
        end
        best_u = cand(1);
        best_score = -1;
        best_g = H(best_u, :);

        for idx = 1:numel(cand)
            u = cand(idx);
            g = H(u, :);                   % Adayin ham kanal vektoru

            % Modified Gram-Schmidt ile secili alt uzaya dik bilesen (izdusum) hesabi
            for j = 1:size(Q, 1)
                qj = Q(j, :);
                g = g - (g * qj') * qj;
            end
            gnorm2 = real(g * g');         % Ortogonal bilesenin enerji/norm karesi (||g_k||^2)

            if isempty(T_avg)
                score = gnorm2;            % Saf SUS metrigi: yalnizca anlik ortogonal guc
            else
                r_est = log2(1 + (P_tot / (M * n_var)) * gnorm2); % Tahmini anlik Shannon hizi
                score = r_est / max(T_avg(u), 1e-6);              % Proportional Fair oncelik puani
            end

            if score > best_score
                best_score = score;
                best_u = u;
                best_g = g;
            end
        end

        S(i) = best_u;                     % En yuksek skorlu adayin secilmesi
        q_new = best_g / (norm(best_g) + 1e-12); % Yeni birim ortogonal taban vektoru
        Q = [Q; q_new]; %#ok<AGROW>

        % Yari-diklik (alpha) filtresi: yuksek korelasyonlu adaylarin elenmesi
        cand = cand(cand ~= best_u);
        keep = false(1, numel(cand));
        for idx = 1:numel(cand)
            h_u = H(cand(idx), :);
            corr_val = abs(h_u * q_new') / (norm(h_u) + 1e-12); % Normalize ic carpim (kosinus benzerligi)
            keep(idx) = (corr_val < alpha);
        end
        cand = cand(keep);
    end
end

function full_rates = calc_zfbf_wf(H, S, P_tot, n_var)
    K = size(H, 1);                        % Toplam kullanici sayisi
    L = numel(S);                          % Secili kullanici sayisi
    Hs = H(S, :);                          % Secilen kullanicilarin alt kanal matrisi

    % Zero-Forcing Beamforming (ZFBF): Moore-Penrose sozde-tersi ile girisimin sifirlanmasi
    W0 = Hs' / (Hs * Hs' + 1e-12 * eye(L));
    col_norms_sq = sum(abs(W0).^2, 1);     % Huzmeleme sutunlarinin norm kareleri
    gains = 1 ./ (n_var * col_norms_sq);   % Etkin paralel kanal kazanclari (g_i)

    % KKT Kosullarina Dayali Su Doldurma (Water-Filling) Guc Tahsisi
    active = true(1, L);                   % Aktif (guc atanacak) kanal maskesi
    p = zeros(1, L);                       % Kullanici basina atanan guc vektoru
    while any(active)
        idx = find(active);
        mu = (P_tot + sum(1 ./ gains(idx))) / numel(idx); % Sistem su seviyesi (Lagrange carpani)
        p_try = mu - (1 ./ gains(idx));    % Aday guc dagilimi: p_i = mu - 1/g_i
        if all(p_try > 0)
            p(idx) = p_try;                % Tum aktif kanallar pozitif guc aliyorsa donguyu bitir
            break;
        else
            [~, min_pos] = min(p_try);     % Negatif guc alan en zayif kanali devre disi birak
            active(idx(min_pos)) = false;
            p(idx(min_pos)) = 0;
        end
    end

    full_rates = zeros(K, 1);
    full_rates(S) = log2(1 + p .* gains)'; % Shannon kapasite denklemi (bps/Hz)
end

function [mean_sr, jain, min_user] = calc_metrics(R_mat)
    K = size(R_mat, 1);                    % Toplam kullanici sayisi
    mean_sr = mean(sum(R_mat, 1));         % Slot basina ortalama toplam veri hizi (Sum-Rate)
    r_bar = mean(R_mat, 2);                % Her kullanicinin zaman icindeki ortalama hizi
    jain = (sum(r_bar)^2) / (K * sum(r_bar.^2) + 1e-12); % Jain Adalet Indeksi (0 - 1 arasi)
    min_user = min(r_bar);                 % En dusuk ortalama hiza sahip (hucre ucu) kullanici hizi
end
