% MTI_CANCELLERS_AND_STAGGERED_PRI  FIR delay-line cancellers & 4-PRI staggered MTI.
% Self-contained base MATLAB R2025b script (no toolboxes required).
clear; clc; close all;

fc = 9.5e9; c = 299792458; lambda = c / fc;
prf = 2000; T_avg = 1 / prf;
vb1 = 0.5 * lambda * prf;

% 1) Uniform-PRI binomial FIR cancellers (N = 1, 2, 3)
sigma_ft = 0.01;
for N = 1:3
    k = 0:N;
    w = ((-1).^k) .* arrayfun(@(x) nchoosek(N, x), k);
    w = w(:) / norm(w);
    tau_sq = ((0:N).' - (0:N)).^2;
    rho = exp(-2 * pi^2 * sigma_ft^2 * tau_sq);
    IF_dB = 10 * log10(1 / real(w' * rho * w));
    fprintf('Order N=%d Binomial FIR: IF(sigma_f*T=0.01) = %.2f dB\n', N, IF_dB);
end

% 2) 4-PRI Staggered MTI (25:30:27:31)
ratios = [25 30 27 31];
g = ratios(1);
for i = 2:numel(ratios), g = gcd(g, ratios(i)); end
exp_factor = mean(ratios) / g;
vb_stag = exp_factor * vb1;
fprintf('Uniform vb1 = %.2f m/s -> Staggered vb1 = %.2f m/s (%.2fx)\n', vb1, vb_stag, exp_factor);

v_grid = linspace(0, 300, 1500);
fd = 2 * v_grid / lambda;
P = numel(ratios);
t_unit = T_avg / mean(ratios);
pwr_acc = zeros(size(v_grid));
for p = 0:P-1
    iv = ratios(mod((0:1) + p, P) + 1) * t_unit;
    t_loc = [0, cumsum(iv)];
    dt = (t_loc - t_loc(1)) / max(t_loc);
    V = [ones(1,3); dt];
    [~, ~, Vh] = svd(V);
    w_tv = Vh(:, end); w_tv = w_tv / norm(w_tv);
    H = exp(-1j * 2 * pi * fd(:) * t_loc) * w_tv;
    pwr_acc = pwr_acc + abs(H.').^2;
end
resp_stag_db = 10 * log10(max(pwr_acc / P, 1e-12));
fprintf('Mean staggered passband gain (20..280 m/s): %.2f dB\n', mean(resp_stag_db(v_grid > 20 & v_grid < 280)));
