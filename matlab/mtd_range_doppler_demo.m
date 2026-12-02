% MTD_RANGE_DOPPLER_DEMO  Clutter-locked MTI + Chebyshev-weighted MTD Doppler bank.
% Self-contained base MATLAB R2025b script (no toolboxes required).
clear; clc; close all;

rng(2026);
fc = 9.5e9; c = 299792458; lambda = c / fc;
prf = 2000; T = 1 / prf;
N_r = 64; M = 64;
t_p = (0:M-1) * T;

% Correlated moving rain clutter (+38 dB CNR, v_c = +5.0 m/s, sigma_v = 0.20 m/s)
sigma_f = 2 * 0.20 / lambda;
fc_dop = 2 * 5.0 / lambda;
tau = t_p(:) - t_p(:).';
R_c = (10^(38/10)) * exp(-2*pi^2*sigma_f^2*tau.^2) .* exp(1j*2*pi*fc_dop*tau);
[V, D] = eig((R_c + R_c')/2);
L = V * sqrt(max(diag(D), 0) .* eye(M));
Z = (randn(N_r, M) + 1j*randn(N_r, M)) / sqrt(2);
clutter = Z * L.';
noise = (randn(N_r, M) + 1j*randn(N_r, M)) / sqrt(2);

% Weak target at range bin 25, v = -11.5 m/s, per-pulse SNR = +3 dB
tgt = zeros(N_r, M);
fd_t = 2 * (-11.5) / lambda;
tgt(25, :) = sqrt(10^(3/10)) * exp(1j*2*pi*fd_t*t_p);
cpi = tgt + clutter + noise;

% Rummler pulse-pair Doppler centroid estimation + Clutter-Locked 2-stage MTI
r1 = sum( sum(conj(cpi(:,1:end-1)) .* cpi(:,2:end)) );
f_hat = angle(r1) / (2*pi*T);
derot = exp(-1j*2*pi*f_hat*t_p);
w2 = [1 -2 1] / norm([1 -2 1]);

apply_cl = @(X) (w2(1)*X(:,3:end).*derot(3:end) + w2(2)*X(:,2:end-1).*derot(2:end-1) + w2(3)*X(:,1:end-2).*derot(1:end-2)) .* exp(1j*2*pi*f_hat*t_p(3:end));
mti_tgt = apply_cl(tgt);
mti_cn  = apply_cl(clutter + noise);

% Hamming/Dolph-like sidelobe taper + 64-pt FFT MTD bank
M_out = size(mti_tgt, 2);
n = (0:M_out-1);
win = 0.42 - 0.5*cos(2*pi*n/(M_out-1)) + 0.08*cos(4*pi*n/(M_out-1));
win = win / norm(win);
rd_tgt = fftshift(fft(mti_tgt .* win, 64, 2), 2);
rd_cn  = fftshift(fft(mti_cn  .* win, 64, 2), 2);

scnr_in  = 10*log10(mean(abs(tgt(25,:)).^2) / mean(abs(clutter(25,:)+noise(25,:)).^2));
[~, k_pk] = max(abs(rd_tgt(25,:)).^2);
scnr_out = 10*log10(abs(rd_tgt(25,k_pk))^2 / mean(abs(rd_cn(21:29,k_pk)).^2));
fprintf('Pulse-pair f_hat = %.1f Hz (true %.1f Hz) | SCNR: %.2f dB -> %.2f dB (Gain = +%.2f dB)\n', ...
    f_hat, fc_dop, scnr_in, scnr_out, scnr_out - scnr_in);
