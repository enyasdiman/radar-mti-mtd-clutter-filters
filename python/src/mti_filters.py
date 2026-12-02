"""
FIR Delay-Line Cancellers, Optimal Covariance Wiener/Eigen MTI, and Feedback IIR MTI Filters.

Implements:
- Single (1 - z^-1), Double (1 - 2z^-1 + z^-2), Triple (1 - 3z^-1 + 3z^-2 - z^-3),
  and general N-stage binomial FIR delay-line cancellers.
- Optimal covariance-based FIR eigen-canceller (maximizing MTI Improvement Factor) and
  MVDR / Wiener Doppler-steered clutter filter.
- High-pass Butterworth and Chebyshev Type-I / Type-II feedback IIR MTI filters.
- Exact analytical, small-spread asymptotic, and Monte Carlo MTI Improvement Factor (IF),
  Clutter Attenuation (CA), and Subclutter Visibility (SCV) metrics.
"""

from __future__ import annotations

from math import comb
from typing import Optional, Tuple

import numpy as np
from scipy import signal

from .clutter_models import gaussian_clutter_covariance, synthesize_gaussian_clutter


def binomial_canceller_weights(order: int, normalize: bool = False) -> np.ndarray:
    """
    Return FIR tap weights for an N-stage cascaded delay-line canceller:
        H(z) = (1 - z^{-1})^N = sum_{k=0}^N (-1)^k * C(N, k) * z^{-k}

    Parameters
    ----------
    order : int
        Number of cascaded single delay-line cancellers (1=single, 2=double, 3=triple).
    normalize : bool, optional
        If True, normalize weights to unit L2 norm (w^H w = 1, unit white-noise gain).

    Returns
    -------
    np.ndarray
        Real float64 tap vector of length (order + 1).
    """
    if order < 1:
        raise ValueError("Canceller order must be >= 1.")
    w = np.array([((-1) ** k) * comb(order, k) for k in range(order + 1)], dtype=np.float64)
    if normalize:
        w = w / np.linalg.norm(w)
    return w


def optimal_eigen_canceller(cov_matrix: np.ndarray) -> np.ndarray:
    """
    Compute the optimal K-tap FIR clutter notch filter (eigen-canceller) maximizing
    average MTI Improvement Factor IF = (w^H w) / (w^H R_c w).

    By the Rayleigh-Ritz theorem, the unit-norm eigenvector associated with the minimum
    eigenvalue of the normalized clutter covariance matrix achieves IF_max = 1 / lambda_min.
    """
    evals, evecs = np.linalg.eigh(cov_matrix)
    w_opt = evecs[:, 0].copy()
    if np.abs(w_opt[0]) > 1e-12:
        w_opt *= np.exp(-1j * np.angle(w_opt[0]))
    return w_opt / np.linalg.norm(w_opt)


def wiener_mti_weights(
    cov_matrix: np.ndarray,
    target_doppler_norm: float = 0.5,
    diag_load: float = 1e-8,
) -> np.ndarray:
    """
    Compute optimal Wiener / MVDR FIR MTI weights tuned to normalized target Doppler
    f_d * T (default 0.5 = half-PRF optimum speed) against clutter-plus-noise covariance R_cn:
        w = R_cn^{-1} s(f_d) / || R_cn^{-1} s(f_d) ||_2
    """
    k_taps = cov_matrix.shape[0]
    trace_scale = np.real(np.trace(cov_matrix)) / max(k_taps, 1)
    r_reg = cov_matrix + (diag_load * max(trace_scale, 1e-15)) * np.eye(k_taps, dtype=np.complex128)
    n_idx = np.arange(k_taps, dtype=np.float64)
    steering = np.exp(1j * 2.0 * np.pi * target_doppler_norm * n_idx)
    w = np.linalg.solve(r_reg, steering)
    return w / np.linalg.norm(w)


def design_iir_mti(
    order: int = 4,
    filter_type: str = "butter",
    cutoff_norm_prf: float = 0.10,
    ripple_db: float = 0.8,
    stopband_atten_db: float = 55.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Design a digital high-pass recursive (feedback) IIR MTI filter shaping a flat
    passband between blind speeds while rejecting zero-Doppler clutter.

    Parameters
    ----------
    order : int
        Filter order (number of poles/zeros), default 4.
    filter_type : str
        One of 'butter' (maximally flat passband, N zeros at DC),
        'cheby1' (equiripple passband, N zeros at DC), or
        'cheby2' (flat passband, equiripple stopband notch).
    cutoff_norm_prf : float
        Cutoff frequency normalized to PRF (f_c / PRF in (0, 0.5)).
        Internally mapped to Nyquist-normalized Wn = 2 * (f_c / PRF) in (0, 1).
    ripple_db : float
        Passband ripple (dB) for Chebyshev Type-I.
    stopband_atten_db : float
        Minimum stopband attenuation (dB) for Chebyshev Type-II.

    Returns
    -------
    b, a : Tuple[np.ndarray, np.ndarray]
        Numerator and denominator polynomial coefficients in z^{-1}.
    """
    if not (0.0 < cutoff_norm_prf < 0.5):
        raise ValueError("cutoff_norm_prf (f_c / PRF) must lie strictly in (0, 0.5).")
    wn = 2.0 * cutoff_norm_prf
    ftype = filter_type.lower()

    if ftype == "butter":
        b, a = signal.butter(order, wn, btype="highpass", output="ba")
    elif ftype == "cheby1":
        b, a = signal.cheby1(order, ripple_db, wn, btype="highpass", output="ba")
    elif ftype == "cheby2":
        b, a = signal.cheby2(order, stopband_atten_db, wn, btype="highpass", output="ba")
    else:
        raise ValueError(f"Unknown IIR MTI filter_type '{filter_type}'.")

    return b.astype(np.float64), a.astype(np.float64)


def fir_frequency_response(
    weights: np.ndarray,
    norm_doppler_grid: np.ndarray,
    normalize_rms: bool = True,
) -> np.ndarray:
    """
    Evaluate complex frequency response H(f_d / PRF) of a uniform-PRI FIR MTI filter
    over arbitrary normalized Doppler u = f_d / PRF (can span multiple blind speeds, e.g. [0, 3]).

    If normalize_rms=True, divides by sqrt(w^H w) so mean power gain over one PRF equals 0 dB
    (unit white-noise gain convention).
    """
    w = np.asarray(weights, dtype=np.complex128)
    u = np.asarray(norm_doppler_grid, dtype=np.float64)
    k = np.arange(w.size, dtype=np.float64)
    resp = np.exp(-1j * 2.0 * np.pi * u[:, None] * k[None, :]) @ w
    if normalize_rms:
        resp = resp / np.linalg.norm(w)
    return resp


def iir_frequency_response(
    b: np.ndarray,
    a: np.ndarray,
    norm_doppler_grid: np.ndarray,
    normalize_rms: bool = True,
) -> np.ndarray:
    """
    Evaluate complex frequency response H(e^{j 2*pi*u}) of an IIR MTI filter over
    normalized Doppler u = f_d / PRF.

    If normalize_rms=True, normalizes by the RMS gain across one full PRF period so
    average target / white-noise power gain equals 0 dB.
    """
    u = np.asarray(norm_doppler_grid, dtype=np.float64)
    k_b = np.arange(len(b), dtype=np.float64)
    k_a = np.arange(len(a), dtype=np.float64)
    num = np.exp(-1j * 2.0 * np.pi * u[:, None] * k_b[None, :]) @ b
    den = np.exp(-1j * 2.0 * np.pi * u[:, None] * k_a[None, :]) @ a
    resp = num / den

    if normalize_rms:
        u_ref = np.linspace(0.0, 1.0, 4096, endpoint=False)
        num_ref = np.exp(-1j * 2.0 * np.pi * u_ref[:, None] * k_b[None, :]) @ b
        den_ref = np.exp(-1j * 2.0 * np.pi * u_ref[:, None] * k_a[None, :]) @ a
        rms_gain = np.sqrt(np.mean(np.abs(num_ref / den_ref) ** 2))
        resp = resp / max(rms_gain, 1e-15)
    return resp


def theoretical_fir_improvement_factor(
    weights: np.ndarray,
    sigma_f_t: float | np.ndarray,
    pulse_times_norm: Optional[np.ndarray] = None,
) -> float | np.ndarray:
    """
    Compute exact analytical MTI Improvement Factor IF (in dB) for an arbitrary FIR
    filter `weights` against zero-mean Gaussian-PSD clutter with normalized spectral
    spread sigma_f * T:
        IF = (w^H w) / (w^H rho_c w)
    """
    w = np.asarray(weights, dtype=np.complex128)
    k_taps = w.size
    if pulse_times_norm is None:
        t_norm = np.arange(k_taps, dtype=np.float64)
    else:
        t_norm = np.asarray(pulse_times_norm, dtype=np.float64)

    s_arr = np.atleast_1d(np.asarray(sigma_f_t, dtype=np.float64))
    norm_sq = float(np.real(np.vdot(w, w)))
    tau_sq = (t_norm[:, None] - t_norm[None, :]) ** 2

    if_db = np.empty_like(s_arr)
    for idx, s_val in enumerate(s_arr):
        rho = np.exp(-2.0 * (np.pi ** 2) * (s_val ** 2) * tau_sq)
        denom = float(np.real(w.conj() @ rho @ w))
        if_linear = norm_sq / max(denom, 1e-30)
        if_db[idx] = 10.0 * np.log10(if_linear)

    if np.ndim(sigma_f_t) == 0:
        return float(if_db[0])
    return if_db


def asymptotic_binomial_if_db(
    order: int,
    sigma_f_t: float | np.ndarray,
) -> float | np.ndarray:
    """
    Closed-form small-spread asymptotic MTI Improvement Factor (Skolnik / Shrader)
    for 1-, 2-, and 3-stage binomial delay-line cancellers on Gaussian clutter:
        IF_1 = 2 * (1 / (2*pi*sigma_f*T))^2 = 1 / (2 * pi^2 * (sigma_f*T)^2)
        IF_2 = 2 * (1 / (2*pi*sigma_f*T))^4 = 1 / (8 * pi^4 * (sigma_f*T)^4)
        IF_3 = (4/3) * (1 / (2*pi*sigma_f*T))^6 = 1 / (48 * pi^6 * (sigma_f*T)^6)
    """
    s = np.asarray(sigma_f_t, dtype=np.float64)
    x = 2.0 * np.pi * s
    if order == 1:
        if_lin = 2.0 / (x ** 2)
    elif order == 2:
        if_lin = 2.0 / (x ** 4)
    elif order == 3:
        if_lin = (4.0 / 3.0) / (x ** 6)
    else:
        raise ValueError("Closed-form asymptotic formula is defined for order in {1, 2, 3}.")
    res = 10.0 * np.log10(if_lin)
    return float(res) if np.ndim(sigma_f_t) == 0 else res


def theoretical_iir_improvement_factor(
    b: np.ndarray,
    a: np.ndarray,
    sigma_f_t: float | np.ndarray,
    n_freq: int = 16384,
) -> float | np.ndarray:
    """
    Compute exact steady-state MTI Improvement Factor (in dB) of a recursive IIR filter
    against Gaussian-PSD clutter via dense periodic-PSD integration over u in [-0.5, 0.5).
    """
    u = np.linspace(-0.5, 0.5, n_freq, endpoint=False)
    du = 1.0 / n_freq
    h_sq = np.abs(iir_frequency_response(b, a, u, normalize_rms=False)) ** 2
    avg_signal_gain = float(np.sum(h_sq) * du)

    s_arr = np.atleast_1d(np.asarray(sigma_f_t, dtype=np.float64))
    alias_shifts = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float64)
    if_db = np.empty_like(s_arr)

    for idx, s_val in enumerate(s_arr):
        psd_aliased = np.sum(
            np.exp(-0.5 * ((u[:, None] - alias_shifts[None, :]) / s_val) ** 2),
            axis=1,
        ) / (np.sqrt(2.0 * np.pi) * s_val)
        clutter_out = float(np.sum(psd_aliased * h_sq) * du)
        if_db[idx] = 10.0 * np.log10(avg_signal_gain / max(clutter_out, 1e-30))

    if np.ndim(sigma_f_t) == 0:
        return float(if_db[0])
    return if_db


def apply_fir_mti(cpi: np.ndarray, weights: np.ndarray, normalize: bool = True) -> np.ndarray:
    """
    Apply a uniform-PRI FIR MTI filter along slow-time axis=1, returning ONLY valid
    steady-state output pulses of shape (n_ranges, M - K + 1).
    """
    w = np.asarray(weights, dtype=np.complex128)
    if normalize:
        w = w / np.linalg.norm(w)
    n_ranges, m_pulses = cpi.shape
    k_taps = w.size
    if m_pulses < k_taps:
        raise ValueError(f"CPI pulse count ({m_pulses}) < FIR filter length ({k_taps}).")
    out_len = m_pulses - k_taps + 1
    out = np.zeros((n_ranges, out_len), dtype=np.complex128)
    # Causal convolution y[n] = sum_{k=0}^{K-1} w[k] * x[n - k] for n = K-1 .. M-1
    for k in range(k_taps):
        out += w[k] * cpi[:, (k_taps - 1 - k) : (m_pulses - k)]
    return out


def apply_iir_mti(
    cpi: np.ndarray,
    b: np.ndarray,
    a: np.ndarray,
    discard_transient: int = 0,
    normalize_rms: bool = True,
) -> np.ndarray:
    """
    Apply a recursive IIR MTI filter along slow-time axis=1, optionally discarding
    initial `discard_transient` pulses to remove step-scan clutter ringing.
    """
    b_use = np.asarray(b, dtype=np.float64).copy()
    if normalize_rms:
        u_ref = np.linspace(0.0, 1.0, 4096, endpoint=False)
        h_ref = iir_frequency_response(b_use, a, u_ref, normalize_rms=False)
        rms_gain = np.sqrt(np.mean(np.abs(h_ref) ** 2))
        b_use = b_use / max(rms_gain, 1e-15)

    filtered = signal.lfilter(b_use, a, cpi, axis=1)
    if discard_transient > 0:
        if discard_transient >= filtered.shape[1]:
            raise ValueError("discard_transient exceeds CPI pulse count.")
        filtered = filtered[:, discard_transient:]
    return filtered


def simulated_improvement_factor(
    sigma_f_t: float,
    weights: Optional[np.ndarray] = None,
    iir_ba: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    n_trials: int = 6000,
    n_pulses: int = 48,
    seed: int = 1234,
) -> Tuple[float, float]:
    """
    Monte Carlo estimation of Clutter Attenuation (CA_dB) and MTI Improvement Factor (IF_dB)
    over synthetic correlated Gaussian clutter realizations and uniform-Doppler targets.

    Returns
    -------
    if_db, ca_db : Tuple[float, float]
    """
    rng = np.random.default_rng(seed)
    pulse_times = np.arange(n_pulses, dtype=np.float64)
    clutter_in = synthesize_gaussian_clutter(
        n_ranges=n_trials,
        pulse_times_s=pulse_times,
        sigma_f_hz=sigma_f_t,
        mean_doppler_hz=0.0,
        cnr_db=40.0,
        noise_power=1.0,
        rng=rng,
    )
    # Random target Doppler uniformly distributed across [0, PRF)
    fd_rand = rng.uniform(0.0, 1.0, size=(n_trials, 1))
    phase_rand = rng.uniform(0.0, 2.0 * np.pi, size=(n_trials, 1))
    signal_in = np.exp(1j * (2.0 * np.pi * fd_rand * pulse_times[None, :] + phase_rand))

    p_c_in = float(np.mean(np.abs(clutter_in) ** 2))
    p_s_in = float(np.mean(np.abs(signal_in) ** 2))

    if weights is not None:
        clutter_out = apply_fir_mti(clutter_in, weights, normalize=False)
        signal_out = apply_fir_mti(signal_in, weights, normalize=False)
    elif iir_ba is not None:
        b, a = iir_ba
        # Discard initial poles ringing so steady-state IIR IF is measured cleanly
        n_discard = min(32, n_pulses - 8)
        clutter_out = apply_iir_mti(clutter_in, b, a, discard_transient=n_discard, normalize_rms=False)
        signal_out = apply_iir_mti(signal_in, b, a, discard_transient=n_discard, normalize_rms=False)
    else:
        raise ValueError("Provide either FIR `weights` or `iir_ba=(b, a)`.")

    p_c_out = float(np.mean(np.abs(clutter_out) ** 2))
    p_s_out = float(np.mean(np.abs(signal_out) ** 2))

    ca_lin = p_c_in / max(p_c_out, 1e-30)
    gain_s = p_s_out / max(p_s_in, 1e-30)
    if_lin = ca_lin * gain_s
    return 10.0 * np.log10(if_lin), 10.0 * np.log10(ca_lin)


def subclutter_visibility_db(
    if_db: float | np.ndarray,
    min_detectable_scnr_db: float = 13.0,
) -> float | np.ndarray:
    """
    Compute Subclutter Visibility (SCV in dB) from MTI Improvement Factor and required
    post-processing detection threshold D_0 (typically 13 dB for Pd=0.9, Pfa=1e-6):
        SCV_dB = IF_dB - D_0_dB
    """
    res = np.asarray(if_db, dtype=np.float64) - min_detectable_scnr_db
    return float(res) if np.ndim(if_db) == 0 else res
