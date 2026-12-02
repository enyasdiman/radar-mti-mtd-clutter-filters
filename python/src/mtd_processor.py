"""
Clutter-Locked Adaptive MTI and Moving Target Detector (MTD) Narrowband Doppler Filter Bank.

Implements:
1. Pulse-pair autocorrelation Doppler centroid estimator for moving weather/platform clutter.
2. Phase-compensated Clutter-Locked Adaptive MTI (single moving clutter source) and
   Range-Adaptive Dual-Notch Clutter-Locked MTI (simultaneously suppressing stationary
   +45 dB ground clutter and range-localized moving +25 dB weather/rain clutter).
3. Chebyshev-weighted (-45 dB sidelobe) M-point MTD Narrowband Doppler Filter Bank with
   optional zero-Doppler residual clutter mask.
4. Rigorous Range-Doppler SCNR and SCNR-gain evaluation.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from scipy.signal import windows


def estimate_clutter_doppler_pulse_pair(
    cpi_segment: np.ndarray,
    pri_s: float = 1.0,
) -> float:
    """
    Estimate mean clutter Doppler centroid f_c (Hz) from slow-time lag-1 autocorrelation
    (classic Rummler pulse-pair estimator):
        R_hat(1) = sum_{r, m} x*[r, m] * x[r, m+1]
        f_hat_c  = angle(R_hat(1)) / (2 * pi * T)
    """
    if cpi_segment.shape[1] < 2:
        raise ValueError("At least 2 pulses required for pulse-pair Doppler estimation.")
    r1 = np.sum(np.conj(cpi_segment[:, :-1]) * cpi_segment[:, 1:])
    return float(np.angle(r1) / (2.0 * np.pi * pri_s))


def clutter_locked_mti(
    cpi: np.ndarray,
    pri_s: float = 1.0,
    canceller_order: int = 2,
    known_doppler_hz: Optional[float] = None,
) -> Tuple[np.ndarray, float]:
    """
    Phase-compensated Clutter-Locked MTI filter for moving clutter (weather or platform motion).

    1. Estimates mean clutter Doppler f_hat_c via pulse-pair autocorrelation (unless provided).
    2. Phase-rotates slow-time samples by exp(-j 2*pi f_hat_c m T) to shift moving clutter to DC.
    3. Applies unit-norm N-stage binomial MTI canceller.
    4. Counter-rotates output back to true target Doppler reference frame so downstream
       Doppler filter bank bins correspond to true physical radial velocities!
    """
    from .mti_filters import apply_fir_mti, binomial_canceller_weights

    f_est = (
        float(known_doppler_hz)
        if known_doppler_hz is not None
        else estimate_clutter_doppler_pulse_pair(cpi, pri_s=pri_s)
    )
    n_ranges, m_pulses = cpi.shape
    m_idx = np.arange(m_pulses, dtype=np.float64)
    derotate = np.exp(-1j * 2.0 * np.pi * f_est * pri_s * m_idx)
    cpi_shifted = cpi * derotate[None, :]

    w = binomial_canceller_weights(canceller_order, normalize=True)
    mti_shifted = apply_fir_mti(cpi_shifted, w, normalize=True)

    # Restore original Doppler frequency axis on valid output indices [order .. M-1]
    m_out_idx = np.arange(canceller_order, m_pulses, dtype=np.float64)
    rerotate = np.exp(1j * 2.0 * np.pi * f_est * pri_s * m_out_idx)
    mti_out = mti_shifted * rerotate[None, :]
    return mti_out, f_est


def adaptive_dual_clutter_mti(
    cpi: np.ndarray,
    pri_s: float = 1.0,
    ground_order: int = 3,
    weather_order: int = 2,
    range_window: int = 16,
    weather_cnr_threshold_db: float = 8.0,
    noise_power: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Two-stage Range-Adaptive Clutter-Locked MTI processor:
      Stage 1: Fixed stationary ground-clutter binomial canceller (order `ground_order`)
               suppresses strong zero-Doppler terrain returns (+45 dB CNR).
      Stage 2: Sliding-range-window pulse-pair detector estimates residual moving clutter
               power and Doppler centroid f_weather(r). In range gates where residual
               correlated clutter exceeds `weather_cnr_threshold_db` above thermal noise,
               cascades a clutter-locked complex FIR notch (1 - exp(j*2*pi*f_w*T)*z^{-1})^K;
               otherwise applies a unit-gain phase-aligned pass-through / DC-preserving tap
               vector of identical length so range-pulse alignment is exact across the CPI.

    Returns
    -------
    cpi_mti : np.ndarray
        Clutter-suppressed slow-time data of shape (n_ranges, M - ground_order - weather_order).
    f_weather_est_hz : np.ndarray
        Estimated residual moving-clutter Doppler frequency (Hz) per range gate.
    """
    from .mti_filters import apply_fir_mti, binomial_canceller_weights

    # Stage 1: Stationary ground clutter suppression
    w_ground = binomial_canceller_weights(ground_order, normalize=True)
    stage1 = apply_fir_mti(cpi, w_ground, normalize=True)

    n_ranges, m1 = stage1.shape
    out_len = m1 - weather_order
    if out_len < 4:
        raise ValueError("Insufficient pulses remaining after dual MTI stages.")

    cpi_out = np.zeros((n_ranges, out_len), dtype=np.complex128)
    f_est_profile = np.zeros(n_ranges, dtype=np.float64)
    half_win = max(range_window // 2, 1)
    power_thresh = noise_power * (10.0 ** (weather_cnr_threshold_db / 10.0))

    for r in range(n_ranges):
        # Use local neighbor cells (excluding cell-under-test guard [r-1 : r+2]) so a
        # strong point target is NEVER self-notched by the weather clutter estimator!
        r_lo = max(0, r - half_win)
        r_hi = min(n_ranges, r + half_win + 1)
        guard_mask = np.ones(r_hi - r_lo, dtype=bool)
        for g in range(max(r - 1, r_lo), min(r + 2, r_hi)):
            guard_mask[g - r_lo] = False

        patch = stage1[r_lo:r_hi, :][guard_mask]
        if patch.shape[0] == 0:
            patch = stage1[r_lo:r_hi, :]

        r0_power = float(np.mean(np.abs(patch) ** 2))
        r1_corr = np.mean(np.conj(patch[:, :-1]) * patch[:, 1:])
        corr_coeff = np.abs(r1_corr) / max(r0_power, 1e-15)

        if r0_power > power_thresh and corr_coeff > 0.35:
            f_w = float(np.angle(r1_corr) / (2.0 * np.pi * pri_s))
            f_est_profile[r] = f_w
            z0 = np.exp(1j * 2.0 * np.pi * f_w * pri_s)
            # Construct causal complex notch H(z) = (1 - z0 * z^{-1})^{weather_order}
            # In causal convolution y[n] = sum_{k=0}^K w[k] x[n - k]:
            w_single = np.array([1.0 + 0.0j, -z0], dtype=np.complex128)
            w_notch = w_single.copy()
            for _ in range(weather_order - 1):
                w_notch = np.convolve(w_notch, w_single)
            w_notch = w_notch / np.linalg.norm(w_notch)
        else:
            # Delay-matched unit-gain pass-through (zero-latency aligned at latest pulse)
            w_notch = np.zeros(weather_order + 1, dtype=np.complex128)
            w_notch[0] = 1.0 + 0.0j

        for k in range(weather_order + 1):
            cpi_out[r, :] += w_notch[k] * stage1[r, (weather_order - k) : (m1 - k)]

    return cpi_out, f_est_profile


def mtd_filter_bank_weights(
    m_filters: int = 16,
    sidelobe_atten_db: float = 45.0,
) -> np.ndarray:
    """
    Construct the (m_filters, m_filters) Chebyshev-weighted MTD Doppler filter bank matrix.

    Row k has impulse-response / inner-product weights:
        w_k[n] = chebwin[n] * exp(-j * 2 * pi * k * n / M) / ||chebwin||_2
    so white thermal noise produces unit variance (0 dB) in every Doppler channel.
    """
    if m_filters < 4:
        raise ValueError("m_filters must be >= 4.")
    win = windows.chebwin(m_filters, at=sidelobe_atten_db, sym=True)
    win_norm = win / np.linalg.norm(win)
    n_idx = np.arange(m_filters, dtype=np.float64)
    k_idx = np.arange(m_filters, dtype=np.float64)
    dft_basis = np.exp(-1j * 2.0 * np.pi * k_idx[:, None] * n_idx[None, :] / float(m_filters))
    return dft_basis * win_norm[None, :]


def mtd_filter_bank_response(
    m_filters: int = 16,
    sidelobe_atten_db: float = 45.0,
    n_freq: int = 4096,
    cascade_mti_order: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Evaluate dense magnitude frequency responses (in dB, normalized to 0 dB peak per filter
    when standalone, or including cascaded MTI envelope when `cascade_mti_order` is given)
    for all M channels across normalized Doppler f_d / PRF in [-0.5, 0.5).

    Returns
    -------
    norm_doppler : np.ndarray of shape (n_freq,)
    responses_db : np.ndarray of shape (m_filters, n_freq)
    """
    from .mti_filters import binomial_canceller_weights, fir_frequency_response

    norm_doppler = np.linspace(-0.5, 0.5, n_freq, endpoint=False)
    win = windows.chebwin(m_filters, at=sidelobe_atten_db, sym=True)
    win_coherent = win / np.sum(win)  # 0 dB coherent peak gain per channel
    n_idx = np.arange(m_filters, dtype=np.float64)

    # Shift channel centers so bin k in 0..M-1 spans [-0.5, 0.5) via fftshift ordering
    k_bins = np.fft.fftshift(np.arange(m_filters))
    f_centers = np.where(k_bins >= m_filters / 2, (k_bins - m_filters) / m_filters, k_bins / m_filters)

    responses = np.empty((m_filters, n_freq), dtype=np.float64)
    for ch_idx, fc in enumerate(f_centers):
        w_ch = win_coherent * np.exp(1j * 2.0 * np.pi * fc * n_idx)
        h_ch = np.exp(-1j * 2.0 * np.pi * norm_doppler[:, None] * n_idx[None, :]) @ w_ch
        responses[ch_idx, :] = np.abs(h_ch)

    if cascade_mti_order is not None and cascade_mti_order >= 1:
        w_mti = binomial_canceller_weights(cascade_mti_order, normalize=True)
        h_mti = np.abs(fir_frequency_response(w_mti, norm_doppler, normalize_rms=True))
        responses *= h_mti[None, :]

    responses_db = 20.0 * np.log10(np.maximum(responses, 1e-6))
    return norm_doppler, responses_db


def apply_mtd_filter_bank(
    cpi_mti: np.ndarray,
    n_fft: Optional[int] = None,
    sidelobe_atten_db: float = 45.0,
    zero_doppler_notch_bins: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply Chebyshev-weighted MTD Narrowband Doppler Filter Bank along slow-time axis=1,
    returning fftshifted Range-Doppler complex map (f_d / PRF in [-0.5, 0.5)).

    Normalized by ||chebwin||_2 so unit-variance AWGN remains 0 dB per Range-Doppler cell,
    while a coherent target gains 10*log10((sum w)^2 / sum(w^2)) dB (~10*log10(M) - 1.3 dB).

    Parameters
    ----------
    cpi_mti : np.ndarray
        Input (n_ranges, m_pulses) slow-time matrix (either raw CPI or MTI output).
    n_fft : int, optional
        Number of Doppler bins (>= m_pulses). Defaults to m_pulses (exact M-point bank).
    sidelobe_atten_db : float
        Chebyshev sidelobe level in dB (default 45.0 dB).
    zero_doppler_notch_bins : int
        Half-width of optional hard zero-Doppler clutter blanking mask around bin M//2.

    Returns
    -------
    rd_map : np.ndarray of shape (n_ranges, n_fft)
    doppler_norm_axis : np.ndarray of shape (n_fft,) in [-0.5, 0.5)
    """
    n_ranges, m_pulses = cpi_mti.shape
    m_fft = m_pulses if n_fft is None else max(int(n_fft), m_pulses)

    win = windows.chebwin(m_pulses, at=sidelobe_atten_db, sym=True)
    win_norm = win / np.linalg.norm(win)

    weighted = cpi_mti * win_norm[None, :]
    rd_map = np.fft.fftshift(np.fft.fft(weighted, n=m_fft, axis=1), axes=1)

    if zero_doppler_notch_bins > 0:
        dc_idx = m_fft // 2
        lo = max(0, dc_idx - zero_doppler_notch_bins + 1)
        hi = min(m_fft, dc_idx + zero_doppler_notch_bins)
        rd_map[:, lo:hi] *= 1e-4

    doppler_norm_axis = (np.arange(m_fft, dtype=np.float64) - (m_fft // 2)) / float(m_fft)
    return rd_map, doppler_norm_axis


def compute_cpi_scnr_db(
    target_only_data: np.ndarray,
    clutter_plus_noise_data: np.ndarray,
    target_range_bin: int,
    peak_doppler_mode: bool = False,
) -> float:
    """
    Compute exact Ground-Truth Signal-to-Clutter-plus-Noise Ratio (SCNR in dB) for a
    target at `target_range_bin`.

    - If `peak_doppler_mode=False` (slow-time domain before/after MTI):
      SCNR = mean_m |s[r_t, m]|^2 / mean_m |c_n[r_t, m]|^2.
    - If `peak_doppler_mode=True` (Range-Doppler MTD output):
      Evaluates SCNR in the target's peak Doppler filter channel k* = argmax_k |S[r_t, k]|^2
      against the local clutter-plus-noise background in channel k* (or across local range
      cells to avoid single-sample statistical variance).
    """
    if not peak_doppler_mode:
        p_sig = float(np.mean(np.abs(target_only_data[target_range_bin, :]) ** 2))
        p_cn = float(np.mean(np.abs(clutter_plus_noise_data[target_range_bin, :]) ** 2))
        return 10.0 * np.log10(p_sig / max(p_cn, 1e-30))

    sig_row = np.abs(target_only_data[target_range_bin, :]) ** 2
    k_peak = int(np.argmax(sig_row))
    p_sig = float(sig_row[k_peak])

    # Average interference power in the target's Doppler filter over a local 9-bin range neighborhood
    r0 = max(0, target_range_bin - 4)
    r1 = min(clutter_plus_noise_data.shape[0], target_range_bin + 5)
    p_cn = float(np.mean(np.abs(clutter_plus_noise_data[r0:r1, k_peak]) ** 2))
    return 10.0 * np.log10(p_sig / max(p_cn, 1e-30))
