"""
Blind Speed Analysis and Multi-PRT Staggered PRI MTI Filter Design.

Implements:
- Uniform PRI blind speed analysis: v_b,n = n * lambda * PRF / 2.
- Multi-PRT Staggered PRI timing generation (e.g., 4-PRI stagger ratios 25:30:27:31).
- Exact first true blind speed ratio N_stag / gcd(k_1, ..., k_P) / P.
- Fixed binomial and time-varying zero-velocity-nulling FIR weights on staggered intervals:
    * Standard binomial weights [1, -2, 1] or [1, -3, 3, -1] (DC null preserved, first
      derivative slightly degraded by unequal intervals -> classic stagger IF loss).
    * Time-varying polynomial-annihilating staggered weights satisfying
      sum_m w_m = 0, sum_m w_m * tau_m = 0, ..., eliminating clutter slope error while
      removing early blind speeds!
- Phase-averaged velocity frequency response |H(v)|^2 across stagger phases and exact
  phase-averaged clutter Improvement Factor on staggered PRI trains.
"""

from __future__ import annotations

from functools import reduce
from math import gcd
from typing import Sequence, Tuple

import numpy as np

from .clutter_models import RadarSystemParams
from .mti_filters import binomial_canceller_weights, theoretical_fir_improvement_factor


def uniform_blind_speeds(radar: RadarSystemParams, n_harmonics: int = 5) -> np.ndarray:
    """
    Return the first `n_harmonics` positive blind speeds (m/s) for uniform PRI:
        v_{b,n} = n * (lambda * PRF / 2),   n = 1, 2, ..., n_harmonics
    """
    harmonics = np.arange(1, n_harmonics + 1, dtype=np.float64)
    return harmonics * radar.first_blind_speed_mps


def staggered_first_blind_speed(
    radar: RadarSystemParams,
    stagger_ratios: Sequence[int],
) -> Tuple[float, float]:
    """
    Compute the first true blind speed (m/s) and expansion factor for integer stagger
    ratios [k_0, k_1, ..., k_{P-1}] whose average inter-pulse interval equals T_avg = 1 / PRF.

    With T_p = T_avg * (k_p / k_bar), where k_bar = (1/P) * sum_p k_p, a Doppler shift f_d
    produces an integer number of 2*pi phase rotations across EVERY inter-pulse interval T_p
    if and only if f_d * T_p is an integer for all p. Dividing by g = gcd(k_0, ..., k_{P-1}),
    the first non-zero simultaneous alias occurs at:
        f_{b,stag} / PRF = k_bar / g  ==>  v_{b,stag} = (k_bar / g) * v_{b,uniform}

    For 25:30:27:31 (P=4, sum=113, gcd=1): expansion factor = 113 / 4 = 28.25x!

    Returns
    -------
    v_blind_stag_mps, expansion_ratio : Tuple[float, float]
    """
    ratios = [int(r) for r in stagger_ratios]
    if len(ratios) < 2 or any(r <= 0 for r in ratios):
        raise ValueError("stagger_ratios must contain at least 2 positive integers.")
    common_gcd = reduce(gcd, ratios)
    k_bar = float(sum(ratios)) / len(ratios)
    expansion_ratio = k_bar / float(common_gcd)
    return expansion_ratio * radar.first_blind_speed_mps, expansion_ratio


def generate_staggered_pulse_times(
    n_pulses: int,
    avg_pri_s: float,
    stagger_ratios: Sequence[int] = (25, 30, 27, 31),
    start_phase: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate transmit pulse timestamps tau[0..n_pulses-1] and inter-pulse intervals T[0..n_pulses-2]
    for a cyclic multi-PRT stagger sequence with mean PRI equal to `avg_pri_s`.
    """
    ratios = np.asarray(stagger_ratios, dtype=np.float64)
    p_len = ratios.size
    t_unit = avg_pri_s / np.mean(ratios)
    idx = (np.arange(max(n_pulses - 1, 0)) + start_phase) % p_len
    intervals = ratios[idx] * t_unit
    pulse_times = np.zeros(n_pulses, dtype=np.float64)
    if n_pulses > 1:
        pulse_times[1:] = np.cumsum(intervals)
    return pulse_times, intervals


def design_staggered_mti_weights(
    local_pulse_times_s: np.ndarray,
    method: str = "time_varying",
) -> np.ndarray:
    """
    Design K-tap FIR MTI canceller weights for non-uniformly spaced pulse times
    tau_0 < tau_1 < ... < tau_{K-1} (order N = K - 1).

    Methods
    -------
    - 'binomial': Fixed uniform-PRI binomial weights (-1)^k C(N, k), normalized to unit L2 norm.
      Eliminates DC (sum w_k = 0) and removes blind speeds, but exhibits first-derivative
      clutter leakage when T_1 != T_2.
    - 'time_varying': Exact Vandermonde polynomial-annihilating weights solving:
          sum_{k=0}^{K-1} w_k * (tau_k - tau_0)^m = 0   for m = 0, 1, ..., K-2
      with ||w||_2 = 1. Places an exact (K-1)-th order zero at f_d = 0 Hz regardless of PRI
      stagger asymmetry, dramatically recovering deep clutter Improvement Factor!
    """
    t = np.asarray(local_pulse_times_s, dtype=np.float64)
    k_taps = t.size
    if k_taps < 2:
        raise ValueError("At least 2 pulse times are required for an MTI canceller.")
    order = k_taps - 1

    if method == "binomial":
        return binomial_canceller_weights(order, normalize=True)

    if method == "time_varying":
        dt = t - t[0]
        dt_scale = np.max(np.abs(dt))
        dt_norm = dt / max(dt_scale, 1e-15)
        # Build (K-1) x K Vandermonde constraint matrix V[m, k] = dt_norm[k]^m for m=0..K-2
        v_mat = np.vstack([dt_norm ** m for m in range(order)])
        # Nullspace of V of dimension 1 gives the unique unit-norm weight vector
        _, _, vh = np.linalg.svd(v_mat, full_matrices=True)
        w = vh[-1, :].copy()
        if w[0] < 0:
            w = -w
        return w / np.linalg.norm(w)

    raise ValueError(f"Unsupported staggered weight design method: '{method}'.")


def staggered_velocity_response(
    radar: RadarSystemParams,
    velocities_mps: np.ndarray,
    stagger_ratios: Sequence[int] = (25, 30, 27, 31),
    canceller_order: int = 2,
    method: str = "binomial",
) -> np.ndarray:
    """
    Compute phase-averaged power transfer response (in dB, normalized to 0 dB mean gain)
    of an N-stage staggered-PRI MTI canceller across radial velocities `velocities_mps`.

    For a cyclic P-PRI stagger sequence, each output sample cyclically uses one of P local
    inter-pulse spacing subsets; averaging |H_p(v)|^2 over p = 0..P-1 gives the true
    expected target power gain across a CPI.
    """
    v = np.asarray(velocities_mps, dtype=np.float64)
    fd_hz = radar.velocity_to_doppler(v)
    p_phases = len(stagger_ratios)
    k_taps = canceller_order + 1

    power_accum = np.zeros_like(v, dtype=np.float64)
    for phase_idx in range(p_phases):
        t_local, _ = generate_staggered_pulse_times(
            n_pulses=k_taps,
            avg_pri_s=radar.pri_s,
            stagger_ratios=stagger_ratios,
            start_phase=phase_idx,
        )
        w = design_staggered_mti_weights(t_local, method=method)
        # w is already unit L2 norm -> mean power over infinite bandwidth is 1.0
        resp_p = np.exp(-1j * 2.0 * np.pi * fd_hz[:, None] * t_local[None, :]) @ w
        power_accum += np.abs(resp_p) ** 2

    mean_power = power_accum / float(p_phases)
    return 10.0 * np.log10(np.maximum(mean_power, 1e-12))


def staggered_improvement_factor(
    sigma_f_t_avg: float | np.ndarray,
    stagger_ratios: Sequence[int] = (25, 30, 27, 31),
    canceller_order: int = 2,
    method: str = "binomial",
) -> float | np.ndarray:
    """
    Compute exact phase-averaged MTI Improvement Factor (in dB) for a staggered-PRI
    FIR canceller against Gaussian-PSD clutter parameterized by sigma_f * T_avg.
    """
    p_phases = len(stagger_ratios)
    k_taps = canceller_order + 1
    s_arr = np.atleast_1d(np.asarray(sigma_f_t_avg, dtype=np.float64))

    # Accumulate output clutter-to-signal ratio across the P cyclic filter phases
    inv_if_accum = np.zeros_like(s_arr, dtype=np.float64)
    for phase_idx in range(p_phases):
        t_norm, _ = generate_staggered_pulse_times(
            n_pulses=k_taps,
            avg_pri_s=1.0,
            stagger_ratios=stagger_ratios,
            start_phase=phase_idx,
        )
        w = design_staggered_mti_weights(t_norm, method=method)
        if_p_db = np.atleast_1d(
            theoretical_fir_improvement_factor(w, s_arr, pulse_times_norm=t_norm)
        )
        inv_if_accum += 10.0 ** (-if_p_db / 10.0)

    if_avg_db = -10.0 * np.log10(np.maximum(inv_if_accum / float(p_phases), 1e-30))
    if np.ndim(sigma_f_t_avg) == 0:
        return float(if_avg_db[0])
    return if_avg_db
