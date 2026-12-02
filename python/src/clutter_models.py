"""
Realistic Radar Clutter, Target, and Coherent Processing Interval (CPI) Models.

Implements:
1. Temporally correlated complex Gaussian ground clutter (Gaussian PSD with internal motion sigma_v).
2. Moving weather / rain clutter with non-zero mean Doppler shift f_c and wider spectral spread.
3. Heavy-tailed sea clutter models:
   - Compound-Gaussian K-distribution (Gamma texture x correlated complex Gaussian speckle).
   - Correlated Weibull clutter via exact Memoryless Nonlinear Transformation (MNLT).
4. Complete Range-Pulse CPI scene synthesis with multiple moving targets and AWGN.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.special import gamma as gamma_func

LIGHT_SPEED_MPS: float = 299_792_458.0


@dataclass(frozen=True)
class RadarSystemParams:
    """Core coherent pulse-Doppler radar parameters."""

    fc_hz: float = 9.5e9       # Carrier frequency (Hz), default X-band 9.5 GHz
    prf_hz: float = 2000.0     # Nominal Pulse Repetition Frequency f_r (Hz)
    c_mps: float = LIGHT_SPEED_MPS

    @property
    def wavelength_m(self) -> float:
        """Radar carrier wavelength lambda = c / f_c (m)."""
        return self.c_mps / self.fc_hz

    @property
    def pri_s(self) -> float:
        """Nominal Pulse Repetition Interval T = 1 / PRF (s)."""
        return 1.0 / self.prf_hz

    @property
    def first_blind_speed_mps(self) -> float:
        """First uniform-PRI blind speed v_b1 = lambda * PRF / 2 (m/s)."""
        return 0.5 * self.wavelength_m * self.prf_hz

    def velocity_to_doppler(self, velocity_mps: float | np.ndarray) -> float | np.ndarray:
        """Convert radial velocity v (m/s) to two-way Doppler shift f_d = 2*v/lambda (Hz)."""
        return 2.0 * velocity_mps / self.wavelength_m

    def doppler_to_velocity(self, doppler_hz: float | np.ndarray) -> float | np.ndarray:
        """Convert two-way Doppler shift f_d (Hz) to radial velocity v = lambda*f_d/2 (m/s)."""
        return 0.5 * self.wavelength_m * doppler_hz

    def velocity_spread_to_sigma_f(self, sigma_v_mps: float) -> float:
        """Convert RMS internal clutter velocity spread sigma_v (m/s) to Doppler spread sigma_f (Hz)."""
        return 2.0 * sigma_v_mps / self.wavelength_m


@dataclass(frozen=True)
class ClutterSpec:
    """Parametric specification of a range-localized radar clutter component."""

    name: str
    cnr_db: float
    sigma_v_mps: float
    mean_velocity_mps: float = 0.0
    range_start: int = 0
    range_stop: Optional[int] = None
    distribution: str = "gaussian"  # 'gaussian', 'k', or 'weibull'
    shape_param: float = 2.0        # nu for K-distribution, k for Weibull


@dataclass(frozen=True)
class TargetSpec:
    """Point target specification within a Range-Pulse Coherent Processing Interval."""

    range_bin: int
    velocity_mps: float
    snr_per_pulse_db: float
    label: str = "Target"
    initial_phase_rad: float = 0.0


def gaussian_clutter_covariance(
    pulse_times_s: np.ndarray,
    sigma_f_hz: float,
    mean_doppler_hz: float = 0.0,
    power_linear: float = 1.0,
) -> np.ndarray:
    """
    Construct exact temporal covariance matrix R_c for Gaussian-PSD clutter.

    For clutter PSD:
        S_c(f) = (P_c / (sqrt(2*pi)*sigma_f)) * exp(-(f - f_c)^2 / (2*sigma_f^2))

    Inverse Fourier transform yields the autocorrelation at lag tau = tau_m - tau_n:
        R_c(tau) = P_c * exp(-2 * pi^2 * sigma_f^2 * tau^2) * exp(j * 2 * pi * f_c * tau)

    Parameters
    ----------
    pulse_times_s : np.ndarray
        1D array of slow-time transmit instants [tau_0, tau_1, ..., tau_{M-1}] in seconds.
    sigma_f_hz : float
        One-sided RMS Doppler spectral width sigma_f (Hz).
    mean_doppler_hz : float, optional
        Mean clutter Doppler centroid f_c (Hz), by default 0.0.
    power_linear : float, optional
        Total clutter power P_c (linear), by default 1.0.

    Returns
    -------
    np.ndarray
        Complex Hermitian Toeplitz (for uniform PRI) or general Hermitian covariance (M, M).
    """
    t = np.asarray(pulse_times_s, dtype=np.float64)
    tau_matrix = t[:, None] - t[None, :]
    envelope = np.exp(-2.0 * (np.pi ** 2) * (sigma_f_hz ** 2) * (tau_matrix ** 2))
    phase = np.exp(1j * 2.0 * np.pi * mean_doppler_hz * tau_matrix)
    return power_linear * envelope * phase


def _correlated_complex_normal(
    n_realizations: int,
    cov_matrix: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Draw n_realizations complex circular Gaussian vectors with covariance cov_matrix.

    Uses Hermitian eigendecomposition with eigenvalue clamping so near-singular
    high-correlation clutter matrices (very narrow sigma_f*T) remain numerically stable.
    """
    m_pulses = cov_matrix.shape[0]
    evals, evecs = np.linalg.eigh(cov_matrix)
    evals_clamped = np.maximum(evals, 0.0)
    sqrt_cov = evecs * np.sqrt(evals_clamped)[None, :]
    z_white = (
        rng.standard_normal((n_realizations, m_pulses))
        + 1j * rng.standard_normal((n_realizations, m_pulses))
    ) / np.sqrt(2.0)
    return z_white @ sqrt_cov.T


def synthesize_gaussian_clutter(
    n_ranges: int,
    pulse_times_s: np.ndarray,
    sigma_f_hz: float,
    mean_doppler_hz: float = 0.0,
    cnr_db: float = 40.0,
    noise_power: float = 1.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Synthesize correlated complex Gaussian ground or weather clutter of shape (n_ranges, M).
    """
    if rng is None:
        rng = np.random.default_rng(42)
    clutter_power = noise_power * (10.0 ** (cnr_db / 10.0))
    cov = gaussian_clutter_covariance(
        pulse_times_s=pulse_times_s,
        sigma_f_hz=sigma_f_hz,
        mean_doppler_hz=mean_doppler_hz,
        power_linear=clutter_power,
    )
    return _correlated_complex_normal(n_ranges, cov, rng)


def synthesize_k_distributed_clutter(
    n_ranges: int,
    pulse_times_s: np.ndarray,
    sigma_f_hz: float,
    shape_nu: float = 1.5,
    mean_doppler_hz: float = 0.0,
    cnr_db: float = 30.0,
    noise_power: float = 1.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Synthesize heavy-tailed compound-Gaussian K-distributed sea clutter.

    Model: c[r, m] = sqrt(tau_r) * g[r, m], where:
      - tau_r ~ Gamma(shape=nu, scale=1/nu) has unit mean E[tau_r] = 1 and
        controls spatial amplitude spikiness (smaller nu -> heavier tail).
      - g[r, m] is temporally correlated circular complex Gaussian speckle over a CPI.
    """
    if shape_nu <= 0.0:
        raise ValueError("K-distribution shape parameter shape_nu must be > 0.")
    if rng is None:
        rng = np.random.default_rng(42)
    speckle = synthesize_gaussian_clutter(
        n_ranges=n_ranges,
        pulse_times_s=pulse_times_s,
        sigma_f_hz=sigma_f_hz,
        mean_doppler_hz=mean_doppler_hz,
        cnr_db=cnr_db,
        noise_power=noise_power,
        rng=rng,
    )
    texture = rng.gamma(shape=shape_nu, scale=1.0 / shape_nu, size=(n_ranges, 1))
    return np.sqrt(texture) * speckle


def synthesize_weibull_clutter(
    n_ranges: int,
    pulse_times_s: np.ndarray,
    sigma_f_hz: float,
    shape_k: float = 1.4,
    mean_doppler_hz: float = 0.0,
    cnr_db: float = 30.0,
    noise_power: float = 1.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Synthesize temporally correlated Weibull sea clutter via Memoryless Nonlinear
    Transformation (MNLT) of a unit-variance correlated complex Gaussian process.

    For unit-variance complex normal z, u = |z| is Rayleigh with E[u^2] = 1 and
    survival function exp(-u^2). Mapping r = b * u^(2/k) yields a Weibull(k, b)
    envelope; choosing b = 1 / sqrt(Gamma(1 + 2/k)) enforces unit second moment E[r^2] = 1.
    Note that k = 2.0 reduces identically to Rayleigh-envelope Gaussian clutter.
    """
    if shape_k <= 0.0:
        raise ValueError("Weibull shape parameter shape_k must be > 0.")
    if rng is None:
        rng = np.random.default_rng(42)

    clutter_power = noise_power * (10.0 ** (cnr_db / 10.0))
    cov_unit = gaussian_clutter_covariance(
        pulse_times_s=pulse_times_s,
        sigma_f_hz=sigma_f_hz,
        mean_doppler_hz=mean_doppler_hz,
        power_linear=1.0,
    )
    z = _correlated_complex_normal(n_ranges, cov_unit, rng)
    u = np.abs(z)
    phase_unit = np.where(u > 1e-15, z / np.maximum(u, 1e-15), 1.0 + 0.0j)

    scale_b = 1.0 / np.sqrt(gamma_func(1.0 + 2.0 / shape_k))
    weibull_env = np.sqrt(clutter_power) * scale_b * (u ** (2.0 / shape_k))
    return weibull_env * phase_unit


def synthesize_radar_cpi(
    radar: RadarSystemParams,
    n_ranges: int,
    n_pulses: int,
    clutter_specs: List[ClutterSpec],
    targets: List[TargetSpec],
    noise_power: float = 1.0,
    pulse_times_s: Optional[np.ndarray] = None,
    seed: int = 2026,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    Synthesize a complete (n_ranges, n_pulses) Coherent Processing Interval (CPI).

    Returns
    -------
    cpi : np.ndarray
        Composite complex baseband radar return x[r, m] of shape (n_ranges, n_pulses).
    components : Dict[str, np.ndarray]
        Dictionary with 'targets', 'clutter', 'noise', 'pulse_times_s', and individual
        clutter layers keyed by `spec.name` for exact SINR/SCNR truth evaluation.
    """
    rng = np.random.default_rng(seed)
    if pulse_times_s is None:
        pulse_times_s = np.arange(n_pulses, dtype=np.float64) * radar.pri_s
    else:
        pulse_times_s = np.asarray(pulse_times_s, dtype=np.float64)
        if pulse_times_s.shape[0] != n_pulses:
            raise ValueError("pulse_times_s length must match n_pulses.")

    noise = np.sqrt(noise_power / 2.0) * (
        rng.standard_normal((n_ranges, n_pulses))
        + 1j * rng.standard_normal((n_ranges, n_pulses))
    )
    clutter_total = np.zeros((n_ranges, n_pulses), dtype=np.complex128)
    components: Dict[str, np.ndarray] = {}

    for spec in clutter_specs:
        r0 = max(0, spec.range_start)
        r1 = n_ranges if spec.range_stop is None else min(n_ranges, spec.range_stop)
        n_seg = r1 - r0
        if n_seg <= 0:
            continue

        sigma_f = radar.velocity_spread_to_sigma_f(spec.sigma_v_mps)
        f_mean = float(radar.velocity_to_doppler(spec.mean_velocity_mps))
        dist = spec.distribution.lower()

        layer = np.zeros((n_ranges, n_pulses), dtype=np.complex128)
        if dist == "gaussian":
            seg = synthesize_gaussian_clutter(
                n_ranges=n_seg,
                pulse_times_s=pulse_times_s,
                sigma_f_hz=sigma_f,
                mean_doppler_hz=f_mean,
                cnr_db=spec.cnr_db,
                noise_power=noise_power,
                rng=rng,
            )
        elif dist == "k":
            seg = synthesize_k_distributed_clutter(
                n_ranges=n_seg,
                pulse_times_s=pulse_times_s,
                sigma_f_hz=sigma_f,
                shape_nu=spec.shape_param,
                mean_doppler_hz=f_mean,
                cnr_db=spec.cnr_db,
                noise_power=noise_power,
                rng=rng,
            )
        elif dist == "weibull":
            seg = synthesize_weibull_clutter(
                n_ranges=n_seg,
                pulse_times_s=pulse_times_s,
                sigma_f_hz=sigma_f,
                shape_k=spec.shape_param,
                mean_doppler_hz=f_mean,
                cnr_db=spec.cnr_db,
                noise_power=noise_power,
                rng=rng,
            )
        else:
            raise ValueError(f"Unsupported clutter distribution: {spec.distribution}")

        layer[r0:r1, :] = seg
        clutter_total += layer
        components[spec.name] = layer

    target_layer = np.zeros((n_ranges, n_pulses), dtype=np.complex128)
    for tgt in targets:
        if not (0 <= tgt.range_bin < n_ranges):
            raise ValueError(f"Target range_bin {tgt.range_bin} out of [0, {n_ranges}).")
        amp = np.sqrt(noise_power * (10.0 ** (tgt.snr_per_pulse_db / 10.0)))
        fd_hz = float(radar.velocity_to_doppler(tgt.velocity_mps))
        steering = np.exp(1j * (2.0 * np.pi * fd_hz * pulse_times_s + tgt.initial_phase_rad))
        target_layer[tgt.range_bin, :] += amp * steering

    cpi = target_layer + clutter_total + noise
    components["targets"] = target_layer
    components["clutter"] = clutter_total
    components["noise"] = noise
    components["pulse_times_s"] = pulse_times_s
    return cpi, components
