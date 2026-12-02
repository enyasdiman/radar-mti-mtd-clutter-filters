"""
Radar MTI & MTD Clutter Rejection Filter Suite.

Modules
-------
clutter_models : Correlated Gaussian ground/weather clutter, K/Weibull sea clutter, CPI synthesis.
mti_filters    : Binomial FIR delay-line cancellers, eigen/Wiener MTI, Butterworth/Chebyshev IIR MTI.
staggered_pri  : Multi-PRT staggered PRI MTI filter design and blind-speed analysis.
mtd_processor  : Clutter-locked adaptive MTI and Chebyshev-weighted MTD Doppler filter bank.
"""

from .clutter_models import (
    ClutterSpec,
    TargetSpec,
    RadarSystemParams,
    gaussian_clutter_covariance,
    synthesize_gaussian_clutter,
    synthesize_k_distributed_clutter,
    synthesize_weibull_clutter,
    synthesize_radar_cpi,
)
from .mti_filters import (
    binomial_canceller_weights,
    optimal_eigen_canceller,
    wiener_mti_weights,
    design_iir_mti,
    fir_frequency_response,
    iir_frequency_response,
    theoretical_fir_improvement_factor,
    asymptotic_binomial_if_db,
    theoretical_iir_improvement_factor,
    simulated_improvement_factor,
    apply_fir_mti,
    apply_iir_mti,
)
from .staggered_pri import (
    uniform_blind_speeds,
    staggered_first_blind_speed,
    generate_staggered_pulse_times,
    design_staggered_mti_weights,
    staggered_velocity_response,
    staggered_improvement_factor,
)
from .mtd_processor import (
    estimate_clutter_doppler_pulse_pair,
    clutter_locked_mti,
    adaptive_dual_clutter_mti,
    mtd_filter_bank_response,
    apply_mtd_filter_bank,
    compute_cpi_scnr_db,
)

__all__ = [
    "ClutterSpec",
    "TargetSpec",
    "RadarSystemParams",
    "gaussian_clutter_covariance",
    "synthesize_gaussian_clutter",
    "synthesize_k_distributed_clutter",
    "synthesize_weibull_clutter",
    "synthesize_radar_cpi",
    "binomial_canceller_weights",
    "optimal_eigen_canceller",
    "wiener_mti_weights",
    "design_iir_mti",
    "fir_frequency_response",
    "iir_frequency_response",
    "theoretical_fir_improvement_factor",
    "asymptotic_binomial_if_db",
    "theoretical_iir_improvement_factor",
    "simulated_improvement_factor",
    "apply_fir_mti",
    "apply_iir_mti",
    "uniform_blind_speeds",
    "staggered_first_blind_speed",
    "generate_staggered_pulse_times",
    "design_staggered_mti_weights",
    "staggered_velocity_response",
    "staggered_improvement_factor",
    "estimate_clutter_doppler_pulse_pair",
    "clutter_locked_mti",
    "adaptive_dual_clutter_mti",
    "mtd_filter_bank_response",
    "apply_mtd_filter_bank",
    "compute_cpi_scnr_db",
]
