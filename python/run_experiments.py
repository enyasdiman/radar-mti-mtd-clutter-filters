"""Reproduce all MTI, Staggered-PRI, and MTD clutter-suppression experiments and 300-DPI figures.

Usage (from repo root):
    python python/run_experiments.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from python.src import (  # noqa: E402
    ClutterSpec,
    RadarSystemParams,
    TargetSpec,
    adaptive_dual_clutter_mti,
    apply_fir_mti,
    apply_mtd_filter_bank,
    asymptotic_binomial_if_db,
    binomial_canceller_weights,
    compute_cpi_scnr_db,
    design_iir_mti,
    fir_frequency_response,
    gaussian_clutter_covariance,
    iir_frequency_response,
    mtd_filter_bank_response,
    optimal_eigen_canceller,
    simulated_improvement_factor,
    staggered_first_blind_speed,
    staggered_improvement_factor,
    staggered_velocity_response,
    synthesize_radar_cpi,
    theoretical_fir_improvement_factor,
    theoretical_iir_improvement_factor,
    uniform_blind_speeds,
)
from python.src.mti_filters import subclutter_visibility_db  # noqa: E402

FIG_DIR = ROOT / "docs" / "figures"
RES_DIR = ROOT / "results"
FIG_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.grid": True,
        "grid.alpha": 0.30,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
    }
)
DPI = 300


def db20(x: np.ndarray, floor_db: float = -80.0) -> np.ndarray:
    return np.maximum(20.0 * np.log10(np.abs(x) + 1e-30), floor_db)


def db10_pow(x: np.ndarray, floor_db: float = -40.0) -> np.ndarray:
    return np.maximum(10.0 * np.log10(np.abs(x) ** 2 + 1e-30), floor_db)


def exp1_fir_vs_iir_response() -> dict:
    u = np.linspace(0.0, 3.0, 4500)
    w1 = binomial_canceller_weights(1, normalize=True)
    w2 = binomial_canceller_weights(2, normalize=True)
    w3 = binomial_canceller_weights(3, normalize=True)
    b_but, a_but = design_iir_mti(order=4, filter_type="butter", cutoff_norm_prf=0.10)
    b_ch1, a_ch1 = design_iir_mti(order=4, filter_type="cheby1", cutoff_norm_prf=0.10, ripple_db=0.8)
    b_ch2, a_ch2 = design_iir_mti(order=4, filter_type="cheby2", cutoff_norm_prf=0.12, stopband_atten_db=50.0)

    h1 = db20(fir_frequency_response(w1, u))
    h2 = db20(fir_frequency_response(w2, u))
    h3 = db20(fir_frequency_response(w3, u))
    hb = db20(iir_frequency_response(b_but, a_but, u))
    hc1 = db20(iir_frequency_response(b_ch1, a_ch1, u))
    hc2 = db20(iir_frequency_response(b_ch2, a_ch2, u))

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    ax = axes[0]
    ax.plot(u, h1, lw=1.3, label="1-Pulse Delay Canceller (N=1)")
    ax.plot(u, h2, lw=1.5, label="2-Pulse Double Canceller (N=2)")
    ax.plot(u, h3, lw=1.7, label="3-Pulse Triple Canceller (N=3)")
    ax.plot(u, hb, lw=1.6, ls="--", label="4th-Order Butterworth IIR")
    ax.plot(u, hc1, lw=1.6, ls="-.", label="4th-Order Chebyshev-I IIR")
    for k in (1, 2, 3):
        ax.axvline(k, color="gray", ls=":", lw=1.0)
    ax.set(
        title="Multi-PRF MTI Magnitude Response & Blind Speed Nulls",
        xlabel="Normalized Doppler  $f_d / \\mathrm{PRF}$",
        ylabel="Normalized Power Gain [dB]",
        xlim=(0.0, 3.0),
        ylim=(-60.0, 8.0),
    )
    ax.legend(fontsize=8, loc="lower right")

    ax2 = axes[1]
    u_zoom = u[u <= 1.0]
    n_z = u_zoom.size
    ax2.plot(u_zoom, h2[:n_z], lw=1.5, label="Double FIR (N=2)")
    ax2.plot(u_zoom, h3[:n_z], lw=1.7, label="Triple FIR (N=3)")
    ax2.plot(u_zoom, hb[:n_z], lw=1.7, ls="--", label="Butterworth IIR (4th)")
    ax2.plot(u_zoom, hc1[:n_z], lw=1.7, ls="-.", label="Chebyshev-I IIR (0.8 dB ripple)")
    ax2.plot(u_zoom, hc2[:n_z], lw=1.5, ls=":", label="Chebyshev-II IIR (-50 dB stopband)")
    ax2.axhline(-3.0, color="k", lw=0.8, ls=":")
    ax2.axvspan(0.0, 0.04, color="salmon", alpha=0.22, label="Ground Clutter Band")
    ax2.set(
        title="Single-PRF Passband Flatness vs. Clutter Notch",
        xlabel="Normalized Doppler  $f_d / \\mathrm{PRF}$",
        ylabel="Normalized Power Gain [dB]",
        xlim=(0.0, 1.0),
        ylim=(-65.0, 8.0),
    )
    ax2.legend(fontsize=8, loc="lower center")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_fir_vs_iir_mti_frequency_response.png", dpi=DPI)
    plt.close(fig)

    # Measure fraction of PRF with gain >= -3 dB (usable velocity coverage)
    u1 = np.linspace(0.0, 1.0, 2000, endpoint=False)
    cov = {}
    for name, resp in [
        ("fir_single", db20(fir_frequency_response(w1, u1))),
        ("fir_double", db20(fir_frequency_response(w2, u1))),
        ("fir_triple", db20(fir_frequency_response(w3, u1))),
        ("iir_butter4", db20(iir_frequency_response(b_but, a_but, u1))),
        ("iir_cheby1_4", db20(iir_frequency_response(b_ch1, a_ch1, u1))),
    ]:
        cov[name] = {"passband_fraction_above_minus3db": float(np.mean(resp >= -3.0))}
    return cov


def exp2_staggered_pri(radar: RadarSystemParams) -> dict:
    ratios = (25, 30, 27, 31)
    v_blind_unif = uniform_blind_speeds(radar, n_harmonics=15)
    v_blind_stag, exp_factor = staggered_first_blind_speed(radar, ratios)

    v_grid = np.linspace(0.0, 1000.0, 5000)
    u_unif = radar.velocity_to_doppler(v_grid) / radar.prf_hz
    w2 = binomial_canceller_weights(2, normalize=True)
    resp_unif_db = db20(fir_frequency_response(w2, u_unif), floor_db=-55.0)
    resp_stag_bin = staggered_velocity_response(
        radar, v_grid, stagger_ratios=ratios, canceller_order=2, method="binomial"
    )
    resp_stag_tv = staggered_velocity_response(
        radar, v_grid, stagger_ratios=ratios, canceller_order=2, method="time_varying"
    )

    fig, axes = plt.subplots(2, 1, figsize=(13.0, 7.2), sharex=False)
    v_sub = v_grid <= 300.0
    axes[0].plot(v_grid[v_sub], resp_unif_db[v_sub], lw=1.2, alpha=0.85, label=f"Uniform PRI (PRF={radar.prf_hz:.0f} Hz, $v_{{b1}}={radar.first_blind_speed_mps:.2f}$ m/s)")
    axes[0].plot(v_grid[v_sub], resp_stag_bin[v_sub], lw=1.7, color="C3", label="4-PRI Stagger (25:30:27:31) — Binomial Weights")
    axes[0].plot(v_grid[v_sub], resp_stag_tv[v_sub], lw=1.4, ls="--", color="C2", label="4-PRI Stagger (25:30:27:31) — Time-Varying Null Weights")
    axes[0].axhline(-3.0, color="k", ls=":", lw=0.8)
    axes[0].set(
        title="Elimination of Early Blind Speeds (X-Band 9.5 GHz, Mean PRF = 2 kHz)",
        xlabel="Radial Velocity [m/s]",
        ylabel="Expected Target Gain [dB]",
        xlim=(0.0, 300.0),
        ylim=(-45.0, 6.0),
    )
    axes[0].legend(fontsize=8.5, loc="lower right")

    axes[1].plot(v_grid, resp_stag_tv, lw=1.2, color="C2", label="4-PRI Staggered MTI (Time-Varying Weights)")
    axes[1].axvline(
        v_blind_stag,
        color="C3",
        ls="--",
        lw=1.8,
        label=f"First True Stagger Blind Speed $v_{{b,\\mathrm{{stag}}}} = {v_blind_stag:.1f}$ m/s ({exp_factor:.2f}× $v_{{b1}}$)",
    )
    axes[1].set(
        title="Full Velocity Span Showing True Coincident Blind Speed at 28.25× Uniform $v_{b1}$",
        xlabel="Radial Velocity [m/s]",
        ylabel="Expected Target Gain [dB]",
        xlim=(0.0, 1000.0),
        ylim=(-45.0, 6.0),
    )
    axes[1].legend(fontsize=9, loc="lower left")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "02_staggered_pri_blind_speed_extension.png", dpi=DPI)
    plt.close(fig)

    if_unif = float(theoretical_fir_improvement_factor(w2, 0.01))
    if_stag_bin = float(staggered_improvement_factor(0.01, ratios, canceller_order=2, method="binomial"))
    if_stag_tv = float(staggered_improvement_factor(0.01, ratios, canceller_order=2, method="time_varying"))

    return {
        "stagger_ratios": list(ratios),
        "uniform_v_blind_1_mps": float(radar.first_blind_speed_mps),
        "staggered_v_blind_1_mps": float(v_blind_stag),
        "blind_speed_expansion_factor": float(exp_factor),
        "if_at_sigma_ft_0p01_db": {
            "uniform_double_canceller": if_unif,
            "staggered_fixed_binomial": if_stag_bin,
            "staggered_time_varying_vandermonde": if_stag_tv,
        },
        "first_five_uniform_blind_speeds_mps": [float(x) for x in v_blind_unif[:5]],
    }


def exp3_improvement_factor(radar: RadarSystemParams) -> dict:
    sigma_ft = np.logspace(-2.5, -0.8, 40)
    w1 = binomial_canceller_weights(1, normalize=True)
    w2 = binomial_canceller_weights(2, normalize=True)
    w3 = binomial_canceller_weights(3, normalize=True)
    b_ch1, a_ch1 = design_iir_mti(order=4, filter_type="cheby1", cutoff_norm_prf=0.10, ripple_db=0.8)

    if1 = theoretical_fir_improvement_factor(w1, sigma_ft)
    if2 = theoretical_fir_improvement_factor(w2, sigma_ft)
    if3 = theoretical_fir_improvement_factor(w3, sigma_ft)
    if_iir = theoretical_iir_improvement_factor(b_ch1, a_ch1, sigma_ft)

    if_opt4 = np.empty_like(sigma_ft)
    t4 = np.arange(4, dtype=np.float64)
    for i, s in enumerate(sigma_ft):
        cov = gaussian_clutter_covariance(t4, sigma_f_hz=float(s), power_linear=1.0)
        w_eig = optimal_eigen_canceller(cov)
        if_opt4[i] = float(theoretical_fir_improvement_factor(w_eig, float(s)))

    # Monte Carlo check points
    mc_pts = np.array([0.005, 0.01, 0.02, 0.04, 0.08])
    mc_if1 = [simulated_improvement_factor(float(s), weights=w1, n_trials=4000, seed=10)[0] for s in mc_pts]
    mc_if2 = [simulated_improvement_factor(float(s), weights=w2, n_trials=4000, seed=20)[0] for s in mc_pts]
    mc_if3 = [simulated_improvement_factor(float(s), weights=w3, n_trials=4000, seed=30)[0] for s in mc_pts]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    ax = axes[0]
    ax.semilogx(sigma_ft, if1, lw=1.7, color="C0", label="Single FIR (N=1) Analytical")
    ax.semilogx(sigma_ft, if2, lw=1.7, color="C1", label="Double FIR (N=2) Analytical")
    ax.semilogx(sigma_ft, if3, lw=1.7, color="C2", label="Triple FIR (N=3) Analytical")
    ax.semilogx(sigma_ft, if_opt4, lw=1.8, ls="--", color="C4", label="Optimal 4-Tap Eigen-Canceller")
    ax.semilogx(sigma_ft, if_iir, lw=1.6, ls="-.", color="C3", label="4th-Order Chebyshev-I IIR")
    ax.semilogx(mc_pts, mc_if1, "o", color="C0", ms=5)
    ax.semilogx(mc_pts, mc_if2, "s", color="C1", ms=5)
    ax.semilogx(mc_pts, mc_if3, "^", color="C2", ms=6, label="Monte Carlo Verification")
    ax.set(
        title="MTI Improvement Factor vs. Normalized Clutter Spread",
        xlabel="Normalized Clutter Spectral Spread  $\\sigma_f T$",
        ylabel="MTI Improvement Factor $IF$ [dB]",
        ylim=(0.0, 95.0),
    )
    ax.legend(fontsize=8, loc="upper right")

    sigma_v_mps = radar.doppler_to_velocity(sigma_ft * radar.prf_hz)
    ax2 = axes[1]
    ax2.plot(sigma_v_mps, subclutter_visibility_db(if1), lw=1.6, label="Single FIR (N=1)")
    ax2.plot(sigma_v_mps, subclutter_visibility_db(if2), lw=1.6, label="Double FIR (N=2)")
    ax2.plot(sigma_v_mps, subclutter_visibility_db(if3), lw=1.7, label="Triple FIR (N=3)")
    ax2.plot(sigma_v_mps, subclutter_visibility_db(if_opt4), lw=1.7, ls="--", color="C4", label="Optimal 4-Tap Eigen")
    ax2.axvspan(0.05, 0.30, color="forestgreen", alpha=0.12, label="Wooded Hills Clutter")
    ax2.axvspan(0.80, 2.00, color="royalblue", alpha=0.12, label="Sea / Rain Clutter")
    ax2.axhline(0.0, color="k", ls=":", lw=0.8)
    ax2.set(
        title="Subclutter Visibility ($SCV = IF - 13\\,\\mathrm{dB}$) at X-Band",
        xlabel="Internal Clutter RMS Velocity Spread $\\sigma_v$ [m/s]",
        ylabel="Subclutter Visibility $SCV$ [dB]",
        xlim=(0.05, 2.5),
        ylim=(-10.0, 75.0),
    )
    ax2.legend(fontsize=8, loc="upper right")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_mti_improvement_factor_vs_clutter_spread.png", dpi=DPI)
    plt.close(fig)

    s_ref = 0.01
    cov_ref = gaussian_clutter_covariance(t4, sigma_f_hz=s_ref, power_linear=1.0)
    w_eig_ref = optimal_eigen_canceller(cov_ref)
    return {
        "sigma_ft_reference": s_ref,
        "sigma_v_mps_at_xband_prf2k": float(radar.doppler_to_velocity(s_ref * radar.prf_hz)),
        "if_db_at_0p01": {
            "single_fir_exact": float(theoretical_fir_improvement_factor(w1, s_ref)),
            "single_fir_asymptotic": float(asymptotic_binomial_if_db(1, s_ref)),
            "single_fir_monte_carlo": float(mc_if1[1]),
            "double_fir_exact": float(theoretical_fir_improvement_factor(w2, s_ref)),
            "double_fir_asymptotic": float(asymptotic_binomial_if_db(2, s_ref)),
            "double_fir_monte_carlo": float(mc_if2[1]),
            "triple_fir_exact": float(theoretical_fir_improvement_factor(w3, s_ref)),
            "triple_fir_asymptotic": float(asymptotic_binomial_if_db(3, s_ref)),
            "triple_fir_monte_carlo": float(mc_if3[1]),
            "optimal_4tap_eigen": float(theoretical_fir_improvement_factor(w_eig_ref, s_ref)),
            "cheby1_4th_iir": float(theoretical_iir_improvement_factor(b_ch1, a_ch1, s_ref)),
        },
    }


def exp4_mtd_filter_bank() -> dict:
    u_raw, resp_raw = mtd_filter_bank_response(m_filters=16, sidelobe_atten_db=45.0, cascade_mti_order=None)
    u_cas, resp_cas = mtd_filter_bank_response(m_filters=16, sidelobe_atten_db=45.0, cascade_mti_order=2)

    fig, axes = plt.subplots(2, 1, figsize=(13.0, 7.0), sharex=True)
    cmap = plt.cm.viridis(np.linspace(0.08, 0.92, 16))
    for k in range(16):
        axes[0].plot(u_raw, resp_raw[k], lw=1.15, color=cmap[k])
        axes[1].plot(u_cas, resp_cas[k], lw=1.20, color=cmap[k])

    axes[0].axhline(-45.0, color="C3", ls="--", lw=1.0, label="Chebyshev -45 dB Sidelobe Floor")
    axes[0].set(
        title="16-Channel Chebyshev-Weighted MTD Narrowband Doppler Filter Bank",
        ylabel="Magnitude Response [dB]",
        ylim=(-70.0, 3.0),
    )
    axes[0].legend(loc="upper right", fontsize=8.5)

    axes[1].axvspan(-0.04, 0.04, color="salmon", alpha=0.25, label="Zero-Doppler Ground Clutter Rejection Zone")
    axes[1].set(
        title="Cascaded 2-Stage MTI Pre-Filter + 16-Channel Chebyshev MTD Bank",
        xlabel="Normalized Doppler  $f_d / \\mathrm{PRF}$",
        ylabel="Composite Response [dB]",
        xlim=(-0.5, 0.5),
        ylim=(-75.0, 5.0),
    )
    axes[1].legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "04_mtd_filter_bank_response.png", dpi=DPI)
    plt.close(fig)

    straddle_loss_db = float(-np.min(np.max(resp_raw, axis=0)))
    return {
        "m_filters": 16,
        "sidelobe_target_db": -45.0,
        "max_scalloping_straddle_loss_db": straddle_loss_db,
    }


def exp5_range_doppler_cpi(radar: RadarSystemParams) -> dict:
    n_ranges, n_pulses = 128, 64
    clutter_specs = [
        ClutterSpec(
            name="ground",
            cnr_db=45.0,
            sigma_v_mps=0.15,
            mean_velocity_mps=0.0,
            range_start=0,
            range_stop=128,
            distribution="gaussian",
        ),
        ClutterSpec(
            name="rain",
            cnr_db=28.0,
            sigma_v_mps=0.35,
            mean_velocity_mps=5.5,
            range_start=45,
            range_stop=92,
            distribution="gaussian",
        ),
        ClutterSpec(
            name="sea_k",
            cnr_db=24.0,
            sigma_v_mps=0.25,
            mean_velocity_mps=-1.2,
            range_start=95,
            range_stop=128,
            distribution="k",
            shape_param=1.8,
        ),
    ]
    targets = [
        TargetSpec(range_bin=30, velocity_mps=11.5, snr_per_pulse_db=3.0, label="T1 (Ground Region, +11.5 m/s)"),
        TargetSpec(range_bin=68, velocity_mps=-9.2, snr_per_pulse_db=5.0, label="T2 (Inside Rain Storm, -9.2 m/s)"),
        TargetSpec(range_bin=108, velocity_mps=13.0, snr_per_pulse_db=4.0, label="T3 (Sea Clutter Region, +13.0 m/s)"),
    ]

    cpi_total, comps = synthesize_radar_cpi(
        radar=radar,
        n_ranges=n_ranges,
        n_pulses=n_pulses,
        clutter_specs=clutter_specs,
        targets=targets,
        noise_power=1.0,
        seed=2026,
    )
    cpi_cn = comps["clutter"] + comps["noise"]
    cpi_tgt = comps["targets"]

    # (a) Raw MTD without MTI
    rd_raw, dop_ax_raw = apply_mtd_filter_bank(cpi_total, n_fft=64, sidelobe_atten_db=45.0)
    rd_raw_tgt, _ = apply_mtd_filter_bank(cpi_tgt, n_fft=64, sidelobe_atten_db=45.0)
    rd_raw_cn, _ = apply_mtd_filter_bank(cpi_cn, n_fft=64, sidelobe_atten_db=45.0)

    # (b) Stationary 3-pulse FIR MTI + MTD (cancels +45 dB ground, leaves moving rain clutter)
    w3 = binomial_canceller_weights(3, normalize=True)
    mti_fixed = apply_fir_mti(cpi_total, w3, normalize=True)
    rd_fixed, dop_ax_fix = apply_mtd_filter_bank(mti_fixed, n_fft=64, sidelobe_atten_db=45.0)

    # (c) Range-Adaptive Dual Clutter-Locked MTI + Chebyshev MTD
    mti_adapt, f_w_est = adaptive_dual_clutter_mti(
        cpi_total, pri_s=radar.pri_s, ground_order=3, weather_order=2, range_window=18
    )
    # Apply the exact same linear weights per range gate to separate target & clutter+noise truth!
    # Reconstruct linear operator via two calls with fixed f_w_est:
    mti_tgt = _apply_known_dual_mti(cpi_tgt, f_w_est, radar.pri_s, ground_order=3, weather_order=2)
    mti_cn = _apply_known_dual_mti(cpi_cn, f_w_est, radar.pri_s, ground_order=3, weather_order=2)

    rd_adapt, dop_ax = apply_mtd_filter_bank(mti_adapt, n_fft=64, sidelobe_atten_db=45.0)
    rd_adapt_tgt, _ = apply_mtd_filter_bank(mti_tgt, n_fft=64, sidelobe_atten_db=45.0)
    rd_adapt_cn, _ = apply_mtd_filter_bank(mti_cn, n_fft=64, sidelobe_atten_db=45.0)

    vel_axis = radar.doppler_to_velocity(dop_ax * radar.prf_hz)

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.4), sharey=True)
    panels = [
        (rd_raw, "(a) Raw CPI Doppler Map\n(+45 dB Ground & +28 dB Rain Clutter)"),
        (rd_fixed, "(b) Fixed 3-Stage MTI + MTD\n(Ground Cancelled, Moving Rain Remains)"),
        (rd_adapt, "(c) Adaptive Clutter-Locked MTI + MTD\n(All 3 Weak Targets Cleanly Isolated)"),
    ]
    for idx, (rd, title) in enumerate(panels):
        pwr_db = db10_pow(rd, floor_db=-10.0)
        im = axes[idx].pcolormesh(
            vel_axis,
            np.arange(n_ranges),
            pwr_db,
            vmin=-5.0,
            vmax=42.0,
            cmap="inferno",
            shading="auto",
        )
        axes[idx].set_title(title, fontsize=10)
        axes[idx].set_xlabel("Radial Velocity [m/s]")
        for t in targets:
            axes[idx].plot(
                t.velocity_mps,
                t.range_bin,
                marker="o",
                ms=11,
                mfc="none",
                mec="cyan",
                mew=1.8,
            )
    axes[0].set_ylabel("Range Bin Index")
    fig.colorbar(im, ax=axes.ravel().tolist(), label="Range-Doppler Cell Power [dB]", shrink=0.88, pad=0.02)
    fig.savefig(FIG_DIR / "05_range_doppler_clutter_suppression.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)

    tgt_metrics = {}
    for t in targets:
        scnr_in = compute_cpi_scnr_db(cpi_tgt, cpi_cn, t.range_bin, peak_doppler_mode=False)
        scnr_raw_rd = compute_cpi_scnr_db(rd_raw_tgt, rd_raw_cn, t.range_bin, peak_doppler_mode=True)
        scnr_mti = compute_cpi_scnr_db(mti_tgt, mti_cn, t.range_bin, peak_doppler_mode=False)
        scnr_out_rd = compute_cpi_scnr_db(rd_adapt_tgt, rd_adapt_cn, t.range_bin, peak_doppler_mode=True)
        tgt_metrics[t.label] = {
            "range_bin": t.range_bin,
            "velocity_mps": t.velocity_mps,
            "input_slowtime_scnr_db": float(scnr_in),
            "raw_rd_scnr_db": float(scnr_raw_rd),
            "post_adaptive_mti_scnr_db": float(scnr_mti),
            "final_mtd_scnr_db": float(scnr_out_rd),
            "total_scnr_gain_db": float(scnr_out_rd - scnr_in),
        }

    rain_v_est = radar.doppler_to_velocity(np.mean(f_w_est[52:85]))
    return {
        "targets": tgt_metrics,
        "true_rain_velocity_mps": 5.5,
        "estimated_rain_velocity_mps": float(rain_v_est),
    }


def _apply_known_dual_mti(
    data: np.ndarray,
    f_w_est: np.ndarray,
    pri_s: float,
    ground_order: int,
    weather_order: int,
) -> np.ndarray:
    w_ground = binomial_canceller_weights(ground_order, normalize=True)
    stage1 = apply_fir_mti(data, w_ground, normalize=True)
    n_ranges, m1 = stage1.shape
    out_len = m1 - weather_order
    out = np.zeros((n_ranges, out_len), dtype=np.complex128)
    for r in range(n_ranges):
        fw = f_w_est[r]
        if abs(fw) > 1e-9:
            z0 = np.exp(1j * 2.0 * np.pi * fw * pri_s)
            w_s = np.array([1.0 + 0.0j, -z0], dtype=np.complex128)
            w_n = w_s.copy()
            for _ in range(weather_order - 1):
                w_n = np.convolve(w_n, w_s)
            w_n = w_n / np.linalg.norm(w_n)
        else:
            w_n = np.zeros(weather_order + 1, dtype=np.complex128)
            w_n[0] = 1.0 + 0.0j
        for k in range(weather_order + 1):
            out[r, :] += w_n[k] * stage1[r, (weather_order - k) : (m1 - k)]
    return out


if __name__ == "__main__":
    radar = RadarSystemParams(fc_hz=9.5e9, prf_hz=2000.0)
    summary = {
        "radar_system": {
            "fc_hz": radar.fc_hz,
            "wavelength_m": radar.wavelength_m,
            "prf_hz": radar.prf_hz,
            "first_blind_speed_mps": radar.first_blind_speed_mps,
        },
        "fir_vs_iir": exp1_fir_vs_iir_response(),
        "staggered_pri": exp2_staggered_pri(radar),
        "improvement_factor": exp3_improvement_factor(radar),
        "mtd_bank": exp4_mtd_filter_bank(),
        "cpi_scene": exp5_range_doppler_cpi(radar),
    }
    (RES_DIR / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("MTI/MTD experiments complete.")
    for k, v in summary["cpi_scene"]["targets"].items():
        print(f"{k}: SCNR_in={v['input_slowtime_scnr_db']:.2f} dB -> SCNR_out={v['final_mtd_scnr_db']:.2f} dB (Gain={v['total_scnr_gain_db']:.2f} dB)")
