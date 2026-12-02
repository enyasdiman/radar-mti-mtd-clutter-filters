"""Unit tests for Radar MTI, Staggered PRI, and MTD Clutter Rejection Suite."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from python.src import (  # noqa: E402
    ClutterSpec,
    RadarSystemParams,
    TargetSpec,
    apply_fir_mti,
    apply_mtd_filter_bank,
    asymptotic_binomial_if_db,
    binomial_canceller_weights,
    clutter_locked_mti,
    compute_cpi_scnr_db,
    design_staggered_mti_weights,
    fir_frequency_response,
    gaussian_clutter_covariance,
    generate_staggered_pulse_times,
    optimal_eigen_canceller,
    simulated_improvement_factor,
    staggered_first_blind_speed,
    synthesize_radar_cpi,
    theoretical_fir_improvement_factor,
)


class MtiMtdTests(unittest.TestCase):
    def setUp(self):
        self.radar = RadarSystemParams(fc_hz=9.5e9, prf_hz=2000.0)

    def test_binomial_dc_null(self):
        for order in (1, 2, 3):
            w = binomial_canceller_weights(order, normalize=True)
            self.assertAlmostEqual(float(np.sum(w)), 0.0, places=12)
            h0 = fir_frequency_response(w, np.array([0.0, 1.0, 2.0]))
            np.testing.assert_allclose(np.abs(h0), 0.0, atol=1e-12)

    def test_gaussian_improvement_factor_matches_asymptotic_and_mc(self):
        s_ft = 0.01
        for order in (1, 2, 3):
            w = binomial_canceller_weights(order, normalize=True)
            exact_db = theoretical_fir_improvement_factor(w, s_ft)
            asym_db = asymptotic_binomial_if_db(order, s_ft)
            self.assertAlmostEqual(exact_db, asym_db, delta=0.25)

        w2 = binomial_canceller_weights(2, normalize=True)
        mc_if, _ = simulated_improvement_factor(s_ft, weights=w2, n_trials=4000, seed=42)
        self.assertAlmostEqual(mc_if, theoretical_fir_improvement_factor(w2, s_ft), delta=1.0)

    def test_eigen_canceller_beats_binomial(self):
        s_ft = 0.015
        t4 = np.arange(4, dtype=np.float64)
        cov = gaussian_clutter_covariance(t4, sigma_f_hz=s_ft)
        w_eig = optimal_eigen_canceller(cov)
        w_bin = binomial_canceller_weights(3, normalize=True)
        self.assertGreaterEqual(
            theoretical_fir_improvement_factor(w_eig, s_ft),
            theoretical_fir_improvement_factor(w_bin, s_ft) - 1e-9,
        )

    def test_staggered_pri_blind_speed_and_vandermonde_null(self):
        v_stag, ratio = staggered_first_blind_speed(self.radar, (25, 30, 27, 31))
        self.assertAlmostEqual(ratio, 113.0 / 4.0, places=9)
        self.assertGreater(ratio, 25.0)
        self.assertAlmostEqual(v_stag, ratio * self.radar.first_blind_speed_mps, places=9)

        t_loc, _ = generate_staggered_pulse_times(3, avg_pri_s=self.radar.pri_s, stagger_ratios=(25, 30, 27, 31))
        w_tv = design_staggered_mti_weights(t_loc, method="time_varying")
        self.assertAlmostEqual(float(np.sum(w_tv)), 0.0, places=12)
        self.assertAlmostEqual(float(np.sum(w_tv * (t_loc - t_loc[0]))), 0.0, places=12)

    def test_clutter_locked_mti_and_mtd_scnr_gain(self):
        clutter = [ClutterSpec("rain", cnr_db=40.0, sigma_v_mps=0.20, mean_velocity_mps=5.0)]
        target = [TargetSpec(range_bin=16, velocity_mps=-11.0, snr_per_pulse_db=2.0)]
        cpi, comps = synthesize_radar_cpi(self.radar, 32, 64, clutter, target, seed=99)
        cn = comps["clutter"] + comps["noise"]
        tgt = comps["targets"]

        scnr_in = compute_cpi_scnr_db(tgt, cn, 16, peak_doppler_mode=False)
        _, f_est = clutter_locked_mti(cpi, pri_s=self.radar.pri_s, canceller_order=2)
        mti_tgt, _ = clutter_locked_mti(tgt, pri_s=self.radar.pri_s, canceller_order=2, known_doppler_hz=f_est)
        mti_cn, _ = clutter_locked_mti(cn, pri_s=self.radar.pri_s, canceller_order=2, known_doppler_hz=f_est)
        rd_tgt, _ = apply_mtd_filter_bank(mti_tgt, n_fft=64)
        rd_cn, _ = apply_mtd_filter_bank(mti_cn, n_fft=64)
        scnr_out = compute_cpi_scnr_db(rd_tgt, rd_cn, 16, peak_doppler_mode=True)
        self.assertGreater(scnr_out - scnr_in, 45.0)


if __name__ == "__main__":
    unittest.main()
