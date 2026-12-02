# Radar MTI, Staggered PRI & MTD Clutter Rejection Filters

Comprehensive design, theoretical analysis, and simulation suite for **Pulse-Doppler Radar Clutter Suppression** in **Python** and **MATLAB (R2025b)**:
- **Correlated Clutter Synthesis:** Gaussian-PSD ground clutter, Doppler-shifted rain/weather clutter, and heavy-tailed **K-distributed** & **Weibull** sea clutter.
- **FIR & IIR MTI Cancellers:** Single, Double, and Triple binomial delay-line cancellers, Optimal Covariance **Eigen-Cancellers**, Wiener/MVDR filters, and recursive 4th-order Butterworth / Chebyshev IIR MTI filters.
- **Blind-Speed Elimination:** Multi-PRT **4-PRI Staggered MTI** (`25:30:27:31`) with exact Vandermonde polynomial-annihilating time-varying weights.
- **Clutter-Locked Adaptive MTI & MTD Filter Bank:** Rummler pulse-pair Doppler centroid estimation, dual-notch ground+weather MTI, and 16/64-channel Chebyshev-weighted (-45 dB sidelobe) **Moving Target Detector (MTD)** processors.

> 🇹🇷 Detailed Turkish Technical Report: [`docs/TECHNICAL_REPORT_TR.md`](docs/TECHNICAL_REPORT_TR.md)

![Range-Doppler Clutter Suppression](docs/figures/05_range_doppler_clutter_suppression.png)

*Three weak moving targets (+3 to +5 dB single-pulse SNR) buried inside +45 dB ground clutter, +28 dB moving rain clutter (+5.5 m/s), and K-distributed sea clutter achieve **+57.2 dB to +60.7 dB SCNR gain** after Range-Adaptive Clutter-Locked MTI + Chebyshev MTD processing.*

---

## Core Mathematical Formulation

### 1. Delay-Line Cancellers & MTI Improvement Factor
An $N$-stage binomial FIR delay-line canceller places an $N$-th order zero at all multiples of the Pulse Repetition Frequency ($\mathrm{PRF} = 1/T$):

$$H_N(z) = (1 - z^{-1})^N = \sum_{k=0}^{N} (-1)^k \binom{N}{k} z^{-k}$$

Against correlated Gaussian clutter with normalized spectral spread $\sigma_f T$ and normalized covariance matrix $[\boldsymbol{\rho}_c]_{m,n} = \exp\!\left(-2\pi^2 (\sigma_f T)^2 (m-n)^2\right)$, the exact **MTI Improvement Factor** is:

$$\mathrm{IF} = \frac{\mathbf{w}^H \mathbf{w}}{\mathbf{w}^H \boldsymbol{\rho}_c \mathbf{w}} \quad \underset{\sigma_f T \ll 1}{\approx} \quad \begin{cases} \dfrac{2}{(2\pi \sigma_f T)^2}, & N=1 \\[6pt] \dfrac{2}{(2\pi \sigma_f T)^4}, & N=2 \\[6pt] \dfrac{4/3}{(2\pi \sigma_f T)^6}, & N=3 \end{cases}$$

By the Rayleigh–Ritz theorem, the **Optimal Eigen-Canceller** selects the minimum-eigenvalue eigenvector of $\boldsymbol{\rho}_c$, achieving $\mathrm{IF}_{\max} = 1/\lambda_{\min}(\boldsymbol{\rho}_c)$.

### 2. Blind Speeds & Vandermonde Time-Varying Staggered PRI
Uniform PRI creates periodic blind speeds at $v_{b,n} = n \frac{\lambda \cdot \mathrm{PRF}}{2}$. Cycling $P$ integer stagger ratios $[k_0, \dots, k_{P-1}]$ with mean $\bar{k}$ expands the first true coincident blind speed by:

$$\frac{v_{b,\mathrm{stag}}}{v_{b,1}} = \frac{\bar{k}}{\gcd(k_0, \dots, k_{P-1})}$$

Because fixed binomial weights suffer first-derivative clutter leakage on unequal intervals ($T_1 \neq T_2$), we solve the Vandermonde nullspace system $\sum_{k=0}^{K-1} w_k (\tau_k - \tau_0)^m = 0$ ($m=0,\dots,K-2$) at each stagger phase to restore deep zero-velocity clutter rejection.

---

## Key Simulation Benchmarks (X-Band $f_c = 9.5\text{ GHz}$, $\mathrm{PRF} = 2\text{ kHz}$)

### MTI Improvement Factor & Usable Passband ($\sigma_f T = 0.01$, $\sigma_v = 0.316\text{ m/s}$)

| Filter Architecture | Analytical IF [dB] | Asymptotic IF [dB] | Monte Carlo IF [dB] | SCV ($D_0=13$ dB) [dB] | Passband $\ge -3$ dB [% PRF] |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Single FIR Canceller ($N=1$) | 27.05 | 27.05 | 27.05 | 14.05 | 66.7% |
| Double FIR Canceller ($N=2$) | 51.10 | 51.08 | 50.93 | 38.10 | 54.3% |
| Triple FIR Canceller ($N=3$) | 73.39 | 73.36 | 73.41 | 60.39 | 47.6% |
| **Optimal 4-Tap Eigen-Canceller** | **77.35** | — | — | **64.35** | — |
| 4th-Order Chebyshev-I IIR MTI | 69.87 | — | — | 56.87 | **81.7%** |

![FIR vs IIR MTI Response](docs/figures/01_fir_vs_iir_mti_frequency_response.png)
![MTI Improvement Factor](docs/figures/03_mti_improvement_factor_vs_clutter_spread.png)

### Staggered PRI Blind-Speed Extension (`25:30:27:31`)

* **Uniform PRI First Blind Speed ($v_{b1}$):** `31.56 m/s` (113.6 km/h)
* **4-PRI Staggered First Blind Speed ($v_{b,\mathrm{stag}}$):** **`891.49 m/s`** (`28.25×` expansion — Mach 2.6!)
* **Double-Canceller IF at $\sigma_f T = 0.01$:** Fixed binomial stagger drops from `51.10 dB` to `45.95 dB` (`-5.15 dB` stagger loss), whereas **Time-Varying Vandermonde Weights** fully recover **`51.15 dB`**!

![Staggered PRI Response](docs/figures/02_staggered_pri_blind_speed_extension.png)

### Cascaded MTI + 16-Channel Chebyshev MTD Filter Bank & CPI Scene

| Target Scenario | Range Bin | Velocity [m/s] | Input SCNR [dB] | Final MTD SCNR [dB] | Total SCNR Gain [dB] |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **T1** (In +45 dB Ground Clutter) | 30 | +11.5 | −43.03 | +17.63 | **+60.66** |
| **T2** (Inside +28 dB Moving Rain) | 68 | −9.2 | −39.39 | +21.19 | **+60.58** |
| **T3** (In K-Dist. Sea Clutter) | 108 | +13.0 | −36.31 | +20.92 | **+57.23** |

*Rummler pulse-pair clutter-lock estimated the moving rain storm velocity at **+5.74 m/s** (true **+5.50 m/s**), excluding guard cells around the cell-under-test to prevent target self-nulling.*

![MTD Filter Bank](docs/figures/04_mtd_filter_bank_response.png)

---

## Repository Structure

```text
python/
  src/
    clutter_models.py   # Gaussian, K-distribution, Weibull clutter & CPI generator
    mti_filters.py      # Binomial FIR, Eigen/Wiener MTI, Butterworth/Chebyshev IIR
    staggered_pri.py    # Multi-PRT blind-speed analysis & Vandermonde stagger weights
    mtd_processor.py    # Pulse-pair clutter lock, dual-notch MTI & Chebyshev MTD bank
  run_experiments.py    # Generates all 5 300-DPI figures & results/metrics_summary.json
matlab/
  mti_cancellers_and_staggered_pri.m   # Verified on MATLAB R2025b
  mtd_range_doppler_demo.m             # Verified on MATLAB R2025b
tests/
  test_mti_mtd.py       # Python unittest verification suite
docs/
  figures/              # Publication-grade 300-DPI figures
  TECHNICAL_REPORT_TR.md
```

## Quickstart

```bash
pip install -r requirements.txt
python python/run_experiments.py
python -m unittest discover -s tests -v
```

**MATLAB (verified on R2025b, zero toolboxes required):**
```matlab
addpath('matlab');
mti_cancellers_and_staggered_pri;
mtd_range_doppler_demo;
```

## License
MIT
