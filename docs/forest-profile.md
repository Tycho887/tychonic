# FOREST burst-radio orbit validation

The profile frozen on FOREST-16, -17 and -18 reduced held-out FOREST-19 position error at +24 h from **7.34 to 4.54 km** (2.81 km, 38.2%). Velocity error fell from 7.84 to 5.15 m/s. The fit used all 2,214 locked joint epochs from 11 contacts and coasted 5.35 h from the last observation. The +24 h comparison uses the independently smoothed BESTXYZ navigation state at the same UTC epoch in GCRF. [Frozen profile](forest-profile/profile.json) · [48 training trials](forest-profile/trials.csv)

## Next-hour delivery accuracy and MS-1 benchmarks

**The frozen Doppler-only profile met both MS1-C thresholds on the two fully qualified replay products.** FOREST-17 and -18 gave a p50 of **2.11 km** and a p95 of **5.37 km**, against limits of **10 km** and **20 km**. The constant-sigma 750 Hz L2 baseline missed both limits on the same two spacecraft. Both qualified spacecraft contributed to the earlier +24 h tuning study. Four spacecraft from one campaign, including two with partial GNSS qualification, give limited evidence about future delivery reliability. [KSAT specification, Appendices A and B](<../validation/Cor-26-32 KSAT Response to Negotiation items.pdf>)

### Passive Doppler-only products

Each product uses the first 12 h of the original spacecraft-day window and a TLE assigned before the first retained lock. The burst-radio profile, station coordinates and force model come from the frozen replay. Only locked, finite Doppler and signal-quality readings with valid carrier and station metadata enter the fit. Encoder availability does not select Doppler rows. Each spacecraft contributed 6–9 distinct passes. TLE ages were 1.16–4.81 h at first measurement and 12.02–16.80 h at delivery.

| Spacecraft | Passes | Qualified GNSS minutes / 60 | Frozen next-hour RMSE | Peak sampled error | Error at +1 h | MS1-C cohort |
|---|---:|---:|---:|---:|---:|---|
| FOREST-16 | 6 | 57 | 14.58 km | 16.34 km | 14.74 km | Exploratory |
| FOREST-17 | 7 | 60 | 5.37 km | 8.10 km | 5.32 km | Qualified |
| FOREST-18 | 9 | 60 | 2.11 km | 2.94 km | 2.94 km | Qualified |
| FOREST-19 | 7 | 36 | 5.78 km | 8.13 km | 8.13 km | Exploratory |

All four RMSEs use all 60 epochs. FOREST-16 and -19 have a smoothed reference over the full hour, but some epochs lie in GPS gaps outside the pilot's validated error budget. Their assigned TLE first appears at the start of the first contributing contact's telemetry, before lock. FOREST-17 and -18 also have evidence of that prior in an earlier contact. The qualified benchmark cohort requires a supported reference at every minute and evidence of the assigned prior before the first contributing pass. The four-product calculation shows sensitivity to these two evidentiary limits.

| Doppler-only comparison | Fits delivered / attempted | Products scored | p50 RMSE | p90 RMSE | p95 RMSE | Against MS1-C |
|---|---:|---:|---:|---:|---:|---|
| Frozen, qualified | 4/4 | 2 | 2.11 km | 5.37 km | 5.37 km | Met both |
| Frozen, all complete GPS OEMs | 4/4 | 4 | 5.37 km | 14.58 km | 14.58 km | Within both, exploratory |
| L2 baseline, qualified | 3/4 | 2 | 237.60 km | 312.76 km | 312.76 km | Missed both |
| L2 baseline, all complete GPS OEMs | 3/4 | 3 | 312.76 km | 1,862.88 km | 1,862.88 km | Above both, exploratory |

The FOREST-19 Doppler-only L2 fit exhausted its iterations. Its attempt counts toward delivery availability and supplies no trajectory RMSE. Each fit configuration has its own cohort, with one product per spacecraft-day. The frozen profile was applied without retuning.

| Appendix B tier | Prior age | Signal and collection | p50 / p95 limit | FOREST replay result |
|---|---|---|---|---|
| MS1-A | <24 h | Timing-calibrated, white noise, 12 h | 2 / 5 km | No matching products |
| MS1-B | <24 h | Uncalibrated, white noise, 12 h | 5 / 10 km | No matching products |
| **MS1-C** | **<24 h** | **Uncalibrated, non-white noise, 12 h** | **10 / 20 km** | **Met on qualified products** |
| MS1-D | >48 h | Uncalibrated, white noise, 24 h | 8 / 15 km | No matching products |
| MS1-E | >48 h | Uncalibrated, non-white noise, 24 h | 15 / 30 km | No matching products |

MS-2 concerns calibrated interferometry. These products contain no interferometric measurements.

### Joint Doppler and pointing products

Appendix A also measures the current joint profile. The 24 h rows use the original observation selection. The 12 h rows use the same window starts as the Doppler-only replay. Appendix B applies its tier decisions exclusively to passive Doppler-only products.

| Frozen next-hour RMSE | FOREST-16 | FOREST-17 | FOREST-18 | FOREST-19 | Qualified p50 / p90 / p95 |
|---|---:|---:|---:|---:|---:|
| 24 h joint collection | 36.46 km* | 6.36 km | 16.50 km | 5.62 km* | 6.36 / 16.50 / 16.50 km |
| 12 h joint collection | 10.67 km | 3.84 km | 12.86 km | 5.49 km* | 10.67 / 12.86 / 12.86 km |

\* The full-arc joint forecasts have 41 qualified minutes on FOREST-16 and 59 on FOREST-19. The 12 h joint forecast has 36 on FOREST-19. The table includes their complete-OEM scores for inspection and omits them from the qualified percentiles.

### Scoring and reproduction

1. Set delivery epoch `t0` to the last measurement used by each fit. Following Appendix A.1, sample `t0 + k × 60 s` for `k = 1…60`, retaining the UTC seconds and fractional seconds of delivery. The last sample is exactly one hour after delivery. The earlier +24 h endpoint is a separate statistic.
2. Propagate the fitted GCRF state with the study force model and write a CCSDS OEM containing delivery and all 60 forecast epochs. Read the delivered OEM back and subtract the smoothed BESTXYZ OEM position at each epoch. The delivered states are exact knots. The reference uses cubic Hermite interpolation from its position and velocity knots. It comes from a GNSS-only EKF and offline RTS smoother. [Reference procedure](../validation/README.md#reference-product-and-eligibility)
3. Form the Euclidean norm of each 3D position difference in km. The product RMSE is the square root of the mean of the 60 squared norms. Record the maximum norm and the last norm separately. Sort one RMSE per product and take one-based rank `ceil(q × M)` for p50, p90 and p95. With two products, p50 selects the smaller RMSE and p95 the larger. Only p50 and p95 determine the benchmark.

From the campaign environment described below, run

```sh
.venv/bin/python -m scripts.forest_delivery
```

The replay writes the delivered OEMs and four CSVs under `artifacts/forest-delivery/`. `products.csv` records the delivery and acquisition epochs, prior age and availability, contact count, covariance availability, runtime, reference support, score and any failed fit. Operational delivery latency is unavailable in this offline replay. Frozen Huber products are point estimates. Baseline OEMs include their propagated GCRF covariance. `minutes.csv` contains the exact evaluation vector, XYZ differences, scalar errors and GNSS brackets. `cohorts.csv` and `benchmarks.csv` report the empirical percentiles and tier decisions. [Scoring driver](../scripts/forest_delivery.py)

## What the controls show

All five fits use a six-state orbit, one constant Doppler bias per contact, the assigned TLE seed, EGM2008 4×4 with Sun and Moon gravity, zero fixed drag, and soft azimuth and elevation sigmas of 0.5°. The first four columns use identical input epochs within each spacecraft-day. The screen column reproduces the pilot's causal edit, which removes the complete joint observation.

| Spacecraft | L2, 750 Hz | L2, two sigmas | Huber, 750 Hz | Huber, two sigmas | Screened L2 |
|---|---:|---:|---:|---:|---:|
| FOREST-16 | 57.41 | 54.97 | 53.67 | 53.87 | 53.48 |
| FOREST-17 | 43.84 | 15.88 | 12.02 | 10.62 | 11.69 |
| FOREST-18 | 18.27 | 17.39 | 33.30 | 30.29 | 35.04 |
| **Training mean** | **39.84** | **29.41** | **33.00** | **31.60** | **33.40** |
| **FOREST-19, held out** | **7.34** | **13.49** | **8.92** | **4.54** | **8.70** |

Values are instantaneous 3D position errors in kilometres. The search selected among Huber and Cauchy candidates. Quality-weighted L2, evaluated as a control with the winner's sigmas, had the **lowest training mean**. FOREST-17 contributed most of the tuned profile's training gain. FOREST-18 worsened by 12.02 km. On FOREST-19, quality weighting alone and the Huber loss alone each increased position error. Their combination gave the lowest error among the five profiles.

### Baseline and tuned endpoint diagnostics

R, T and N are signed estimate-minus-GNSS position differences in the GNSS radial, transverse and normal frame. All eight fits converged. Runtime includes launching the isolated fit worker and scoring. Velocity RTN components for all five modes are in the generated comparison CSV.

| Spacecraft | Fit | R / T / N (km) | Velocity error (m/s) | Coast (h) | Iterations | Runtime (s) |
|---|---|---|---:|---:|---:|---:|
| 16 | Baseline | +3.47 / −57.23 / −2.85 | 61.44 | 7.69 | 19 | 0.80 |
| 16 | Tuned | +3.88 / −53.66 / −2.74 | 58.20 | 7.69 | 18 | 1.03 |
| 17 | Baseline | −3.97 / +42.73 / −8.97 | 40.58 | 7.67 | 5 | 0.69 |
| 17 | Tuned | −1.77 / +10.47 / +0.16 | 12.02 | 7.67 | 7 | 0.71 |
| 18 | Baseline | +1.08 / +18.21 / −1.11 | 21.86 | 9.74 | 4 | 0.59 |
| 18 | Tuned | −0.89 / +30.28 / +0.42 | 31.54 | 9.74 | 13 | 0.68 |
| 19 | Baseline | −2.92 / −5.42 / +4.00 | 7.84 | 5.35 | 4 | 0.66 |
| 19 | Tuned | −0.45 / −4.46 / −0.72 | 5.15 | 5.35 | 7 | 0.66 |

## Noise, geometry and remaining error

The preceding GNSS-referenced audit measured a median within-group Doppler MAD of 249 Hz at Eb/N0 ≥10 dB and 20.1 kHz below 10 dB. Groups were contact, antenna and signal-quality band, each with at least ten samples and positive MAD. Even in the stronger band, the median group P99 absolute centered residual was 22.9 kHz. The previous hard-cone robust fits returned zero orbit scores across the 16 full-arc Huber and Cauchy cases.

The selected Huber transition is **599.6 Hz** at or above 10 dB and **26.46 kHz** below it. These are thresholds on the residual *after* fitting the orbit and contact bias. Huber caps the influence of larger Doppler residuals. The fit retains each row's angle information and reports a dimensionless Doppler weight for each reading.

| Spacecraft | Offered epochs | Epochs retained by pilot screen | Tuned Doppler weights below 0.5 | Largest contact share of Doppler precision |
|---|---:|---:|---:|---:|
| 16 | 2,169 | 1,127 | 308 | 22.3% |
| 17 | 2,056 | 999 | 192 | 23.5% |
| 18 | 2,392 | 1,444 | 249 | 17.5% |
| 19 | 2,214 | 1,250 | 227 | 28.8% |

The precision share sums the final Doppler weight divided by the observation variance in Hz². It measures concentration of measurement weight. Orbit sensitivity also depends on line-of-sight geometry and time spacing. The screened control retained all 10, 10, 10 and 11 contacts respectively, despite removing substantial numbers of epochs within each contact.

**Pointing also has outliers.** Among low-Eb/N0 epochs with an eligible GNSS bracket of at most 90 s, FOREST-16 had a 0.42° median pointing error, a 43.6° P99 and 11 of 622 errors above 5°. FOREST-17 had four of 498 above 5° and a maximum of 90.8°. These are line-of-sight angles, distinct from the individual azimuth and elevation residuals in the objective. The soft-angle cost remains quadratic. FOREST-16's tuned endpoint error was dominated by a −53.66 km transverse component. This replay cannot attribute that error to a specific sensor.

## Selection and reproducibility

The seeded, single-worker Optuna TPE study evaluated 48 profiles. Each used all eligible locked contacts on each of the three training spacecraft-days. It minimized their equally weighted mean +24 h position error. A candidate had to converge and produce a finite GPS score on all three days within the per-fit budget of 75 s and 900 MiB sampled RSS. All 144 fits qualified. The best of 38 Huber trials averaged 31.60 km and the best of 10 Cauchy trials averaged 32.38 km. The full range of candidate means was 31.60–32.73 km.

Trial 14 selected Huber, strong-signal sigma 150.7048 Hz, weak-signal sigma 6,650.3923 Hz and transition 3.978766 sigma. The continuous search ranges were 150–1,500 Hz, 3–50 kHz and 0.75–4 sigma, sampled logarithmically. The selected strong-signal sigma and transition lie near search boundaries. They are empirical weights for this endpoint objective. The profile and training input hashes were frozen before the FOREST-19 fit. A fresh solve reproduced each selected training state within 10⁻⁷ in its SI components. Current constant-sigma L2 and screened L2 reproduced all eight historical endpoint scores.

Apply the frozen settings to a joint Doppler, azimuth and elevation batch. This example uses `ebn0_db` in the same order as the observation rows.

```python
import json
from pathlib import Path

import numpy as np
import tychonic as tc

settings = json.loads(Path("docs/forest-profile/profile.json").read_text())
profile = tc.ContactBiasFit(loss=settings["loss"], f_scale=settings["f_scale"])
strong = np.asarray(ebn0_db) >= settings["ebn0_boundary_db"]
sigma_hz = np.where(strong, settings["strong_hz"], settings["weak_hz"])
covariance = np.zeros((len(sigma_hz), 3, 3))
covariance[:, 0, 0] = sigma_hz**2
covariance[:, 1, 1] = np.deg2rad(settings["azimuth_sigma_deg"])**2
covariance[:, 2, 2] = np.deg2rad(settings["elevation_sigma_deg"])**2
```

Pass `covariance` to `tc.ObservationBatch` and `profile` to `tc.ODProblem`. [Python observation and solver APIs](python-api.md)

Use the Linux campaign environment with the original RF Parquet files under `validation/`, the pilot products under `artifacts/forest-results/`, and the provisioned Satkit data directory. From the repository root run

```sh
uv pip install --python .venv/bin/python -r scripts/requirements-forest-study.txt
.venv/bin/maturin develop --release --locked
export SATKIT_DATA="$HOME/.local/share/satkit-data"
export SATKIT_OFFLINE=1 POLARS_MAX_THREADS=2 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m scripts.forest_study train --output artifacts/forest-profile-repeat
.venv/bin/python -m scripts.forest_study evaluate --output artifacts/forest-profile-repeat
```

The output directory contains `trials.csv` with every attempted fit, `frozen.json` with the exact parameters and hashes, `comparison.csv` with the endpoint diagnostics, `contact-weights.csv` with per-contact and antenna summaries, and `evaluation.json` linking the holdout data to the freeze. Rerunning interrupted training reuses matching fit receipts and reconstructs the sampler with seed 20260503. Historical FOREST-19 baseline scores and pooled RF tail summaries from all four spacecraft were available when the search ranges were chosen. FOREST-19 contributed no objective values to the tuning study. This is one held-out spacecraft-day from the same campaign, with unverified full-day RF coverage. Its 4.54 km endpoint error exceeds the 1 km pilot target.
