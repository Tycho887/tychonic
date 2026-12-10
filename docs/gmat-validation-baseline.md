# GMAT orbit-fit validation before regime-specific force selection

This historical run used the original seven-parameter constrained profile. The current results use explicit force selection and bounded integration. [Current validation](gmat-validation.md)

The two public profiles both returned an orbit in **3 of 12** noisy trials. On noiseless Doppler alone, both solvers returned in 4 of 4 regimes, with a maximum +24 h separation of **2.126 m**.

Each trajectory has one noiseless trial and 3 paired Gaussian-noise realizations. Distances are 3D norms. Paired statistics use only trials where both solvers returned an orbit. Each noisy error cell gives **median / worst**. A dash means there was no score for that quantity.

## Agreement between the public profiles

| Regime | Both returned | Delivery gap (m) | +1 h gap (m) | +24 h gap (m) | +24 h gap (m/s) |
| --- | --- | --- | --- | --- | --- |
| LEO | 0/3 | — | — | — | — |
| MEO | 3/3 | 1,115.918 / 2,035.669 | 1,103.607 / 2,022.545 | 1,074.057 / 2,691.069 | 0.213 / 0.381 |
| GEO | 0/3 | — | — | — | — |
| Lunar transfer | 0/3 | — | — | — | — |

Both profiles receive identical Doppler and pointing. Calibrated LM weights all three channels. ConstrainedFit estimates a Doppler bias per contact and enforces three hard pointing cones per contact. A gap can include both effects.

## Accuracy against GMAT on noisy data

| Regime | Profile | Returned | Next-hour RMSE (m) | +24 h error (m) | +24 h error (m/s) | Doppler RMS (Hz) | Median attempt (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LEO | Calibrated LM | 0/3 | — | — | — | — | 18.303 |
| LEO | Constrained | 3/3 | 13.586 / 17.812 | 129.877 / 260.712 | 0.144 / 0.289 | 0.9 / 0.928 | 3.272 |
| MEO | Calibrated LM | 3/3 | 717.508 / 794.908 | 965.523 / 1,181.964 | 0.13 / 0.178 | 0.99 / 0.992 | 0.27 |
| MEO | Constrained | 3/3 | 838.473 / 2,685.487 | 1,476.325 / 3,587.594 | 0.26 / 0.506 | 0.954 / 0.957 | 0.187 |
| GEO | Calibrated LM | 1/3 | 288.815 / 288.815 | 407.65 / 407.65 | 0.021 / 0.021 | 1.015 / 1.015 | 1.321 |
| GEO | Constrained | 0/3 | — | — | — | — | 3.09 |
| Lunar transfer | Calibrated LM | 2/3 | 2,169.881 / 2,524.606 | 3,173.888 / 3,785.547 | 0.014 / 0.018 | 0.97 / 0.982 | 0.392 |
| Lunar transfer | Constrained | 0/3 | — | — | — | — | 2.215 |

The next-hour RMSE uses 60 one-minute GMAT knots after the last measurement. Fit time covers the call to the optimizer. Worker time limits include startup and scoring, and count against availability.

| Regime | Profile | Delivery (m) | Delivery (m/s) | +1 h (m) | +1 h (m/s) |
| --- | --- | --- | --- | --- | --- |
| LEO | Calibrated LM | — | — | — | — |
| LEO | Constrained | 10.798 / 18.778 | 0.018 / 0.021 | 20.332 / 21.08 | 0.019 / 0.021 |
| MEO | Calibrated LM | 659.746 / 726.45 | 0.086 / 0.117 | 764.479 / 855.833 | 0.096 / 0.114 |
| MEO | Constrained | 767.533 / 2,597.926 | 0.173 / 0.359 | 937.317 / 2,751.454 | 0.171 / 0.375 |
| GEO | Calibrated LM | 289.842 / 289.842 | 0.00771 / 0.00771 | 284.972 / 284.972 | 0.00746 / 0.00746 |
| GEO | Constrained | — | — | — | — |
| Lunar transfer | Calibrated LM | 2,149.609 / 2,500.408 | 0.012 / 0.014 | 2,189.466 / 2,548.018 | 0.012 / 0.014 |
| Lunar transfer | Constrained | — | — | — | — |

## Agreement on the same Doppler objective

| Regime | Both returned | Delivery gap (m) | +1 h gap (m) | +24 h gap (m) | +24 h gap (m/s) |
| --- | --- | --- | --- | --- | --- |
| LEO | 0/3 | — | — | — | — |
| MEO | 1/3 | 0.00631 / 0.00631 | 0.00452 / 0.00452 | 0.00528 / 0.00528 | 4e-07 / 4e-07 |
| GEO | 0/3 | — | — | — | — |
| Lunar transfer | 2/3 | 65.784 / 127.401 | 65.676 / 127.19 | 65.223 / 126.392 | 0.00029 / 0.000565 |

Both solvers minimize whitened Doppler RSS after removing one constant per contact. LEO fits drag on both sides. The higher-orbit LM fixes drag to zero. The drag and rank checks below show whether the orbit is sensitive to this difference.

## LEO stopping-tolerance follow-up

After the initial LEO iteration-limit failures, both LM methods were rerun on the same inputs with only their relative cost tolerance changed from 10⁻¹² to 10⁻⁸. These noisy trial results use the original constrained solutions. The primary counts above use the original defaults.

| LM fit | Returned | +24 h error vs GMAT (m) | Both returned | +24 h gap vs constrained (m) |
| --- | --- | --- | --- | --- |
| Calibrated LM | 3/3 | 117.582 / 195.999 | 3/3 | 73.753 / 124.525 |
| Projected LM | 3/3 | 129.877 / 260.712 | 2/3 | 0.000158 / 0.000297 |

## Noiseless observation results

| Regime | Profile | Delivery error (m) or failure | +1 h (m) | +24 h (m) | +24 h (m/s) | Doppler RMS (Hz) |
| --- | --- | --- | --- | --- | --- | --- |
| LEO | Calibrated LM | maximum iterations exceeded | — | — | — | — |
| LEO | Constrained | 4.064 | 5.805 | 8.666 | 0.012 | 0.048 |
| LEO | Projected LM | 4.064 | 5.805 | 8.666 | 0.012 | 0.048 |
| LEO | Projected constrained | 4.064 | 5.805 | 8.666 | 0.012 | 0.048 |
| MEO | Calibrated LM | 15.098 | 16.779 | 17.223 | 0.00148 | 0.00436 |
| MEO | Constrained | 10.117 | 3.618 | 8.932 | 0.00197 | 0.00205 |
| MEO | Projected LM | 10.112 | 3.611 | 8.929 | 0.00197 | 0.00205 |
| MEO | Projected constrained | 10.121 | 3.62 | 8.936 | 0.00197 | 0.00205 |
| GEO | Calibrated LM | 2.455 | 2.56 | 1.585 | 0.000641 | 0.000248 |
| GEO | Constrained | 449.768 | 452.91 | 525.776 | 0.038 | 0.000236 |
| GEO | Projected LM | 225.972 | 222.9 | 150.788 | 0.011 | 0.000235 |
| GEO | Projected constrained | 226.182 | 223.111 | 150.999 | 0.011 | 0.000235 |
| Lunar transfer | Calibrated LM | 387.985 | 395.854 | 557.717 | 0.00177 | 0.00252 |
| Lunar transfer | Constrained | ripopt stopped with NumericalError after 37 iterations | — | — | — | — |
| Lunar transfer | Projected LM | 4,338.006 | 4,344.269 | 4,626.332 | 0.019 | 0.00107 |
| Lunar transfer | Projected constrained | 4,336.198 | 4,342.448 | 4,624.279 | 0.019 | 0.00107 |

## Propagating the exact GMAT initial state

| Regime | Delivery (m) | +24 h (m) | Doppler RMS (Hz) | Az RMS (°) | El RMS (°) | Projected rank / 7 | Drag RMS (σ) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LEO | 756.224 | 3,108.369 | 10.454 | 0.019 | 0.00652 | 7 | 7.073 |
| MEO | 0.26 | 0.398 | 0.00419 | 9.1e-05 | 5e-05 | 6 | 0 |
| GEO | 0.11 | 0.137 | 0.000352 | 4.62e-05 | 3.53e-05 | 6 | 0 |
| Lunar transfer | 0.195 | 0.421 | 0.00264 | 9.94e-05 | 6.24e-05 | 6 | 0 |

The orbit and observable errors above come from propagation and geometry alone. Rank uses the scaled, bias-projected Doppler Jacobian at the common seed. The final column measures the RMS change per 0.01 m²/kg of drag in Doppler sigmas. For LEO the engines use different atmosphere models and geomagnetic inputs (GMAT MSISE90 with Kp 4, Tychonic NRLMSISE-00 with Ap 4). The propagation control includes both effects.

## Replaying the controls

| Regime | Method | Noiseless +24 h solver gap (m) | +24 h shift on tightening (m) | Change in RSS | Tight solve |
| --- | --- | --- | --- | --- | --- |
| LEO | Projected LM | 0.000496 | 0 | 0 | Returned |
| LEO | Projected constrained | 0.000496 | — | — | 90 s worker time limit |
| MEO | Projected LM | 0.022 | 0 | 0 | Returned |
| MEO | Projected constrained | 0.022 | 0.021 | -2.2e-10 | Returned |
| GEO | Projected LM | 0.211 | 0.00105 | -1.02e-11 | Returned |
| GEO | Projected constrained | 0.211 | 0.135 | -2.29e-11 | Returned |
| Lunar transfer | Projected LM | 2.126 | 0.216 | -1.06e-10 | Returned |
| Lunar transfer | Projected constrained | 2.126 | 2.337 | -9.22e-11 | Returned |

The two shift columns compare the tighter solve with its ordinary noiseless solve. The constrained tolerance changes from 10⁻⁵ to 10⁻⁷. The LM gradient, step and cost tolerances each tighten by a factor of ten.

| Regime | Absolute RSS replay difference | Control drag (m²/kg) | Set drag to zero, max shift (m) | Selected excess (µrad) | Omitted excess (µrad) |
| --- | --- | --- | --- | --- | --- |
| LEO | 1.39e-11 / 2e-11 | 0.03 / 0.03 | — | 0 / 0 | 0 / 0 |
| MEO | 5.12e-13 / 9.41e-12 | 0.019 / 0.02 | 0 / 0 | 0 / 0 | 0 / 0 |
| GEO | 3.18e-18 / 6.29e-18 | 10,010.236 / 10,010.236 | 0 / 0 | 0 / 0 | 0 / 0 |
| Lunar transfer | 3.12e-11 / 3.69e-11 | 8,433.834 / 9,193.963 | 0 / 0 | — | — |

These diagnostics include all ordinary returned fits. Projected RSS is recomputed from a separate propagation at each returned state. The drag-to-zero check repropagates the same fitted state over the scored trajectory. A zero change in both orbit and projected Doppler at high altitude means the returned drag is unobservable here. Cone excess is the positive angle beyond the 0.05° half-width.

| Regime | Noisy pairs | Absolute projected RSS gap | Near zero drag / returned | Set drag to zero, Doppler RMS (Hz) |
| --- | --- | --- | --- | --- |
| LEO | 0 | — | 0/3 | — |
| MEO | 1 | 3.5e-09 / 3.5e-09 | 0/3 | 0 / 0 |
| GEO | 0 | — | 0/1 | 0 / 0 |
| Lunar transfer | 2 | 9.86e-08 / 1.85e-07 | 0/3 | 0 / 0 |

The objective gap uses the independently replayed projected RSS of each noisy pair. Near-bound counts include noiseless and noisy projected constrained solutions with fitted drag at or below 10⁻⁸ m²/kg.

## Availability on noisy data

| Regime | Method | Returned | Reported failures |
| --- | --- | --- | --- |
| LEO | Calibrated LM | 0/3 | 3 × maximum iterations exceeded |
| LEO | Constrained | 3/3 | — |
| LEO | Projected LM | 0/3 | 3 × maximum iterations exceeded |
| LEO | Projected constrained | 2/3 | 1 × 90 s worker time limit |
| MEO | Calibrated LM | 3/3 | — |
| MEO | Constrained | 3/3 | — |
| MEO | Projected LM | 2/3 | 1 × maximum iterations exceeded |
| MEO | Projected constrained | 2/3 | 1 × ripopt stopped with MaxIterations |
| GEO | Calibrated LM | 1/3 | 2 × maximum iterations exceeded |
| GEO | Constrained | 0/3 | 2 × ripopt stopped with NumericalError, 1 × ripopt stopped with MaxIterations |
| GEO | Projected LM | 0/3 | 3 × maximum iterations exceeded |
| GEO | Projected constrained | 0/3 | 1 × ripopt stopped with MaxIterations, 2 × 1024 MiB address-space limit |
| Lunar transfer | Calibrated LM | 2/3 | 1 × maximum iterations exceeded |
| Lunar transfer | Constrained | 0/3 | 2 × ripopt stopped with NumericalError, 1 × ripopt stopped with MaxIterations |
| Lunar transfer | Projected LM | 3/3 | — |
| Lunar transfer | Projected constrained | 2/3 | 1 × ripopt stopped with MaxIterations |

## Tracking coverage

| Regime | Epoch–station rows | Contacts | Stations | Tracking span (h) | Cadence (min) |
| --- | --- | --- | --- | --- | --- |
| LEO | 156 | 24 | California, Madrid, Canberra, Natal, Hartebeesthoek | 23.08 | 1 |
| MEO | 256 | 16 | California, Madrid, Canberra, Natal, Hartebeesthoek | 47.87 | 15 |
| GEO | 867 | 3 | Madrid, Natal, Hartebeesthoek | 72.00 | 15 |
| Lunar transfer | 411 | 11 | California, Madrid, Canberra, Natal, Hartebeesthoek | 47.98 | 15 |

Each regime represents one orbit, one station network and one seed displacement. The trial archive includes signed RTN errors and velocity norms at delivery, +1 h and +24 h, plus individual contact biases and solver failures. FOREST supplies the separate real-data comparison. [Benchmark and reproduction instructions](../benchmarks/gmat/README.md) · [Trial archive](../benchmarks/gmat/results-before-regimes.json.gz) · [FOREST results](forest-profile.md)
