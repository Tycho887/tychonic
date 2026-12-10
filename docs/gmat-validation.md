# GMAT orbit-fit validation

Of **24 noisy public-profile attempts**, **2** delivered an orbit within 10 m of GMAT at the last observation and **1** met that target at +24 h. Both public profiles returned an orbit in **8 of 12** noisy trials. On noiseless Doppler alone, both solvers returned in 4 of 4 regimes, with a maximum +24 h separation of **658.278 m**.

Each trajectory has one noiseless trial and 3 paired Gaussian-noise realizations. Distances are 3D norms. Paired statistics use only trials where both solvers returned an orbit. Paired values in an error cell give **median / worst**. A dash means there was no score for that quantity.

## Accuracy against GMAT on noisy data

| Regime | Profile | Returned | Next-hour RMSE (m) | +24 h error (m) | +24 h error (m/s) | Doppler RMS (Hz) | Median attempt (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LEO | Calibrated LM | 3/3 | 10.897 / 12.608 | 117.582 / 195.999 | 0.126 / 0.217 | 0.979 / 1.02 | 1.651 |
| LEO | Constrained | 3/3 | 13.586 / 17.812 | 129.876 / 260.712 | 0.144 / 0.289 | 0.9 / 0.928 | 4.889 |
| MEO | Calibrated LM | 3/3 | 717.508 / 794.908 | 965.523 / 1,181.964 | 0.13 / 0.178 | 0.99 / 0.992 | 0.199 |
| MEO | Constrained | 3/3 | 838.485 / 2,685.472 | 1,476.347 / 3,587.579 | 0.26 / 0.506 | 0.954 / 0.957 | 0.2 |
| GEO | Calibrated LM | 3/3 | 288.815 / 293.643 | 313.741 / 407.649 | 0.021 / 0.032 | 1.009 / 1.015 | 0.217 |
| GEO | Constrained | 2/3 | 32,238.332 / 37,103.27 | 50,603.585 / 56,656.225 | 3.69 / 4.135 | 1.009 / 1.013 | 0.967 |
| Lunar transfer | Calibrated LM | 3/3 | 2,524.578 / 3,422.234 | 3,785.504 / 4,088.388 | 0.015 / 0.018 | 0.982 / 0.99 | 0.252 |
| Lunar transfer | Constrained | 0/3 | — | — | — | — | 6.931 |

The next-hour RMSE uses 60 one-minute GMAT knots after the last measurement. Fit time covers the call to the optimizer. Worker time limits include startup and scoring, and count against availability.

| Regime | Profile | Delivery (m) | Delivery (m/s) | +1 h (m) | +1 h (m/s) |
| --- | --- | --- | --- | --- | --- |
| LEO | Calibrated LM | 12.158 / 12.162 | 0.011 / 0.012 | 14.109 / 17.762 | 0.014 / 0.015 |
| LEO | Constrained | 10.798 / 18.778 | 0.018 / 0.021 | 20.332 / 21.08 | 0.019 / 0.021 |
| MEO | Calibrated LM | 659.746 / 726.45 | 0.086 / 0.117 | 764.479 / 855.833 | 0.096 / 0.114 |
| MEO | Constrained | 767.544 / 2,597.91 | 0.173 / 0.359 | 937.33 / 2,751.44 | 0.171 / 0.375 |
| GEO | Calibrated LM | 261.763 / 289.842 | 0.00941 / 0.029 | 284.972 / 325.775 | 0.00839 / 0.03 |
| GEO | Constrained | 31,846.338 / 36,679.482 | 2.319 / 2.676 | 32,614.956 / 37,511.713 | 2.375 / 2.736 |
| Lunar transfer | Calibrated LM | 2,500.38 / 3,410.821 | 0.014 / 0.014 | 2,547.989 / 3,433.34 | 0.014 / 0.014 |
| Lunar transfer | Constrained | — | — | — | — |

## Delivery against the metre-scale target

| Regime | Profile | Delivery ≤10 m | +24 h ≤10 m | Mean R (m) | Mean T (m) | Mean N (m) |
| --- | --- | --- | --- | --- | --- | --- |
| LEO | Calibrated LM | 1/3 | 1/3 | 0.061 | -27.824 | 3.764 |
| LEO | Constrained | 1/3 | 0/3 | -0.225 | -115.49 | 0.966 |
| MEO | Calibrated LM | 0/3 | 0/3 | -20.607 | -217.689 | -15.399 |
| MEO | Constrained | 0/3 | 0/3 | -27.101 | 643.478 | -146.958 |
| GEO | Calibrated LM | 0/3 | 0/3 | -68.51 | -84.182 | 61.487 |
| GEO | Constrained | 0/3 | 0/3 | 1,929.325 | -50,560.454 | 704.924 |
| Lunar transfer | Calibrated LM | 0/3 | 0/3 | 1,580.717 | 847.171 | 753.519 |
| Lunar transfer | Constrained | 0/3 | 0/3 | — | — | — |

The denominator includes every noisy attempt. The signed components are mean estimate minus GMAT at +24 h in the radial, along-track and cross-track directions, over returned fits. Three noise realizations on one trajectory per regime cannot establish operational bias.

## Agreement between the public profiles

| Regime | Both returned | Delivery gap (m) | +1 h gap (m) | +24 h gap (m) | +24 h gap (m/s) |
| --- | --- | --- | --- | --- | --- |
| LEO | 3/3 | 6.001 / 22.036 | 11.926 / 18.807 | 73.753 / 124.526 | 0.082 / 0.135 |
| MEO | 3/3 | 1,115.917 / 2,035.652 | 1,103.606 / 2,022.531 | 1,074.056 / 2,691.054 | 0.213 / 0.381 |
| GEO | 2/3 | 31,720.679 / 36,560.136 | 32,515.354 / 37,428.779 | 50,332.033 / 56,429.3 | 3.672 / 4.12 |
| Lunar transfer | 0/3 | — | — | — | — |

Both profiles receive identical Doppler and pointing. Calibrated LM weights all three channels. ConstrainedFit estimates a Doppler bias per contact and enforces three hard pointing cones per contact. A gap can include both effects. At a representative GEO slant range of 40,000 km, the injected 0.01° angular standard deviation corresponds to about 7 km transverse to the line of sight per sample. A 0.05° cone half-width permits about 35 km. A small Doppler residual and feasible cones alone provide little evidence of metre-scale transverse accuracy in this geometry.

## Agreement on the same Doppler objective

| Regime | Both returned | Delivery gap (m) | +1 h gap (m) | +24 h gap (m) | +24 h gap (m/s) |
| --- | --- | --- | --- | --- | --- |
| LEO | 2/3 | 6.78e-06 / 9.46e-06 | 7.54e-06 / 9.92e-06 | 0.000266 / 0.00047 | 2.91e-07 / 5.14e-07 |
| MEO | 3/3 | 0.00109 / 0.041 | 0.0011 / 0.029 | 0.00163 / 0.033 | 2.75e-07 / 3.36e-06 |
| GEO | 0/3 | — | — | — | — |
| Lunar transfer | 1/3 | 33.624 / 33.624 | 33.556 / 33.556 | 32.681 / 32.681 | 0.000137 / 0.000137 |

Both solvers minimize whitened Doppler RSS after removing one constant per contact. The 24 LEO contacts share one initial state and one physical drag coefficient throughout the coast. An estimator with independently initialized or manoeuvre-separated arcs requires a separate validation. Both solvers use six Cartesian parameters on the high-altitude coasts. The public and control LM fits use a relative cost tolerance of 10⁻⁸.

## Noiseless observation results

| Regime | Profile | Delivery error (m) or failure | +1 h (m) | +24 h (m) | +24 h (m/s) | Doppler RMS (Hz) |
| --- | --- | --- | --- | --- | --- | --- |
| LEO | Calibrated LM | maximum iterations exceeded | — | — | — | — |
| LEO | Constrained | 4.064 | 5.805 | 8.666 | 0.012 | 0.048 |
| LEO | Projected LM | 4.064 | 5.805 | 8.667 | 0.012 | 0.048 |
| LEO | Projected constrained | 4.064 | 5.805 | 8.666 | 0.012 | 0.048 |
| MEO | Calibrated LM | 15.096 | 16.776 | 17.22 | 0.00148 | 0.00436 |
| MEO | Constrained | 10.116 | 3.616 | 8.933 | 0.00197 | 0.00205 |
| MEO | Projected LM | 10.112 | 3.611 | 8.929 | 0.00197 | 0.00205 |
| MEO | Projected constrained | 10.105 | 3.605 | 8.924 | 0.00197 | 0.00205 |
| GEO | Calibrated LM | 2.456 | 2.56 | 1.585 | 0.000641 | 0.000248 |
| GEO | Constrained | 428.609 | 431.629 | 501.733 | 0.037 | 0.000236 |
| GEO | Projected LM | 225.973 | 222.902 | 150.79 | 0.011 | 0.000235 |
| GEO | Projected constrained | 434.63 | 437.651 | 507.751 | 0.037 | 0.000236 |
| Lunar transfer | Calibrated LM | 387.983 | 395.851 | 557.713 | 0.00177 | 0.00252 |
| Lunar transfer | Constrained | ripopt stopped with NumericalError after 95 iterations | — | — | — | — |
| Lunar transfer | Projected LM | 4,338.006 | 4,344.269 | 4,626.332 | 0.019 | 0.00107 |
| Lunar transfer | Projected constrained | 4,336.742 | 4,342.981 | 4,624.681 | 0.019 | 0.00107 |

## Propagating the exact GMAT initial state

| Regime | Delivery (m) | +24 h (m) | Doppler RMS (Hz) | Az RMS (°) | El RMS (°) | Projected rank / sampled axes | Smallest scaled singular value | Drag RMS (σ) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LEO | 756.224 | 3,108.37 | 10.454 | 0.019 | 0.00652 | 7 / 7 | 4.833 | 7.073 |
| MEO | 0.26 | 0.398 | 0.00419 | 9.1e-05 | 5e-05 | 6 / 6 | 0.049 | — |
| GEO | 0.11 | 0.137 | 0.000352 | 4.62e-05 | 3.53e-05 | 6 / 6 | 9.89e-05 | — |
| Lunar transfer | 0.195 | 0.421 | 0.00264 | 9.94e-05 | 6.24e-05 | 6 / 6 | 0.000456 | — |

The orbit and observable errors above come from propagation and geometry alone. Rank and the smallest singular value use the bias-projected Doppler Jacobian at the common seed, scaled by 100 m in position, 0.1 m/s in velocity and 0.01 m²/kg in estimated drag. A small singular value indicates that a correction in that orbit direction produces little measurable Doppler. The last column gives Doppler sensitivity per 0.01 m²/kg in measurement sigmas for each sampled drag axis. For LEO the engines use different atmosphere models and geomagnetic inputs (GMAT MSISE90 with Kp 4, Tychonic NRLMSISE-00 with Ap 4). The propagation control includes both effects. A fitted LEO coefficient can absorb this mismatch, so agreement with the observed orbit alone does not validate the recovered spacecraft property.

## Replaying the controls

| Regime | Method | Noiseless +24 h solver gap (m) | +24 h shift on tightening (m) | Change in RSS | Tight solve |
| --- | --- | --- | --- | --- | --- |
| LEO | Projected LM | 0.000757 | 2.92e-05 | -1.76e-08 | Returned |
| LEO | Projected constrained | 0.000757 | — | — | 90 s worker time limit |
| MEO | Projected LM | 0.00891 | 0 | 0 | Returned |
| MEO | Projected constrained | 0.00891 | — | — | ripopt stopped with MaxIterations after 199 iterations |
| GEO | Projected LM | 658.278 | 0 | 0 | Returned |
| GEO | Projected constrained | 658.278 | 658.411 | -4.47e-07 | Returned |
| Lunar transfer | Projected LM | 1.908 | 0 | 0 | Returned |
| Lunar transfer | Projected constrained | 1.908 | — | — | ripopt stopped with MaxIterations after 199 iterations |

The two shift columns compare the tighter solve with its ordinary noiseless solve. The constrained tolerance changes from 10⁻⁵ to 10⁻⁷. The LM gradient, step and cost tolerances each tighten by a factor of ten.

| Regime | Absolute RSS replay difference | Control drag (m²/kg) | Selected excess (µrad) | Omitted excess (µrad) |
| --- | --- | --- | --- | --- |
| LEO | 1.94e-11 / 2.86e-11 | 0.03 / 0.03 | 0 / 0 | 0 / 0 |
| MEO | 4.83e-09 / 1.39e-08 | — | 0 / 0 | 0 / 0 |
| GEO | 9.97e-12 / 1.99e-11 | — | 0 / 0 | 314.246 / 613.571 |
| Lunar transfer | 2.61e-09 / 1.79e-08 | — | — | — |

These diagnostics include all ordinary returned fits. Projected RSS is recomputed from a separate propagation at each returned state. Cone excess is the positive angle beyond the 0.05° half-width.

| Regime | Noisy pairs | Absolute projected RSS gap |
| --- | --- | --- |
| LEO | 2 | 1.35e-07 / 2.04e-07 |
| MEO | 3 | 6.58e-09 / 1.51e-08 |
| GEO | 0 | — |
| Lunar transfer | 1 | 4.65e-09 / 4.65e-09 |

The objective gap uses the independently replayed projected RSS of each noisy pair.

## Availability on noisy data

| Regime | Method | Returned | Peak recorded RSS (MiB) | Reported failures |
| --- | --- | --- | --- | --- |
| LEO | Calibrated LM | 3/3 | 242.461 | — |
| LEO | Constrained | 3/3 | 241.297 | — |
| LEO | Projected LM | 3/3 | 241.367 | — |
| LEO | Projected constrained | 2/3 | 241.188 | 1 × 90 s worker time limit |
| MEO | Calibrated LM | 3/3 | 242.793 | — |
| MEO | Constrained | 3/3 | 241.496 | — |
| MEO | Projected LM | 3/3 | 241.352 | — |
| MEO | Projected constrained | 3/3 | 241.5 | — |
| GEO | Calibrated LM | 3/3 | 243.398 | — |
| GEO | Constrained | 2/3 | 242.418 | 1 × ripopt stopped with NumericalError |
| GEO | Projected LM | 0/3 | 241.84 | 3 × maximum iterations exceeded |
| GEO | Projected constrained | 0/3 | 241.871 | 3 × ripopt stopped with MaxIterations |
| Lunar transfer | Calibrated LM | 3/3 | 242.852 | — |
| Lunar transfer | Constrained | 0/3 | 241.547 | 2 × ripopt stopped with NumericalError, 1 × ripopt stopped with MaxIterations |
| Lunar transfer | Projected LM | 3/3 | 241.375 | — |
| Lunar transfer | Projected constrained | 1/3 | 241.367 | 2 × ripopt stopped with MaxIterations |

The memory figures include startup, propagation, optimization and scoring in each worker that reported a peak. Workers run serially under a 1 GiB address-space guard. The previous configuration exhausted that guard on GEO projected constrained seeds 2 and 3. [Original comparison](gmat-validation-baseline.md)

## Tracking coverage

| Regime | Epoch–station rows | Contacts | Stations | Tracking span (h) | Cadence (min) |
| --- | --- | --- | --- | --- | --- |
| LEO | 156 | 24 | California, Madrid, Canberra, Natal, Hartebeesthoek | 23.08 | 1 |
| MEO | 256 | 16 | California, Madrid, Canberra, Natal, Hartebeesthoek | 47.87 | 15 |
| GEO | 867 | 3 | Madrid, Natal, Hartebeesthoek | 72.00 | 15 |
| Lunar transfer | 411 | 11 | California, Madrid, Canberra, Natal, Hartebeesthoek | 47.98 | 15 |

Each regime represents one orbit, one station network and one seed displacement. The trial archive includes signed RTN errors and velocity norms at delivery, +1 h and +24 h, plus individual contact biases and solver failures. FOREST supplies the separate real-data comparison. [Benchmark and reproduction instructions](../benchmarks/gmat/README.md) · [Trial archive](../benchmarks/gmat/results.json.gz) · [FOREST results](forest-profile.md)
