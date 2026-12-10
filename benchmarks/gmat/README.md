# Reproduce the GMAT orbit-fit comparison

The published benchmark uses four independent GMAT trajectories and three noisy realizations per trajectory. Trial zero uses the same tracking geometry with zero injected noise. The historical results are archived separately. [Original comparison](../../docs/gmat-validation-baseline.md)

The original larger sweep was interrupted during host memory pressure. The published sample uses the first three preassigned seeds for every regime and includes every attempt. [Results](../../docs/gmat-validation.md)

## Replay

From the repository root, use the checkout’s release-mode Python extension on Linux or WSL. The tighter constrained control uses a private binding to the existing Rust solver tolerance. Activate the environment used for the project and build with `maturin develop --release --locked -j 1`. Set `SATKIT_DATA` to the directory containing Satkit’s DE440 ephemeris and Earth-orientation files.

```bash
export SATKIT_DATA="$HOME/.local/share/satkit-data"
export SATKIT_OFFLINE=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1
python -m benchmarks.gmat run --output artifacts/gmat/replay.json.gz
python -m benchmarks.gmat report --input artifacts/gmat/replay.json.gz --output artifacts/gmat/replay.md
python -m pytest -q benchmarks/gmat
```

The runner starts one low-priority, single-core worker at a time. Each worker has 1 GiB of address space and 90 seconds of wall time including startup and scoring. It records a resource-limited attempt when a fit reaches a guard. Completed attempts are checkpointed atomically in `artifacts/gmat/checkpoints`, keyed by implementation, native binary, versions, limits and input hashes. Repeat the same command to resume. Supply a fresh `--checkpoints` directory to measure a fresh run. For a short replay, use `--cases meo --trials 0`. The published Markdown can be regenerated directly with `python -m benchmarks.gmat report`.

The Rust propagation regressions also exercise the step guard with an active LEO drag coefficient in both parameterizations, preserve the cumulative state-transition matrix across segment boundaries, and compare full-day lower-order integrations against endpoint propagation.

```bash
cargo test --locked --release -j 1 --test propagation -- --test-threads=1
```

## Rebuild the references

GMAT is required only for regeneration. Point the command at an unpacked Linux R2025a distribution. It redirects GMAT’s output to a temporary directory. The following command writes regenerated fixtures to the artifacts directory for comparison with the published hashes.

```bash
python -m benchmarks.gmat generate --gmat-root "$HOME/GMAT/R2025a" --output-dir artifacts/gmat/regenerated
diff benchmarks/gmat/fixtures/hashes.json artifacts/gmat/regenerated/hashes.json
```

GMAT reports spacecraft position and velocity in Earth-centered ICRF and GMAT EarthFixed at exact one-minute target epochs. The generator checks GMAT UTCModJulian against the declared UTC grid (30 µs tolerance) before converting km and km/s to SI. At the start, midpoint and end it independently rotates EarthFixed position to GCRF with Satkit and checks the direction to within one arcsecond. The release, force files, Earth-orientation files, ephemeris, canonical mission script and measured frame check are recorded with the fixtures. [Case definitions](cases.json) · [GMAT mission template](coast.script.in) · [Provenance](fixtures/provenance.json)

Earth gravity uses JGM3 at degree and order four with Sun and Moon perturbations. GMAT uses DE405, Tychonic uses DE440. Both omit SRP, tides and relativity. In LEO, GMAT uses MSISE90 with F10.7 and F10.7A at 150 and Kp at 4. Satkit uses NRLMSISE-00 with its space-weather inputs disabled, giving F10.7 and F10.7A of 150 and Ap of 4. The geomagnetic activity differs between the two engines because Kp and Ap have different scales. The true LEO drag parameter is 0.022 m²/kg. GMAT disables drag for the other three cases. The exact-initial-state control measures the combined trajectory and observable differences introduced by these choices and by the two engines’ frame and integration methods.

The cislunar seed comes from the R2025a `Ex_LunarTransfer.script` B-plane targeter. On its converged outbound pass, at 60,000 km geocentric radius, we exported the Earth-centered ICRF state on 24 July 2014 at 00:39:27.211 UTC. The sample’s next periapsis at the Moon was 28 July at 22:07 UTC. The benchmark propagates a three-day unpowered coast starting from that exported state.

## Measurements and scoring

- Stations are fixed WGS84 geodetic sites. Subtract the site position from GMAT EarthFixed position, project the rotating-frame spacecraft velocity along this line of sight, and form one-way Doppler as −carrier × range rate / speed of light. Azimuth is eastward from north and elevation is above the local horizontal. These are simultaneous geometric observables at the epoch, without signal light-time, aberration or media corrections. A five-point slant-range difference checks the sign and scale of the analytic range rates.
- A contact is a contiguous visible interval above 10° elevation at one station. LEO samples each minute, the other regimes every 15 minutes from the start of visibility. Keep contacts with at least three retained epochs. Each fixture contains the initial state, the clean observations as `[minute, station_index, contact_index, Hz, az_rad, el_rad]`, and the exact 62 scoring knots. The final measurement defines delivery. Knots 1–60 are the following hour and knot 61 is +24 h.
- Every fit starts at the reference epoch with the Cartesian offset `[300, −400, 200] m` and `[0.15, −0.10, 0.20] m/s`. All use the same tracking rows, independent standard deviations of 1 Hz and 0.01° per angle, a 2.23 GHz carrier, L2 loss, zero injected contact bias and no prior. PCG64 draws one joint noise matrix per case and seed. The frozen noiseless data and noise draws are independent of the Tychonic fit.
- The calibrated and hard-cone profiles use Doppler and pointing. The matched-objective control uses Doppler alone, with one projected bias per contact. Its independent RSS replay propagates the fitted state, removes the residual mean within each pass and sums squared whitened residuals. Both controls estimate drag in LEO. All high-altitude fits have six orbit parameters. The independent rank calculation perturbs only fitted coordinates, by 100 m, 0.1 m/s and, in LEO, 0.01 m²/kg. The named tracking profiles use a relative LM cost tolerance of 10⁻⁸.
- Force selection uses the complete one-minute GMAT trajectory from initialization through the end of the forecast. The sampled minimum altitudes are 542 km in LEO, 19,916 km in MEO, 35,742 km in GEO and 53,622 km on the outbound lunar leg. On the three high coasts we subtract a 1,000 km allowance for between-knot motion. Peak sampled speed on the high coasts is below 4 km/s. All four fits retain the same Sun, Moon and Earth gravity terms. The LEO coefficient acts through tracking gaps and forecasting. [Force selections and limitations](../../docs/python-api.md#force-selection-for-a-tracking-arc)
- The dense STM sampler retains at most one day of adaptive Runge–Kutta history at a time (one hour for the lower-order RKTS54 and RKV65 integrators), with at most 4,096 attempted steps per segment and the caller's cumulative step limit per direction. With RKV98, the 21 stage matrices of a 6×7 augmented state occupy at most 27.6 MiB per segment. Ephemeris data, observations, solver workspace and returned samples also occupy memory. The native propagator returns an integration error on exhausting its budget.
- As a memory regression, the two original failing GEO inputs were also replayed once through the legacy seven-parameter public configuration, with the same 1 GiB guard. Seeds 2 and 3 reached ripopt's iteration limit at 241.95 and 241.98 MiB peak RSS. Only the regime-aware six-state results enter the GEO accuracy tables. To repeat the allocator check, use the original projected Doppler data for those seeds with an unlabelled JGM3 force model, default constrained profile and the bounded worker environment.

The gzip archive is UTF-8 JSON. Each `records` entry contains the case, trial, input hash, solver statuses, fit runtimes, peak RSS for completed workers, fitted states and per-contact biases, signed truth-frame RTN errors, and the direct pairwise comparisons. The `environment` object records package versions, input hashes, schedule coverage and worker limits. The archive also records the force-model settings for each regime and the checkpoint fingerprint. RTN components are estimate minus GMAT for the truth comparisons and LM minus constrained for the solver pairs, expressed in the GMAT truth frame. The small sample describes these four specific orbits and station schedules. Flight-data validation is available separately. [FOREST campaign](../../docs/forest-profile.md)
