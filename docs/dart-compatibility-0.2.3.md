# DART 2.2 compatibility issues for Tychonic Python 0.2.3

DART's offline suite at commit `7e3e342` had 84 passes and four failures with the published Tychonic Python 0.2.1 wheel (Rust core 0.10.1). Three tests stop at the same contact-bias fit. The fourth stops at Cartesian TLE export. Running its OMM and OEM checks independently exposed two further issues in the same export case.

## Contact-bias fit stopping tolerances

DART's `tests/fixtures/batch_lm.json` contains 80 Doppler and pointing observations across two contacts. The fit requests 200 iterations and the following Levenberg–Marquardt stopping tolerances.

| Setting | DART fixture | Tychonic 0.2.1 contact fit |
| --- | ---: | ---: |
| `gradient_tolerance` | `1e-4` | `1e-8` |
| `step_tolerance` | `1e-7` | `1e-12` |
| `cost_tolerance` | `1e-8` | `1e-12` |

`ContactBiasFit` accepts `max_iterations` and uses fixed values for all three tolerances. DART raises `OptimizerCapabilityError` before solving. A diagnostic run using the three native defaults exhausted the 200-iteration budget. Both failing EKF tests stop while fitting their seed orbit, before their first filter update.

**Suggested fix.** Add the three optional keyword arguments to `ContactBiasFit`, following `CalibratedLM`. Forward them through `_contacts` and the native binding into `LmSettings.grad_tol`, `x_tol`, and `f_tol` for `fit_varpro`. Omitted arguments should use the solver defaults. Update the native type stub with the binding. [Python profiles](../python/tychonic/api.py) · [Profile dispatch](../python/tychonic/_profiles.py) · [Contact solver binding](../python/src/profiles.rs) · [Calibrated LM binding](../python/src/solve.rs) · [Native signatures](../python/tychonic/_native.pyi)

**Acceptance.** The requested tolerances should yield a fit within 200 iterations, two contact biases, and a 6×6 orbital covariance from the residual-scaled Schur complement. With the last three observations held out, the EKF should accept all three updates. Restoring the orbit-plus-bias checkpoint after two updates should reproduce the final state and Doppler bias of the uninterrupted run.

## Cartesian orbit products

The export test starts from a successful calibrated fit with a stored GCRF state and covariance. It requests a two-hour arc centered on the estimate, sampled every 300 seconds (25 epochs).

### Fitted TLE and OMM identity

The reference has NORAD catalogue number `25544` and international designator `1998-067A`. Both fitted products round-trip as `0` and `UNKNOWN`. The DART test stops on the TLE identity check.

Let `StateEstimate.to_tle()` and `.to_omm()` accept source identifiers. Apply them to the fitted elements before serializing either format. Reparse both products, recover the two reference identifiers, and verify both TLE line checksums. [Mean-element serialization](../python/src/solve.rs)

### OEM covariance

`StateEstimate.to_oem()` emits the state samples and zero covariance blocks, although the arc contains the estimate epoch and the estimate carries a 6×6 covariance.

When the estimate has a covariance and its epoch falls within the arc, emit one KVN covariance block at that epoch. Write the lower triangle of the Cartesian orbital covariance in GCRF. Convert both axes from metres and metres per second to kilometres and kilometres per second. An independent OEM reader should recover the stored matrix after multiplying by `1e6`. [OEM writer](../python/tychonic/_exports.py)

### OMM epoch interoperability

The OMM declares `TIME_SYSTEM=UTC` and emits `EPOCH=2024-01-01T12:00:00.000000Z`. DART's independent reader, `sgp4.omm.initialize` from sgp4 2.27, raises `ValueError: unconverted data remains: Z`. For compatibility with this reader, emit `2024-01-01T12:00:00.000000` for that epoch and retain `TIME_SYSTEM=UTC`. Pass the emitted mapping directly to the reader and verify the parsed epoch and propagated positions.

Across all 25 epochs, the largest separation from the OEM was 0.305 km for TLE and 0.304 km for OMM, within the fixture's 1 km tolerance. The OMM comparison used the exported mapping with only the trailing `Z` removed in memory. [Python workflow tests](../python/tests/test_workflows.py)

## Downstream verification

After upstream verification and wheel publication, DART can update its pin and lockfile, pass the three tolerances to `ContactBiasFit`, and supply the stored reference identifiers to the Cartesian exporters. Run the four acceptance cases from the DART checkout with its offline Satkit test data available.

```bash
uv run pytest -q \
  tests/test_central_contracts.py::test_multi_pass_fit_has_covariance_and_two_contact_biases \
  tests/test_central_contracts.py::test_ekf_uses_native_covariance_and_reports_all_updates \
  'tests/test_catalogue.py::test_bias_checkpoint_survives_sequential_restart[auto]' \
  tests/test_catalogue.py::test_export_uses_stored_orbit_and_real_object_identity
```
