# Python API reference · `tychonic`

Use `import tychonic as tc` for the names below. Methods are shown on an instance unless prefixed with a class name. A bare `*` introduces keyword-only arguments. Constructor arguments are also the field names on the data objects. For installation and a walkthrough, see the [Python guide](python.md). For the adapters that take `satkit.time`, see the [low-level reference](python-low-level.md).

| Task | Look up |
| --- | --- |
| [Prepare observations](#prepare-observations) | `GroundStation`, `ContactSamples`, `ObservationBatch`, `TrackingData`, Polars and TDM exports |
| [Initialize or publish an orbit](#initialize-or-publish-an-orbit) | `ForceModel`, `GaussianPrior`, `TleAgeUncertainty`, `TleInitialization`, `StateEstimate`, `OrbitalMarginal`, `TleCorrection` |
| [Fit observations](#fit-observations) | `fit_mee_sgp4`, `MeeFitOptions`, `fit_tle_correction`, `ODProblem`, `OptimizerProfile`, `CalibratedLM`, `ContactBiasFit`, `PassiveRFFit`, `ConstrainedFit`, `FitResult` |
| [Update a spacecraft catalogue](#update-a-spacecraft-catalogue) | `EnsembleFilter`, `OrbitEKFCatalogue`, `TleEpochUKFCatalogue`, `OrbitProcessNoise`, `TleProcessNoise` |
| [Read updates and resume processing](#read-updates-and-resume-processing) | `ReadingRef`, `FilterUpdate`, `FilterCheckpoint`, `SmoothedStep` |
| [Plan an acquisition](#plan-an-acquisition) | `SatFinder`, `OrbitUncertainty`, `AcquisitionReceiver`, `SearchSetup`, `SearchAction`, `SearchPlan`, `SearchState` |
| [Interpret types, errors, and versions](#types-errors-and-versions) | `Epoch`, `TLE`, `OMM`, `ParticleSampler`, `FitError`, `CovarianceError`, `RankDeficientError`, `__version__`, `__core_version__` |

## Prepare observations

### GroundStation and ContactSamples

```text
tc.GroundStation(antenna_id, latitude_deg, longitude_deg, altitude_m)
tc.ContactSamples(contact_id, station, epochs, carrier_hz=None, lock_state=None,
                  ebn0_db=None, observation_ids=None)
tc.ContactSamples.from_unix_seconds(contact_id, station, epoch_unix_s, *,
                                    carrier_hz=None, observation_ids=None,
                                    lock_state=None, ebn0_db=None) -> ContactSamples
```

A station identifies an antenna by string ID and WGS84 geodetic latitude, longitude (degrees), and altitude (metres). Group simultaneous readings from one contact UUID and station in a `ContactSamples`. Pass a sequence of UTC RFC 3339 strings in `epochs`, or use the factory with a finite, one-dimensional numeric column of POSIX seconds. The factory retains the numeric column for ingestion and exposes UTC labels through `.epochs` at microsecond resolution. Use UTC labels for leap seconds.

`carrier_hz` is the positive downlink carrier for RF measurements. Optical pointing alone can omit it. Optional columns each have one entry per epoch. `lock_state` records receiver lock (boolean), `ebn0_db` records measured Eb/N0 in dB, and `observation_ids` holds source-stable strings. Catalogue updates require these IDs. Give distinct readings at the same epoch distinct IDs within a contact and antenna.

### ObservationBatch

```text
tc.ObservationBatch(*, samples, covariance, doppler_hz=None, phase_difference_rad=None,
                    differential_doppler_hz=None, azimuth_rad=None, elevation_rad=None,
                    phase_baseline_enu_m=None, differential_baseline_enu_m=None,
                    tdm_metadata=TdmBatchMetadata())
```

Use one batch for simultaneous channels that share a `ContactSamples`. Each supplied measurement column has shape `(N,)` for `N` epochs. The covariance axes follow this order, skipping absent columns.

| Column | Measurement |
| --- | --- |
| `doppler_hz` | Signed downlink shift relative to the carrier, negative for recession, in Hz |
| `phase_difference_rad` | Continuous, unwrapped antenna-1 minus antenna-2 phase difference in radians |
| `differential_doppler_hz` | Antenna-1 minus antenna-2 Doppler shift in Hz |
| `azimuth_rad`, `elevation_rad` | Paired pointing angles in radians, with azimuth eastward from north and elevation above the horizon |

Supply at least one epoch and one channel. For `M` measurement components, `covariance` is the absolute measurement covariance in the corresponding units, shape `(M, M)` for all rows or `(N, M, M)` for individual rows. Each interferometric channel requires its own baseline argument. Both use antenna 1 minus antenna 2 in antenna 1's local east, north, up (ENU) coordinates in metres, shape `(3,)` or `(N, 3)`.

### TrackingData

`JobData` remains an alias for `TrackingData`. Existing jobs can be passed directly to all tracking workflows.

```text
tc.TrackingData(spacecraft_id, spacecraft_name=None, tdm_metadata=None)
job.add_joint(batch) -> None
job.add_doppler(samples, doppler_hz, *, sigma_hz) -> None
job.add_phase_difference(samples, phase_rad, *, baseline_enu_m, sigma_rad) -> None
job.add_differential_doppler(samples, differential_hz, *, baseline_enu_m, sigma_hz,
                            tdm_metadata=None) -> None
```

Create one job per spacecraft UUID. `spacecraft_name` is an optional display name. Each `add_*` call appends to the job's initially empty `batches` list. Pass an `ObservationBatch` to `add_joint` to preserve joint uncertainty. The three scalar-channel helpers take a `ContactSamples`, a measurement vector in the units above, and a positive finite standard deviation, either a scalar or one per row. They square the sigma to build the covariance. For phase and differential Doppler, `baseline_enu_m` has the same meaning and shapes as the corresponding batch baseline.

For example, two Doppler readings from one contact can share the same uncertainty.

```python
from uuid import UUID

import numpy as np
import tychonic as tc

station = tc.GroundStation("antenna-1", 40.0, -75.0, 100.0)
samples = tc.ContactSamples(
    UUID(int=1), station,
    ["2024-01-01T12:00:00Z", "2024-01-01T12:00:10Z"],
    carrier_hz=2.23e9, observation_ids=["read-1", "read-2"],
)
job = tc.TrackingData(UUID(int=7))
job.add_doppler(samples, np.array([-910.0, -920.0]), sigma_hz=0.5)
```

| Export method | Arguments and result |
| --- | --- |
| `job.to_polars()` | Returns a Polars DataFrame with a row per batch and epoch, including IDs, telemetry, measurements, baselines, and covariance. Install the `polars` extra. |
| `job.to_ccsds_tdm(*, products=("range_rate", "angles", "fdoa"))` | Returns a dictionary of KVN strings keyed by `(contact_id: UUID, antenna_id: str, product: str)`. |
| `job.export_to_ccsds_tdm(directory, *, products=("range_rate",), originator=None, creation_epoch=None, spacecraft_participant=None, antenna_participants=None)` | Writes the selected documents and returns a tuple of paths. Explicit metadata arguments override the stored fields for this call. An existing destination raises `FileExistsError`. |

### Tracking Data Messages

Install the `tdm` extra. Set `job.tdm_metadata` when preparing the job. Supply the issuing organization, UTC creation epoch, spacecraft participant name, and a mapping from local antenna IDs to TDM participant names. The optional `comments` sequence holds one header comment per entry. For a KSAT-issued product, use `originator="KSAT"`. Supply batch settings through `ObservationBatch.tdm_metadata` or the `add_differential_doppler` helper.

This example uses the two-epoch `samples` above. The two strings share a contact and a primary receiver.

```python
job = tc.TrackingData(UUID(int=7), tdm_metadata=tc.TdmMetadata(
    originator="KSAT", creation_epoch="2024-01-01T12:01:00Z",
    spacecraft_participant="1999-001A",
    antenna_participants={"antenna-1": "GS1", "antenna-2": "GS2"},
))
job.add_joint(tc.ObservationBatch(
    samples=samples, doppler_hz=np.array([-910.0, -920.0]),
    differential_doppler_hz=np.array([3.5, -2.0]),
    differential_baseline_enu_m=np.array([59.0, 3.0, 0.2]),
    covariance=np.eye(2),
    tdm_metadata=tc.TdmBatchMetadata(
        receive_band="S", second_antenna_id="antenna-2",
        integration_interval_s=1.0, integration_ref="END",
    ),
))
documents = job.to_ccsds_tdm()
range_rate = documents[samples.contact_id, "antenna-1", "range_rate"]
fdoa = documents[samples.contact_id, "antenna-1", "fdoa"]
```

The writer emits CCSDS TDM 2.0 Key-Value Notation with UTC epochs. Observations are chronological within each document. Equal epochs retain batch insertion order and row order. Each change in a product's segment metadata starts a new segment.

| Product | Measurement and metadata convention |
| --- | --- |
| `range_rate` | One-way spacecraft-to-ground downlink. `PARTICIPANT_1` is the spacecraft and `PARTICIPANT_2` the receiver. `MODE = SEQUENTIAL`, `PATH = 1,2`. Each `DOPPLER_INSTANTANEOUS` value is `−299792.458 × doppler_hz / carrier_hz` km/s, positive for recession. Each batch supplies its own carrier. KSAT A1-M4 illustrates a different measurement, coherent two-way frequency tracking. |
| `angles` | KSAT A2 antenna pointing. `PARTICIPANT_1` is the ground antenna and `PARTICIPANT_2` the spacecraft. Supply `receive_band` (`S`, `X`, or `Ka`) and `tracking_mode` (`PROGRAM`, `SCAN`, or `AUTO`) for each batch. The writer emits `ANGLE_TYPE = AZEL`, the KSAT `COMMENT TRACKING_MODE` metadata line, and paired `ANGLE_1` (azimuth east of north) and `ANGLE_2` (elevation) in degrees to six decimal places. |
| `fdoa` | One-way differential Doppler follows CCSDS 503.0-B-2 §§3.3.2.5 and 3.5.2.8. Participants 1, 2, and 3 are the spacecraft, primary receiver, and second receiver. In `MODE = SINGLE_DIFF`, CCSDS defines the value as `PATH_2 − PATH_1`. Setting `PATH_1 = 1,3` and `PATH_2 = 1,2` makes the unindexed `RECEIVE_FREQ` exactly the supplied primary-minus-secondary frequency difference in Hz. Supply `second_antenna_id`, `receive_band`, a positive `integration_interval_s`, and `integration_ref` (`START`, `MIDDLE`, or `END`). The epoch is a receive time at that point in the integration interval. |

The angle fixture reproduces the supplied KSAT A2 example. The supplied KSAT examples cover no FDOA product. The CCSDS sections above define that encoding. [KSAT A2 fixture](../python/tests/data/ksat_a2.tdm) · [CCSDS Tracking Data Message standard](https://ccsds.org/Pubs/503x0b2c1.pdf)

Pass a single product name or a sequence to either export method. Products with no observations contribute no entry. Phase-only jobs yield an empty dictionary. Explicitly requesting `"phase_difference"` raises `NotImplementedError`. The directory writer defaults to range rate and keeps the 0.2.0 filename `<contact>_<escaped-antenna>.tdm`. Angle and FDOA filenames use the prefixes `angles_` and `fdoa_`.

## Initialize or publish an orbit

### ForceModel

```text
tc.ForceModel(*, gravity_model="EGM2008", gravity_degree=4, gravity_order=4,
              sun_gravity=True, moon_gravity=True, use_space_weather=True,
              fixed_drag_m2_kg=0.0, integrator=None, abs_tolerance=1e-10,
              rel_tolerance=1e-13, regime=None, arc_min_altitude_m=None)
```

Pass a force model to a fit, EKF factory, or Cartesian arc export. `gravity_model` selects the geopotential and `gravity_degree` and `gravity_order` truncate its harmonics. The next three switches control solar gravity, lunar gravity, and space-weather inputs to the atmosphere. `fixed_drag_m2_kg` is the drag coefficient times area divided by mass. `integrator` selects a Satkit integration method (`None` uses the native OD default). `abs_tolerance` and `rel_tolerance` control integration error. For model and integrator names, see [PropagationSettings](python-low-level.md#propagationsettings-and-propagationconfig).

### Force selection for a tracking arc

Use the same force model for fitting, output-epoch transport and forecasting.

| Arc | Force choice and physical justification |
| --- | --- |
| LEO | Supply the spacecraft's effective `Cd A/m` in m²/kg and use weather appropriate to the epochs. Atmospheric density and the resulting along-track acceleration vary across revolutions. Estimate a single coefficient across contacts when the arc resolves it. For a short or weak arc, hold the spacecraft coefficient fixed. Both choices carry drag through the gaps between contacts. |
| MEO | A high-perigee coast can omit the atmospheric term and its fit parameter. Retain Earth harmonics and Sun and Moon gravity. Check eccentric transfer perigees as well as the observation altitudes. |
| GEO | A high-altitude coast uses six state parameters. Retain Earth's longitude-dependent gravity terms and lunisolar gravity. Check station-keeping manoeuvres and the spacecraft's solar radiation pressure sensitivity before applying a coast forecast. |
| Cislunar | Declare the minimum geocentric altitude for the actual coast and forecast. An outbound leg entirely above the atmosphere can omit drag. Earth departure or return through the atmosphere needs a spacecraft coefficient. The GMAT case covers an outbound Earth-centred coast before lunar periapsis. Lunar-orbit and close-flyby applications need separate lunar gravity and frame validation. |

`arc_min_altitude_m` is a caller-supplied conservative lower bound on geocentric radius minus the WGS84 equatorial radius over **the entire fit and forecast**, including unobserved intervals. Obtain it from a reference ephemeris or mission envelope and revisit it on extending the forecast or crossing a manoeuvre. Satkit's NRLMSISE-00 implementation applies drag below 1,000 km on this scale and for `Cd A/m > 1e-6`. The MEO, GEO and cislunar configurations require the bound. Below that cutoff they require an active spacecraft coefficient. This cutoff describes the implemented atmosphere's domain. The physical significance of upper-atmosphere drag for a particular area-to-mass ratio and duration still needs assessment.

```python
leo = tc.ForceModel(regime="leo", fixed_drag_m2_kg=0.022)
fixed_leo = tc.ConstrainedFit(full_fov_rad=fov, fit_drag=False)
fitted_leo = tc.CalibratedLM(fit_drag=True)
geo = tc.ForceModel(regime="geo", arc_min_altitude_m=35_000_000)
geo_fit = tc.ConstrainedFit(full_fov_rad=fov)
```

Record the force configuration, spacecraft properties, weather source and coverage, and the interval used to derive the altitude bound with each qualification run. All four models default to EGM2008 4×4 with Sun and Moon gravity. The GMAT comparison selects JGM3 4×4 to match its reference. Gravity truncation, atmosphere and weather errors, manoeuvres, and SRP can each consume the 1–10 m error budget. The STM fit currently excludes SRP, tides and relativity. Assess those omissions over the delivery horizon with spacecraft area, mass, attitude, eclipse history and operational ephemerides. On weak Doppler geometries, independent range or a calibrated prior can also be necessary. [GMAT validation](gmat-validation.md)

### Priors and TLE initialization

```text
tc.GaussianPrior(mean, sigma)
tc.TleAgeUncertainty(*, sigma_at_epoch, sigma_growth_per_day)
tc.TleInitialization(reference_tle, uncertainty)
```

- `GaussianPrior` supplies a mean and one standard deviation in the receiving argument's units, such as Hz for a Doppler bias or seconds for a TLE epoch offset.
- `TleAgeUncertainty` describes independent radial, along-track, and cross-track errors. Each vector has six entries, position (m) then velocity (m/s) in that axis order. Provide positive epoch sigmas and nonnegative growth in those units per day. At age `d` days each sigma is `sigma_at_epoch + abs(d) * sigma_growth_per_day`. The recipe exposes `name="rtn_linear_sigma"` and `version=1`.
- `TleInitialization` records the original two-line `reference_tle` and its `TleAgeUncertainty` recipe. Read this record from a TLE-seeded estimate to recover its inputs.

### StateEstimate and OrbitalMarginal

```text
tc.StateEstimate(epoch, position_m, velocity_m_s, *, covariance=None, drag_m2_kg=None,
                 doppler_bias_hz=None, tle_initialization=None)
tc.StateEstimate.from_tle(tle, *, at, uncertainty) -> StateEstimate
tc.OrbitalMarginal(epoch, state_si, covariance_si)
```

Construct a Cartesian estimate from its UTC epoch and GCRF position and velocity three-vectors in metres and m/s. Optional `drag_m2_kg` and `doppler_bias_hz` add estimated drag and additive Doppler bias. `estimate.covariance_order` lists the axes in order, starting with Cartesian position and velocity, followed by drag and bias when supplied. `covariance` is square in that order. `None` represents a point estimate. `tle_initialization` optionally records provenance.

Use `from_tle` with two TLE lines, evaluation epoch `at`, and a `TleAgeUncertainty` to obtain an SGP4/GCRF state. The factory rotates the six-axis uncertainty into GCRF and attaches the initialization record.

| Method | Arguments and result |
| --- | --- |
| `estimate.orbital_marginal()` | Returns an `OrbitalMarginal` at the same `epoch`. Its `state_si` is a six-vector and `covariance_si` is a copy of the 6×6 Cartesian block. Raises `CovarianceError` for a point estimate. |
| `estimate.to_tle(epochs, *, force_model, norad_catalog_id=None, international_designator=None)` | Fits SGP4 mean elements to a Cartesian arc spanning the estimate epoch and returns two checksummed TLE lines. A short arc can fail to constrain the fit. Supply the catalog number as an integer and the designator in full form, e.g. `25544` and `"1998-067A"`. Both must fit their TLE fields. |
| `estimate.to_omm(epochs, *, force_model, norad_catalog_id=None, international_designator=None)` | Fits the same arc and returns an OMM mapping. The optional identifiers populate `NORAD_CAT_ID` and `OBJECT_ID`. `TIME_SYSTEM` declares UTC and `EPOCH` includes six fractional digits without a zone suffix. |
| `estimate.to_oem(epochs, *, force_model, object_name, object_id, originator)` | Returns CCSDS OEM text with Cartesian GCRF samples in km and km/s. Supply strictly increasing UTC epochs. A covariance-bearing estimate contributes one GCRF orbital covariance block at its epoch when it lies within the inclusive sampled interval. |

### TleCorrection

```text
tc.TleCorrection(reference_tle, epoch, *, epoch_offset_s, doppler_bias_hz, covariance,
                 epoch_offset_rate_s_s=None)
tc.fit_tle_correction(data, *, reference_tle, epoch) -> TleCorrection
correction.to_tle(*, at=None) -> TLE
correction.to_omm(*, at=None) -> OMM
```

For a batch correction, supply simultaneous absolute Doppler, azimuth and elevation in each row of a `TrackingData`. Each batch supplies its own carrier and full measurement covariance. The fit starts at zero and estimates one receiver bias across the dataset.

```python
correction = tc.fit_tle_correction(tracking, reference_tle=tle, epoch=t0)
offset, rate = correction.epoch_offset_s, correction.epoch_offset_rate_s_s
tle_at_handoff = correction.to_tle(at=handoff_epoch)
```

At reading time `t`, the offset is `offset + rate * (t - t0)`, with time measured in seconds. A positive offset shifts the original TLE epoch later. SGP4 velocity, station geometry and pointing all refer to the actual reading time. The receiver bias adds to predicted Doppler in Hz. The fitted covariance uses the axes in `correction.covariance_order` (seconds, seconds per second, Hz). It comes from the full whitened measurement Jacobian. A batch with insufficient independent information raises `RankDeficientError`.

The two-state UKF uses a constant offset and receiver bias, with a 2×2 covariance in that order. It accepts two-state seeds. Both kinds of corrections export by shifting the reference TLE's element epoch and retaining its mean elements. The default export evaluates the offset at `correction.epoch`. Supply `at=` to evaluate it for a different handoff time. The offset rate, receiver bias and covariance stay on the correction object.

## Fit observations

### Calibrate Doppler against a reference orbit

Install the optional `tychonic[calibration]` extra to use the SciPy fit. Supply
Doppler from one spacecraft and receiver/RF stream across contacts. The
`carrier_hz` on each Doppler batch must equal the nominal frequency subtracted
from the recorded signal to form `doppler_hz`. Joint batches contribute only
their Doppler column. Select the observations to include before fitting.

```python
from tychonic import EstimateArc, fit_doppler_calibration

reference = EstimateArc.from_oem("smoothed-gnss.oem")
fit = fit_doppler_calibration(tracking, reference, lag_bounds_s=(-5.0, 5.0))
print(fit.center_frequency_hz, fit.timestamp_correction_s, fit.sigma_hz)
print(fit.bias_by_contact_hz)
```

An `EstimateArc` must cover all epochs shifted by the full range of lag bounds.
A two-line TLE tuple is propagated with SGP4. A `StateEstimate` requires an
explicit `force_model` for Cartesian propagation. The correction adds to each
recorded timestamp and applies to the spacecraft and station geometry together.
The reference orbit is held fixed. With a TLE, the estimates can absorb its
timing and velocity errors, so prefer an independently smoothed GNSS arc for
equipment calibration.

The shared center frequency scales the changing Doppler within each pass.
Each contact UUID gets its own constant bias. The fit uses a shared independent
Gaussian noise level estimated from the residuals, regardless of the input
covariance. Check `at_lag_bound` and `frequency_lag_covariance` before using
the corrections. The covariance has axes Hz and seconds and is available for
interior lag estimates. The result includes the log likelihood and observed
minus predicted residuals in Doppler-bearing batch and row order.

For a historical Doppler-only batch, add `timestamp_correction_s` to its
timestamps and set its carrier to `center_frequency_hz`. Subtract both
`center_frequency_hz - nominal_carrier_hz` and the contact's fitted bias from
its recorded Doppler. Use `sigma_hz` when calling `TrackingData.add_doppler`
with the corrected samples. A new contact has its own receiver bias.

### Fit SGP4 mean elements with Doppler and angles

`fit_mee_sgp4` takes a two-line TLE tuple or an SGP4 OMM mapping and returns a
corrected OMM at the seed epoch. For a Doppler-only update, the ICSSA default
estimates mean motion `n`, mean longitude `L`, and one additive frequency bias
in Hz per contact. Supply one contact UUID per pass.

```python
import satkit

tracking = tc.TrackingData(spacecraft_id)
for samples, shift_hz, sigma_hz in doppler_passes:
    tracking.add_doppler(samples, shift_hz, sigma_hz=sigma_hz)

fit = tc.fit_mee_sgp4(tracking, seed=tle)
predicted_position_m, predicted_velocity_m_s = satkit.sgp4(fit.corrected_omm, times)
tle_lines = fit.to_tle()
```

For angles on a separate schedule, append the angle batch to the same tracking
data. For simultaneous Doppler and pointing with correlated errors, supply all
three channels in a single batch with covariance axes in Hz, rad, rad.

```python
tracking.add_joint(tc.ObservationBatch(
    samples=pointing_samples, azimuth_rad=az, elevation_rad=el,
    covariance=pointing_covariance,
))
fit = tc.fit_mee_sgp4(
    tracking, seed=tle,
    options=tc.MeeFitOptions(active_elements=("n", "L", "h", "k"),
                             fixed_bias_hz={calibrated_contact_id: 0.0}),
)
```

The selectable coordinates are `n` in rev/day, `f, g = e (cos, sin)(Ω + ω)`,
`h, k = tan(i/2) (cos, sin)(Ω)`, mean longitude `L = Ω + ω + M` in radians,
and signed `bstar` in inverse Earth radii. Unselected coordinates retain their
seed values. This chart covers inclinations from 0° up to but excluding 180°.

Rust computes centered differences of the SGP4 state and chains the local
Doppler and angle derivatives through them. It solves the whitened,
column-normalized Jacobian by truncated SVD. `rcond` defaults to `1e-8` and
`max_iterations` to `50`. Inspect `fit.rank_deficient`, `fit.singular_values`,
and `fit.whitened_rss` when interpreting a sparse arc. At full rank,
`fit.covariance` gives the absolute joint covariance in `fit.parameter_names`
order, conditional on the fixed elements and biases. At reduced rank the result
contains the point estimate and `covariance=None`. Nonconvergence raises
`FitError`. Use the full-precision OMM for propagation and the TLE export for
consumers that require the two-line format. The corrected OMM preserves the seed
identity and epoch. Embedded source TLE lines, derived catalogue orbit sizes and
period, and source Cartesian covariance are omitted.

### ODProblem

```text
tc.ODProblem(data, *, initial_guess, force_model, profile, weighted_prior=None)
problem.solve(*, output_epoch=None) -> FitResult
```

Pass a spacecraft's `TrackingData`, a starting `StateEstimate`, a `ForceModel`, and one of the four profiles below. The optimizer starts at `initial_guess`. Only `weighted_prior` contributes independent Gaussian information. Supply it at the guess epoch, with positive-definite covariance over the exact fitted orbit axes (including drag when fitted). When reprocessing data already represented in a seed, pass the seed as the initial guess alone.

`solve` returns the estimate at `output_epoch` (UTC, default `initial_guess.epoch`), deterministically propagating the fitted covariance and cross terms when available. The latest contributing observation time is recorded separately.

### Solver profiles

```text
tc.OptimizerProfile(*, max_iterations=None)
tc.CalibratedLM(*, max_iterations=None, fit_drag=False, covariance=True,
                gradient_tolerance=None, step_tolerance=None, cost_tolerance=None)
tc.ContactBiasFit(*, max_iterations=None, fit_drag=False, loss="l2", f_scale=1.0,
                 gradient_tolerance=None, step_tolerance=None, cost_tolerance=None)
tc.PassiveRFFit(*, max_iterations=None, frequency_offset_hz, phase_offset_rad,
                drift_correlation_s, drift_sigma_rad, fit_drag=False,
                phase_baseline_sigma_m=None, differential_baseline_sigma_m=None)
tc.ConstrainedFit(*, max_iterations=None, full_fov_rad, pointings_per_contact=3,
                  loss="l2", f_scale=1.0, fit_drag=None)
```

`OptimizerProfile` is the settings base. Select a concrete profile for `ODProblem`. Each accepts an iteration limit (`None` uses the solver default). Where present, `fit_drag` adds drag to the fitted parameters. Its initial value comes from the guess or the force model's fixed drag.

| Profile | Use and arguments |
| --- | --- |
| `CalibratedLM` | Fit measurements with full calibrated covariance. `covariance=True` requests absolute state covariance, or posterior covariance with a weighted prior. Set it to `False` for a point fit. Optional gradient, parameter-step, and cost tolerances override native stopping criteria. |
| `ContactBiasFit` | Fit the orbit and one Doppler bias per contact. Supply a single carrier per contact, optional per-epoch Doppler sigmas, and independent, constant azimuth and elevation sigmas. L2 returns residual-scaled Schur covariance. Huber and Cauchy return a point estimate with quadratic soft pointing. |
| `PassiveRFFit` | Fit Doppler with optional continuous phase, and optionally differential Doppler alongside phase. Supply a diagonal weighted orbit prior, Gaussian priors on frequency (Hz) and phase (rad) offsets, and the correlation time (s) and stationary sigma (rad) of the phase drift. Optional baseline sigmas are three ENU standard deviations in metres for fitting the corresponding baseline corrections. Batches share the carrier, channels, and measurement covariance. In the three-channel case Doppler and differential Doppler share the antenna-1 noise. |
| `ConstrainedFit` | Fit orbit, optional drag, and contact biases under hard pointing cones. `full_fov_rad` is the full angular width. `pointings_per_contact` selects a count near closest approach or `"all"`. Each Doppler row can have its own sigma. The result is a point estimate. |

For `ConstrainedFit`, `fit_drag=None` selects a state-only solve when the named regime omits drag and a state-and-drag solve otherwise. Setting `fit_drag=False` uses the force model's fixed coefficient in both the fit and subsequent propagation. A fixed coefficient has no covariance axis. For named regimes, calibrated and quadratic contact LM tracking fits use a relative cost tolerance of `1e-8` unless explicitly overridden. This tolerance controls convergence in whitened measurement space. Assess metre accuracy against a reference ephemeris.

Python 0.2.6rc1 adds the `loss` and `f_scale` options to `ConstrainedFit`.
For example, `tc.ConstrainedFit(full_fov_rad=0.001, loss="huber", f_scale=2.0)`
caps the pull of Doppler residuals beyond two measurement standard deviations.
The default `"l2"` uses squared error. With `"cauchy"`, the pull of extreme
outliers falls toward zero and the local solution can depend on the initial
orbit. Both robust losses apply to the orbit and contact biases. The scale
must be finite and positive. [Loss formulas](constrained_range_rate.md)

For burst radios, `ContactBiasFit(loss="huber", f_scale=2)` sets the transition at twice each Doppler reading's own standard deviation. Supply the variances in the Doppler diagonal of the per-epoch observation covariance. The robust fit starts each contact bias at its median offset from the seed orbit. Each iteration estimates the orbit and all biases using reweighted Doppler residuals and the original soft pointing weights. The line search evaluates the combined robust Doppler and quadratic pointing objective. The iteration count and absolute scaled step and gradient tolerances apply to these joint updates. The cost tolerance checks both the actual cost change and the predicted local reduction relative to `1 + objective_cost`. [FOREST tuning results](forest-profile.md)

### FOREST burst-radio Doppler recipes

The FOREST replay used one frequency bias per pass, zero fixed drag and locked,
finite Doppler readings. Each reading had a measured Eb/N0. The Huber recipe
was frozen in the original campaign. The experimental Cauchy recipe was
selected for the smallest worst next-hour position RMSE on FOREST-16 through
-18. The table gives one 60-minute 3D position RMSE per spacecraft-day.

| Doppler-only recipe | FOREST-16 | FOREST-17 | FOREST-18 | FOREST-19 (held out) |
| --- | ---: | ---: | ---: | ---: |
| Huber | 14.58 km | 5.37 km | 2.11 km | 5.78 km |
| Experimental Cauchy | 6.76 km | 1.97 km | 3.75 km | 11.98 km |

FOREST-16 and -19 had qualified GNSS coverage at 57 and 36 of the 60 forecast
minutes respectively. The scores use all 60 minutes. Both recipes return
point estimates. [Campaign results and qualification criteria](forest-profile.md)

Supply a spacecraft UUID, a TLE-derived `StateEstimate` and one
`(ContactSamples, doppler_hz)` pair per pass. Each `ContactSamples` carries the
pass UUID, station, epochs, carrier in Hz and an aligned vector of finite
`ebn0_db` readings. Choose `loss="cauchy"` for the experimental fit.

```python
import numpy as np
import tychonic as tc


def fit_burst_doppler(spacecraft_id, seed, passes, loss="huber"):
    # Strong-signal sigma (Hz), weak-signal sigma (Hz), whitened loss scale.
    strong_hz, weak_hz, f_scale = {
        "huber": (150.70479565493463, 6650.392334324236, 3.9787657686418183),
        "cauchy": (305.79066618684453, 22955.680757162772, 0.7934996942511459),
    }[loss]
    tracking = tc.TrackingData(spacecraft_id)
    for samples, doppler_hz in passes:
        sigma_hz = np.where(np.asarray(samples.ebn0_db) >= 10.0, strong_hz, weak_hz)
        tracking.add_doppler(samples, doppler_hz, sigma_hz=sigma_hz)
    return tc.ODProblem(
        tracking,
        initial_guess=seed,
        force_model=tc.ForceModel(fixed_drag_m2_kg=0.0),
        profile=tc.ContactBiasFit(loss=loss, f_scale=f_scale),
    ).solve()
```

### FitResult

```text
tc.FitResult(*, estimate, last_contributing_epoch, used_weighted_prior, whitened_rss,
             iterations, covariance_method=None, rank=None, contact_bias_hz={},
             rf_parameters={}, rf_covariance=None, phase_drift_rad=None,
             max_pointing_violation_rad=None, objective_cost=None, doppler_weights=None)
```

Read these fields on the result of `solve()`. The two empty mappings shown above are created separately for each result.

| Field or property | Meaning |
| --- | --- |
| `estimate`, `output_epoch` | Fitted `StateEstimate` and its UTC epoch |
| `last_contributing_epoch` | Latest observation used in the objective or in a retained constraint |
| `used_weighted_prior`, `whitened_rss`, `iterations` | Whether an orbit prior contributed, weighted residual sum of squares, and solver iteration count |
| `covariance_method`, `rank` | Covariance method label and fitted system rank when reported |
| `contact_bias_hz` | Fitted Doppler biases keyed by contact UUID |
| `rf_parameters`, `rf_covariance`, `phase_drift_rad` | Full passive RF fit keyed by parameter name, covariance in that key order, and phase drift in input row order |
| `max_pointing_violation_rad` | Worst retained pointing-cone violation in a constrained fit, in radians |
| `objective_cost` | Objective at the returned orbit and biases for constrained and robust soft-contact fits. Constrained L2 returns half the whitened RSS. Soft-contact L2 retains its existing `None` value. |
| `doppler_weights` | For robust soft-contact fits, one dimensionless influence weight per Doppler row, in input batch and epoch order. The effective precision in Hz⁻² is this weight divided by the supplied Doppler variance in Hz². Other fits return `None`. |

## Update a spacecraft catalogue

### EnsembleFilter

```text
tc.EnsembleFilter.ekf(*, force_model, noise=OrbitProcessNoise(), gate=None,
                      retain_history=False, estimate_doppler_bias=True) -> OrbitEKFCatalogue
tc.EnsembleFilter.tle_epoch_ukf(*, noise, gate=None) -> TleEpochUKFCatalogue
tc.OrbitProcessNoise(*, acceleration_psd_m2_s3=0.0, bias_psd_hz2_s=0.0)
tc.TleProcessNoise(*, offset_psd_s2_s, bias_psd_hz2_s, max_offset_sigma_s, max_bias_sigma_hz)
```

Use the factories on the abstract `EnsembleFilter` to create an empty catalogue. `ekf` takes a `ForceModel` and tracks a Cartesian orbit and, by default, a Doppler bias per spacecraft. `OrbitProcessNoise` gives the common white-acceleration power spectral density per axis (m²/s³) and the independent bias random-walk rate (Hz²/s). Set `retain_history=True` to enable smoothing.

`tle_epoch_ukf` tracks an epoch offset and Doppler bias against a reference TLE. `TleProcessNoise` gives their random-walk rates in s²/s and Hz²/s and positive caps on their marginal standard deviations in s and Hz. For both factories, `gate` is a nonnegative normalized innovation squared (NIS) threshold. `None` disables gating.

| Shared method | Arguments and effect |
| --- | --- |
| `catalogue.add_spacecraft(spacecraft_id, initial)` | Register a new UUID with its seed. The concrete catalogues below specify the seed type and EKF-specific keywords. |
| `catalogue.drop_spacecraft(spacecraft_id)` | Remove the entry for this UUID. Returns `None`. |
| `catalogue.update(data)` | Apply one `TrackingData` to its spacecraft in stable epoch order and return a tuple of `FilterUpdate` records. Streamed rows require observation IDs. A rejected row retains its prediction. On a numerical row failure, earlier committed rows remain applied and the exception exposes `last_processed_reading`. |
| `catalogue.predict_to(epoch, *, ids=None)` | Advance the selected sequence of UUIDs, or every spacecraft by default, to the supplied UTC epoch. Returns `None`. |
| `catalogue.get_state(spacecraft_id)` | Return an independent current snapshot for this UUID, a `StateEstimate` for the EKF or `TleCorrection` for the UKF. |
| `catalogue.checkpoint(spacecraft_id)` | Return a `FilterCheckpoint` for this UUID including reading cursors and any retained history. |
| `catalogue.restore(checkpoint)` | Insert the saved entry into a catalogue with matching kind and settings. Requires a supported checkpoint version and a free UUID. Returns `None`. |

### OrbitEKFCatalogue

```text
tc.OrbitEKFCatalogue(*, force_model, noise, gate=None, retain_history=False, estimate_doppler_bias=True)
catalogue.add_spacecraft(spacecraft_id, initial, *, bias_prior_hz=None,
                         last_contributing_epoch=None) -> None
catalogue.smooth(spacecraft_id) -> tuple[SmoothedStep, ...]
```

Direct construction takes the same settings as `EnsembleFilter.ekf`, with an explicit `OrbitProcessNoise`. Seed the UUID with a covariance-bearing `StateEstimate`. With bias estimation enabled, a seed bias retains its cross-covariances. For a new bias supply an independent `GaussianPrior` in Hz via `bias_prior_hz`. A fitted drag value becomes that object's fixed propagation drag. Pass the fit's `last_contributing_epoch` to carry forward its evidence time. With retained history, `smooth` returns chronological RTS-smoothed (Rauch–Tung–Striebel) estimates for the UUID, including the prior epoch. See also the [shared catalogue methods](#ensemblefilter).

For a batch-to-live handoff, take `history` and `next_contact` from the same spacecraft and choose an `output_epoch` between the historical and incoming readings. Here `seed` is a Cartesian estimate, `forces` is a force model, and `profile` is a calibrated LM profile with covariance enabled.

```python
import tychonic as tc

def fit_and_update(history, next_contact, seed, forces, profile, output_epoch):
    problem = tc.ODProblem(history, initial_guess=seed, force_model=forces, profile=profile)
    fit = problem.solve(output_epoch=output_epoch)
    catalogue = tc.EnsembleFilter.ekf(force_model=forces)
    catalogue.add_spacecraft(
        history.spacecraft_id, fit.estimate, bias_prior_hz=tc.GaussianPrior(0.0, 5.0),
        last_contributing_epoch=fit.last_contributing_epoch,
    )
    updates = catalogue.update(next_contact)
    return updates, catalogue.get_state(history.spacecraft_id)
```

### TleEpochUKFCatalogue

```text
tc.TleEpochUKFCatalogue(*, noise, gate=None)
catalogue.add_spacecraft(spacecraft_id, initial) -> None
catalogue.replace_tle(spacecraft_id, tle, *, epoch, offset_prior_s) -> None
```

Direct construction takes the same settings as `EnsembleFilter.tle_epoch_ukf`. Seed the UUID with a `TleCorrection` whose initial offset and bias uncertainties fit within the configured caps. Updates take joint Doppler, azimuth, and elevation batches. To switch reference elements, pass the new two-line `tle`, the handoff `epoch`, and a `GaussianPrior` for the new offset in seconds. The handoff predicts to that epoch, keeps the predicted bias and its variance, and resets offset/bias cross-covariance to zero. See the [shared catalogue methods](#ensemblefilter).

## Read updates and resume processing

```text
tc.ReadingRef(contact_id, antenna_id, observation_id, epoch)
tc.GnssReadingRef(spacecraft_id, observation_id, epoch)
tc.FilterUpdate(batch_index, row_index, reading, accepted, normalized_innovation_squared, innovation=None)
tc.FilterCheckpoint(*, version, kind, spacecraft_id, estimate_epoch, last_contributing_epoch,
                    last_processed_reading, last_accepted_observation, payload)
tc.SmoothedStep(estimate, readings)
```

| Record | How to read it |
| --- | --- |
| `ReadingRef` | Source contact UUID, antenna and observation ID strings, and UTC reading time. This identifies a row even when two observations share an epoch. |
| `FilterUpdate` | Zero-based batch and row indices in the supplied job, the source `ReadingRef`, whether the correction was accepted, and its NIS statistic. |
| `FilterCheckpoint` | Persist the entire record, including opaque `payload` bytes. `version` is 1 and `kind` is `"orbit_ekf"` or `"tle_epoch_ukf"`. `spacecraft_id` identifies the entry. `estimate_epoch` includes prediction through gaps. `last_contributing_epoch` tracks the latest evidence. `last_processed_reading` includes gated rows and `last_accepted_observation` tracks accepted corrections. These last three fields may be `None`. |
| `SmoothedStep` | Augmented `StateEstimate` paired with a tuple of forward-pass `FilterUpdate` records at that epoch. A prediction-only epoch has an empty tuple. |

## Plan an acquisition

### OrbitUncertainty, AcquisitionReceiver, and SearchSetup

Angle defaults below use `radians(degrees)` to show their values in radians.

```text
tc.OrbitUncertainty(*, phase_sigma_s=20.0, inclination_sigma_deg=0.025,
                    raan_sigma_deg=0.035, mean_motion_sigma_rev_day=2.5e-4)
tc.AcquisitionReceiver(*, beam_fwhm_rad=radians(3), cutoff_rad=radians(3),
                       on_axis_ebn0_db_at_1000_km=20.0, acquire_ebn0_db=5.0,
                       acquisition_s=0.3)
tc.SearchSetup(station, start, *, receiver=AcquisitionReceiver(), search_duration_s=192.0,
               move_s=4.0, settle_s=0.5, listen_s=1.5, rate_rad_s=radians(1.10),
               acceleration_rad_s2=radians(1), elevation_mask_rad=radians(10),
               initial_az_el_rad=None, horizon=4, beam_width=40, candidate_count=17,
               candidate_extent_sigma=2.8, resample_ess_fraction=0.5)
```

- `OrbitUncertainty` sets independent Gaussian perturbations to orbital phase (seconds along the orbit, applied to mean anomaly), inclination (degrees), right ascension of the ascending node (degrees), and mean motion (revolutions/day).
- `AcquisitionReceiver` sets the full width at half maximum of the power beam, maximum off-axis angle, on-axis Eb/N0 at 1000 km, minimum Eb/N0 to acquire, and required acquisition dwell time in seconds.
- `SearchSetup` takes a `GroundStation`, UTC start epoch, and receiver. The search budget must contain whole move/settle/listen cycles. Rate and acceleration limit antenna slews in rad/s and rad/s². The elevation mask is in radians. To start away from nominal, give the antenna's initial (azimuth, elevation) pair in radians above the mask.
- `horizon` is the number of cycles optimized in the plan prefix. `beam_width` bounds the number of partial plans retained. `candidate_count` is a positive odd number of pointing candidates and `candidate_extent_sigma` sets their extent in prior standard deviations. A miss can trigger resampling when effective sample size falls below `resample_ess_fraction` times the particle count.

### SatFinder

```text
tc.SatFinder.from_tle(tle, *, setup, n_particles=160, distribution=OrbitUncertainty(),
                      rng=None) -> SatFinder
tc.SatFinder.from_hypotheses(nominal, hypotheses, weights, *, setup, rng=None) -> SatFinder
tc.SatFinder(*, nominal, setup, rng, n_particles, distribution=None, hypotheses=(), weights=None)
finder.plan() -> SearchPlan
finder.observe(*, acquired) -> None
finder.read_state() -> SearchState
```

Use `from_tle` to draw `n_particles` equally weighted orbits around the input TLE with an `OrbitUncertainty` or custom `ParticleSampler`. For an explicit pool, call `from_hypotheses` with a nominal TLE or OMM, a nonempty sequence of hypotheses in either format, and a vector of finite nonnegative weights with positive total mass. Both factories take a `SearchSetup` and an optional NumPy `Generator` to control sampling and resampling. For direct construction, supply the generator and count, plus either a distribution or a matching pool and weights.

Call `plan()` when ready, then execute the first timed action. After completing its listening interval call `observe(acquired=True)` for confirmed acquisition or `observe(acquired=False)` for a miss. If execution is interrupted, the action stays pending. Read the status and particle weights with `read_state()` before planning another cycle.

### SearchAction, SearchPlan, and SearchState

```text
tc.SearchAction(azimuth_rad, elevation_rad, listen_start, listen_end)
tc.SearchPlan(actions, acquisition_probability)
tc.SearchState(status, cycle, weights, ancestor_indices)
```

A `SearchAction` specifies the commanded azimuth and elevation in radians and the UTC start and end of listening. A `SearchPlan` holds a tuple of actions and the predicted acquisition probability over the remaining plan. `SearchState.status` is `"ready"`, `"awaiting_observation"`, `"acquired"`, or `"exhausted"`. `cycle` is the zero-based cycle counter. The normalized weight at index `i` belongs to the original hypothesis numbered `ancestor_indices[i]`, including after resampling.

## Types, errors, and versions

| Name | Meaning |
| --- | --- |
| `Epoch` | UTC RFC 3339 string, e.g. `"2024-01-01T12:00:00.250000Z"`. |
| `TLE`, `OMM` | A two-string tuple (element lines 1 and 2), or an Orbit Mean-Elements Message mapping with string keys and string or numeric values, respectively. |
| `ParticleSampler` | Callable `sampler(rng, count)` returning a finite NumPy array of shape `(count, 4)`. Columns are phase offset (s), inclination offset (deg), RAAN offset (deg), and mean-motion offset (rev/day). |
| `FitError(*args)` | Public error for solver and numerical failures during `ODProblem.solve()`. Inspect `__cause__` for the native exception. Catch this base class to include covariance failures. |
| `CovarianceError(*args)` | A `FitError` raised when the requested covariance is unavailable. |
| `RankDeficientError(rank, parameters)` | A `CovarianceError` carrying the rank of the whitened system and number of fitted parameters. Inspect `.rank` and `.parameters` on the exception. |
| `tc.__version__`, `tc.__core_version__` | Version strings for the Python package and the linked Rust core, respectively. |

## GNSS reference orbits and residuals (0.2.5)

`GnssFixBatch(spacecraft_id=..., epochs=..., fix_ids=..., frame=..., position_m=..., velocity_m_s=..., covariance=...)` takes one spacecraft's navigation fixes. Specify `GCRF` or `ITRF`. In ITRF, velocity is the time derivative observed in the rotating frame. Supply an N×3 position array and optionally an N×3 velocity array. The absolute covariance follows x, y, z, then vx, vy, vz in the declared frame, with either one shared positive-definite matrix or one per epoch. Full within-fix correlations are supported. Both fits assume independent errors between fixes. Use stable, unique string fix IDs within a batch. `from_gps_week_seconds(weeks, seconds_of_week, **fields)` accepts full GPS week numbers. Normalization uses Satkit's Earth orientation data and carries the velocity sweep into the state and covariance.

Pass a fix batch directly as the data argument to `ODProblem` with `CalibratedLM()` for a GNSS reference fit. For GNSS, an omitted `cost_tolerance` selects `1e-8` to accommodate numerical propagation error near the minimum of a nonzero residual sum of squares. An explicit tolerance overrides it. Its `FitResult` reports the same physical covariance, rank and prior information as calibrated ground fits. Use separate GNSS and ground fits to compare independent products.

```python
gnss_fit = tc.ODProblem(
    fixes, initial_guess=seed, force_model=forces, profile=tc.CalibratedLM()
).solve()
ekf = tc.EnsembleFilter.ekf(
    force_model=forces, estimate_doppler_bias=False, retain_history=True,
    noise=tc.OrbitProcessNoise(acceleration_psd_m2_s3=1e-8),
)
ekf.add_spacecraft(fixes.spacecraft_id, independent_prior)
updates = ekf.update_gnss(fixes)
reference = tc.EstimateArc.from_smoothed(ekf.smooth(fixes.spacecraft_id))
reference.write_oem("gnss.oem", object_name=name, object_id=designator, originator=agency)
```

The orbit EKF also accepts interleaved calls to `update(tracking_data)` and `update_gnss(fixes)` on one entry. Supply calls chronologically. Within a fix batch the filter sorts stably by epoch, preserves original row indices, and applies process noise once per elapsed interval. The usual seven-state catalogue estimates additive Doppler bias. The six-state option takes an orbital covariance and zero bias process noise. Supply a covariance-bearing prior at or before the first fix and consume each fix once. A gated fix retains its prediction and forward innovation. Orbit checkpoint version 2 stores GNSS reading identities and innovation vectors and restores version 1 RF checkpoints in bias-enabled catalogues.

### Saving and comparing trajectories

`estimate.to_arc(epochs, force_model=forces)` samples one fitted orbit, transporting its covariance and any estimated drag cross terms. `EstimateArc.from_smoothed(steps)` uses the RTS samples at their original epochs. An arc exposes strictly increasing UTC `epochs`, an N×6 GCRF `states_si` array, and a `covariances` mapping keyed by epoch. `arc.to_omm(...)` and `arc.to_tle(...)` fit the stored samples. Pass the usual identifiers and optionally `at=` for an in-arc mean-element epoch. The default epoch is the sample nearest the time midpoint.

`EstimateArc.from_oem(path)` reads Tychonic's single-segment Earth/GCRF/UTC KVN OEM 2.0 products, including sparse or off-grid orbital covariances. `arc.write_oem(path, **metadata)` preserves the loaded identifiers. `StateEstimate.from_oem(path, at=epoch)` and `arc.at(epoch)` return an orbital estimate. Between samples the state uses cubic Hermite interpolation of position and velocity. Covariance is available only at a stored covariance epoch. OEM files store orbital states and marginal covariances. Use catalogue checkpoints for estimator state and history.

```python
reference = tc.EstimateArc.from_oem("gnss.oem")
candidate = rf_fit.estimate.to_arc(reference.epochs, force_model=forces)
diff = candidate - reference
print(diff.statistics()["position_m"]["rms_3d"])
diff.to_csv("rf-minus-gnss.csv")
fixes.residuals_against(reference, updates=updates).to_csv("fix-residuals.csv")
```

Subtracting two states requires a shared epoch and yields one differential row. Subtracting two arcs requires identical grids. For other grids, `candidate.difference(reference, align="reference_to_candidate")` compares on candidate epochs within reference coverage, interpolates the reference, flags those rows and returns omitted candidate epochs in `excluded_epochs`. Every difference is candidate minus reference in SI. RTN projects both inertial differences on the reference radial, transverse and orbit-normal axes. Statistics give equal weight to each sample and include signed component means, component RMS, RMS of 3D norms, and maximum norm with its epoch.

`fixes.residuals_against(arc)` returns GCRF observed-minus-estimated residuals at the original fix epochs in input order. Coverage of every requested fix is required. Optional `updates=` adds pre-update innovations, NIS and acceptance flags to the exported table. Position-only fixes have three components. Differential and residual objects support CSV and optional Polars tables. Run the [synthetic verification example](../python/examples/verify_gnss.py) with an output directory to reproduce both product types.
