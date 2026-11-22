//! Verify the whitened GNSS Jacobian independently of the EKF measurement update.
use tychonic::{
    kernels::{ParameterMode, PropagationConfig, od_prop_settings},
    measurements::{FixFrame, GnssBatch},
    numeris::{DynMatrix, DynVector},
    optim::ODProblem,
    satkit::{Duration, Instant},
};

#[test]
fn multi_epoch_gnss_derivatives_match_centered_differences() {
    let t = Instant::from_unixtime(1704110400.25);
    let times = vec![
        t + Duration::from_seconds(23.),
        t,
        t + Duration::from_seconds(68.),
    ];
    let mut settings = od_prop_settings();
    settings.use_spaceweather = false;
    let config =
        PropagationConfig::new(t, settings, ParameterMode::StateOnly { fixed_drag: 0.02 }).unwrap();
    let initial = [7.0e6, 1e5, 2e5, -100., 7400., 150.];
    let x = DynVector::from_slice(&initial);
    let p = DynMatrix::from_fn(6, 6, |i, j| if i == j { 4.0 } else { 0.1 });
    let batch = GnssBatch::new(
        times,
        vec![DynVector::from_slice(&initial); 3],
        vec![p; 3],
        FixFrame::Gcrf,
    )
    .unwrap();
    let problem = ODProblem::from_gnss(config, &batch).unwrap();
    let evaluation = problem.evaluate(&x).unwrap();
    for j in 0..6 {
        let step = if j < 3 { 2. } else { 0.02 };
        let mut plus = DynVector::from_slice(&initial);
        plus[j] += step;
        let mut minus = DynVector::from_slice(&initial);
        minus[j] -= step;
        let a = problem.evaluate(&plus).unwrap();
        let b = problem.evaluate(&minus).unwrap();
        for i in 0..problem.rows() {
            let fd = (a.residual[i] - b.residual[i]) / (2. * step);
            let analytic = evaluation.jacobian[(i, j)];
            assert!(
                (analytic - fd).abs() < 3e-5 * fd.abs().max(1.0),
                "row {i} column {j}: {fd} vs {analytic}"
            );
        }
    }
}
