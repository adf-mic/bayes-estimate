//! Test the observe_with_diagnostics functionality

use bayes_estimate::estimators::unscented::UnscentedState;
use bayes_estimate::models::{FunctionalObserver, FunctionalObserverDiagnostics, KalmanEstimator, KalmanState};
use bayes_estimate::noise::CorrelatedNoise;
use nalgebra::{Matrix1, Matrix2, Vector1, Vector2};

#[test]
fn test_observe_with_diagnostics_simple() {
    // Create a simple 2D state filter
    let state = KalmanState {
        x: Vector2::new(0.0, 0.0),
        X: Matrix2::new(1.0, 0.0, 0.0, 1.0),
    };

    let mut ukf = UnscentedState::from_kalman_state(state, 1e-3_f64, 2.0_f64).unwrap();

    // Observation model: observe only the first state
    let h = |x: &Vector2<f64>| Vector1::new(x[0]);

    // Noise
    let noise = CorrelatedNoise {
        Q: Matrix1::new(0.1_f64 * 0.1_f64),
    };

    // Measurement matching the state
    let z = Vector1::new(0.0);

    // Observe with likelihood
    let result = ukf.observe_with_diagnostics(&z, h, &noise).unwrap();

    // The log-likelihood should be finite
    assert!(result.log_likelihood.is_finite(), "Log-likelihood should be finite");

    // Innovation should be zero (measurement matches prediction exactly)
    assert!(result.innovation.norm() < 1e-10, "Innovation should be near zero");

    // Innovation covariance should be positive definite (diagonal > 0)
    assert!(
        result.innovation_covariance[(0, 0)] > 0.0,
        "Innovation covariance should be positive"
    );

    println!("Log-likelihood: {}", result.log_likelihood);
    println!("Innovation: {}", result.innovation);
    println!("Innovation covariance: {}", result.innovation_covariance);
}

#[test]
fn test_observe_with_diagnostics_nonzero_innovation() {
    // Create a simple 2D state filter
    let state = KalmanState {
        x: Vector2::new(0.0, 0.0),
        X: Matrix2::new(1.0, 0.0, 0.0, 1.0),
    };

    let mut ukf = UnscentedState::from_kalman_state(state, 1e-3_f64, 2.0_f64).unwrap();

    // Observation model
    let h = |x: &Vector2<f64>| Vector1::new(x[0]);

    let noise = CorrelatedNoise {
        Q: Matrix1::new(0.1_f64 * 0.1_f64),
    };

    // Measurement that doesn't match the state
    let z = Vector1::new(1.0);

    let result = ukf.observe_with_diagnostics(&z, h, &noise).unwrap();

    // The log-likelihood should be finite and negative (unlikely measurement)
    assert!(result.log_likelihood.is_finite(), "Log-likelihood should be finite");
    assert!(
        result.log_likelihood < 0.0,
        "Log-likelihood should be negative for unlikely measurement"
    );

    // Innovation should not be zero
    assert!(result.innovation.norm() > 0.5, "Innovation should not be near zero");

    println!("Log-likelihood: {}", result.log_likelihood);
    println!("Innovation: {}", result.innovation);
}

#[test]
fn test_likelihood_consistency_with_state_update() {
    // Verify that observe() and observe_with_diagnostics() produce the same state update
    let state1 = KalmanState {
        x: Vector2::new(1.0, 2.0),
        X: Matrix2::new(0.5, 0.1, 0.1, 0.3),
    };
    let state2 = KalmanState {
        x: Vector2::new(1.0, 2.0),
        X: Matrix2::new(0.5, 0.1, 0.1, 0.3),
    };

    let mut ukf1 = UnscentedState::from_kalman_state(state1, 1e-3_f64, 2.0_f64).unwrap();
    let mut ukf2 = UnscentedState::from_kalman_state(state2, 1e-3_f64, 2.0_f64).unwrap();

    let h = |x: &Vector2<f64>| Vector1::new(x[0] + 0.5 * x[1]);
    let noise = CorrelatedNoise {
        Q: Matrix1::new(0.01_f64),
    };
    let z = Vector1::new(1.8);

    // Apply observe
    ukf1.observe(&z, &h, &noise).unwrap();

    // Apply observe_with_diagnostics
    let _result = ukf2.observe_with_diagnostics(&z, &h, &noise).unwrap();

    // States should be identical
    let state1_after = ukf1.kalman_state().unwrap();
    let state2_after = ukf2.kalman_state().unwrap();

    approx::assert_relative_eq!(state1_after.x, state2_after.x, epsilon = 1e-10);
    approx::assert_relative_eq!(state1_after.X, state2_after.X, epsilon = 1e-10);
}
