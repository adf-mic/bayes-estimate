#![allow(non_snake_case)]
#![allow(non_upper_case_globals)]

//! Test the edge dimensionality edge cases.

use nalgebra::{Const, Dyn, OMatrix, OVector};
use nalgebra::Vector2;
use std::f64;
use rand_core::RngCore;
use bayes_estimate::estimators::sir;
use bayes_estimate::estimators::sir::{SampleState, SampleStateDraw};
use fat_estimators::*;

mod fat_estimators;
mod simple;

#[test]
fn edge_case_zero_samples_sir() {
    // Test SIR estimator with zero samples will panic
    let mut rng: rand::rngs::StdRng = rand::SeedableRng::seed_from_u64(1u64);
    let samples: Vec<Vector2<f64>> = Vec::new(); // Empty sample set
    let mut state = SampleStateDraw {
        state: SampleState::equal_likelihood_samples(samples),
        rng: &mut rng
    };

    state.predict_sampled(|x, rng| *x);
    let mut roughener = |s: &mut sir::Samples<f64, Const<2>>, rng: &mut dyn RngCore| {
        sir::roughen_minmax::<f64, Const<2>>(s, 1., rng)
    };

    state.update_resample(&mut sir::standard_resampler, &mut roughener)
        .expect_err("Should have zero weights");
}

#[test]
fn edge_case_high_dimensional_state() {
    // Test estimator with a high-dimensional state
    let dim = Dyn(100); // 100-dimensional state
    simple::test_estimator(&mut zero_covariance(dim));
}