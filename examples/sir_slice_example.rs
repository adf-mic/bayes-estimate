//! Operation of a Bayesian sample state estimator in a simple example.
//!
//! A Sampling Importance Resampling position estimator.

use na::{U2, Vector2};
use nalgebra as na;
use num_traits::Pow;
use rand::{Rng, RngCore};

use bayes_estimate::estimators::{sir, sir_slice};
use bayes_estimate::models::Estimator;
use sir_slice::SliceSampleState;
use nalgebra::{Dynamic, MatrixSliceMut, U1};
use nalgebra::storage::{RStride, CStride};
use std::time::Instant;

fn main() {
    // We need random numbers
    let mut rng= rand::thread_rng();
    // And a numeric type
    type N = f64;

    // Setup the initial position to be in a box 1000 by 1000
    let range1000 = rand_distr::Uniform::new(0., 1000.);
    let mut samples = sir_slice::Samples::<f64, U2>::zeros_generic(U2, Dynamic::new(10000));
    for si in 0..samples.ncols() {
        samples.column_mut(si).copy_from(&Vector2::new(rng.sample(range1000), rng.sample(range1000)));
    }
    // Assume any position in the box is initialy equally likely
    let mut estimate = SliceSampleState::new_equal_likelihood(samples, Box::new(rng));
    println!("{}", estimate.state().unwrap());

    let start = Instant::now();
    // We make an observation that we appear to be in a circle 50 wide, positioned at 100,100
    let circle_at_100 = |state: &MatrixSliceMut<f64, U2, U1, RStride<N, U2, Dynamic>, CStride<f64, U2, Dynamic>>| {
        let dist2: N = (state[0] - 100.).pow(2) + (state[1] - 100.).pow(2);
        if dist2.sqrt() <= 50. { 1. } else { 0. }
    };
    estimate.observe(circle_at_100);

    // Update our position estimate, for this we need a resampler and a roughener
    let mut roughener= |s: &mut sir_slice::Samples<N, U2>, rng: &mut dyn RngCore| {
        sir_slice::roughen_minmax(s, 1., rng)
    };
    estimate.update_resample(&mut sir::standard_resampler, &mut roughener).unwrap();

    println!("Observation took: {:?}", start.elapsed());
    println!("{}", estimate.state().unwrap());

    // Now we have moved, with some uncertainty
    let range20 = rand_distr::Uniform::new(-10., 10.);
    let f = |s: &MatrixSliceMut<f64, U2, U1, RStride<N, U2, Dynamic>, CStride<f64, U2, Dynamic>>, rng: &mut dyn RngCore|
        s + Vector2::new(100. + rng.sample(range20), 50. + rng.sample(range20));
    estimate.predict_sampled(f);
    println!("{}", estimate.state().unwrap());
}