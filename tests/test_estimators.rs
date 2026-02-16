#![allow(non_snake_case)]
#![allow(non_upper_case_globals)]

//! Test the numerical operations of estimator implementations.
//!
//! [`covariance`], [`information`], [`information_root`], [`ud`] [`unscented`], [`unscented_root`] linearised estimator implementations are tested.
//! [`sir`] sampled estimator is tested using the same model as for the linearised estimators.
//!
//! Tests are performed with Dyn matrices and matrices with fixed dimensions.

use std::f64;

use bayes_estimate::estimators::sir::{SampleState, SampleStateDraw};
use fat_estimators::*;
use nalgebra::allocator::Allocator;
use nalgebra::storage::Storage;
use nalgebra::{Const, DVector, DefaultAllocator, Dim, Dyn, Matrix, OMatrix, RealField, Vector2, dmatrix, dvector};

mod fat_estimators;
mod rtheta;
mod simple;

// Test with 2D state using fixed matrix size.
const D2: Const<2> = Const::<2>;
// Test with 2D state using dynamic matrix size.
pub const DYN2: Dyn = Dyn(2);

// Test 'rtheta' with an additional state, the model supports this by providing some dependency on the 2D state.
pub const DYN3: Dyn = Dyn(3);

#[test]
fn simple_covariance() {
    simple::test_estimator(&mut zero_covariance(D2));
    simple::test_estimator(&mut zero_covariance(DYN2));
}

#[test]
fn rtheta_covariance() {
    rtheta::test_estimator(
        &mut zero_covariance(D2),
        rtheta::EXPECT_X_LINEAR(),
        rtheta::EXPECT_XX_LINEAR(),
    );
    rtheta::test_estimator(
        &mut zero_covariance(DYN3),
        rtheta::EXPECT_X_LINEAR(),
        rtheta::EXPECT_XX_LINEAR(),
    );
}

#[test]
fn simple_information() {
    simple::test_estimator(&mut zero_information(D2));
    simple::test_estimator(&mut zero_information(DYN2));
}

#[test]
fn rtheta_information() {
    rtheta::test_estimator(
        &mut zero_information(D2),
        rtheta::EXPECT_X_LINEAR(),
        rtheta::EXPECT_XX_LINEAR(),
    );
    rtheta::test_estimator(
        &mut zero_information(DYN3),
        rtheta::EXPECT_X_LINEAR(),
        rtheta::EXPECT_XX_LINEAR(),
    );
}

#[test]
fn simple_information_root() {
    simple::test_estimator(&mut zero_information_root(D2));
    simple::test_estimator(&mut zero_information_root(DYN2));
}

#[test]
fn rtheta_information_root() {
    rtheta::test_estimator(
        &mut zero_information_root(D2),
        rtheta::EXPECT_X_LINEAR(),
        rtheta::EXPECT_XX_LINEAR(),
    );
    rtheta::test_estimator(
        &mut zero_information_root(DYN3),
        rtheta::EXPECT_X_LINEAR(),
        rtheta::EXPECT_XX_LINEAR(),
    );
}

#[test]
fn simple_ud() {
    simple::test_estimator(&mut FatUDState {
        ud: zero_ud(D2),
        obs_uncorrelated: true,
    });
    simple::test_estimator(&mut FatUDState {
        ud: zero_ud(D2),
        obs_uncorrelated: false,
    });
    simple::test_estimator(&mut FatUDState {
        ud: zero_ud(DYN2),
        obs_uncorrelated: true,
    });
    simple::test_estimator(&mut FatUDState {
        ud: zero_ud(DYN2),
        obs_uncorrelated: false,
    });
}

#[test]
fn rtheta_ud() {
    let expect_x = dvector![0.057273, 0.092775, 0.121280];
    // UD is restricted to uncorrelated observation noise when the observation model is non-linear
    rtheta::test_estimator(
        &mut FatUDState {
            ud: zero_ud(D2),
            obs_uncorrelated: true,
        },
        expect_x.clone_owned(),
        rtheta::EXPECT_XX_LINEAR(),
    );

    rtheta::test_estimator(
        &mut FatUDState {
            ud: zero_ud(DYN3),
            obs_uncorrelated: true,
        },
        expect_x,
        rtheta::EXPECT_XX_LINEAR(),
    );
}

#[test]
fn simple_unscented() {
    simple::test_estimator(&mut zero_unscented(D2, 1e-3));
    simple::test_estimator(&mut zero_unscented(DYN2, 1e-3));
}

#[test]
fn simple_unscented_root() {
    simple::test_estimator(&mut zero_unscented_root(D2, 1e-3));
    simple::test_estimator(&mut zero_unscented_root(DYN2, 1e-3));
}

// Note on expect results for unscented estimators.
// Since the unscented better estimates the nonlinear 'rtheta' observation the 'expect_x' should
// improve on (and thus deviate from) the rtheta::EXPECT_X_LINEAR. Since the rtheta model is only
// weakly non-linear the 'expect_X' turn out to be the same as rtheta::EXPECT_XX_LINEAR.
// The estimates for 'UnscentedState' und 'UnscentedRootState' should be identical to the numeric
// precision tested here.

#[test]
fn rtheta_unscented_d2() {
    let expect_x = dvector!(0.057010, 0.092224);
    rtheta::test_estimator(&mut zero_unscented(D2, 1e-3), expect_x, rtheta::EXPECT_XX_LINEAR());
}

#[test]
fn rtheta_unscented_d3() {
    let expect_x = dvector!(0.057010, 0.092224, 0.121112);
    rtheta::test_estimator(&mut zero_unscented(DYN3, 1e-3), expect_x, rtheta::EXPECT_XX_LINEAR());
}

#[test]
fn rtheta_unscented_root_d2() {
    let expect_x = dvector!(0.057010, 0.092224);
    rtheta::test_estimator(&mut zero_unscented_root(D2, 1e-3), expect_x, rtheta::EXPECT_XX_LINEAR());
}

#[test]
fn rtheta_unscented_root_d3() {
    let expect_x = dvector!(0.057010, 0.092224, 0.121112);
    rtheta::test_estimator(
        &mut zero_unscented_root(DYN3, 1e-3),
        expect_x,
        rtheta::EXPECT_XX_LINEAR(),
    );
}

#[test]
fn simple_sir() {
    let rng: rand::rngs::StdRng = rand::SeedableRng::seed_from_u64(1u64);
    {
        // Vector2
        let samples = vec![Vector2::<f64>::zeros(); 10000];
        simple::test_estimator(&mut FatSampleState {
            sample: SampleStateDraw {
                state: SampleState::equal_likelihood_samples(samples.clone()),
                rng: &mut rng.clone(),
            },
            systematic_resampler: false,
            kalman_roughening: false,
        });
        simple::test_estimator(&mut FatSampleState {
            sample: SampleStateDraw {
                state: SampleState::equal_likelihood_samples(samples.clone()),
                rng: &mut rng.clone(),
            },
            systematic_resampler: true,
            kalman_roughening: false,
        });
    }
    {
        // DVector
        let samples = vec![DVector::zeros(2); 10000];
        simple::test_estimator(&mut FatSampleState {
            sample: SampleStateDraw {
                state: SampleState::equal_likelihood_samples(samples.clone()),
                rng: &mut rng.clone(),
            },
            systematic_resampler: false,
            kalman_roughening: false,
        });
        simple::test_estimator(&mut FatSampleState {
            sample: SampleStateDraw {
                state: SampleState::equal_likelihood_samples(samples.clone()),
                rng: &mut rng.clone(),
            },
            systematic_resampler: true,
            kalman_roughening: false,
        });
    }
    {
        // DVector with kalman_roughening
        let samples = vec![DVector::zeros(2); 10000];
        simple::test_estimator(&mut FatSampleState {
            sample: SampleStateDraw {
                state: SampleState::equal_likelihood_samples(samples.clone()),
                rng: &mut rng.clone(),
            },
            systematic_resampler: false,
            kalman_roughening: true,
        });
        simple::test_estimator(&mut FatSampleState {
            sample: SampleStateDraw {
                state: SampleState::equal_likelihood_samples(samples.clone()),
                rng: &mut rng.clone(),
            },
            systematic_resampler: true,
            kalman_roughening: true,
        });
    }
}

#[test]
fn rtheta_sir() {
    // Expected value were derived from 1000000 samples
    let expect_x = dvector!(0.059027, 0.092175);
    let expect_X = dmatrix![
        0.009398, 0.000104;
        0.,       0.000358];

    let rng: rand::rngs::StdRng = rand::SeedableRng::seed_from_u64(1u64);
    // Vector2 with kalman_roughening
    let samples = vec![Vector2::<f64>::zeros(); 10000];
    let mut state = FatSampleState {
        sample: SampleStateDraw {
            state: SampleState::equal_likelihood_samples(samples.clone()),
            rng: &mut rng.clone(),
        },
        systematic_resampler: false,
        kalman_roughening: true,
    };
    rtheta::test_estimator(&mut state, expect_x, expect_X);
}

/// Create a Dyn or Static copy.
fn new_copy<N: RealField, R: Dim, C: Dim, R1: Dim, C1: Dim, S1: Storage<N, R1, C1>>(
    r: R,
    c: C,
    m: Matrix<N, R1, C1, S1>,
) -> OMatrix<N, R, C>
where
    DefaultAllocator: Allocator<R, C>,
{
    OMatrix::<N, R, C>::from_iterator_generic(r, c, m.view_range(0..r.value(), 0..c.value()).iter().cloned())
}
