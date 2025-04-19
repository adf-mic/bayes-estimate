/// Simple test with linear models.
use nalgebra::Matrix2x1;
use nalgebra::{allocator::Allocator, DefaultAllocator, Dyn};
use nalgebra::{vector, Matrix1, Matrix1x2, Matrix2, OVector, Vector1, Vector2};
use nalgebra::{Const, Dim, U1, U2};

use bayes_estimate::models::{KalmanEstimator, KalmanState};
use bayes_estimate::noise::{CorrelatedNoise, CoupledNoise};

use super::fat_estimators::*;
use super::new_copy;

pub const D: Const<2> = Const::<2>;
pub const DYN: Dyn = Dyn(2);

const DT: f64 = 0.01;
// Velocity noise, giving mean squared error bound
const V_GAMMA: f64 = 1.;
// Velocity correlation, giving velocity change time constant
const V_NOISE: f64 = 0.2;

// Filter's Initial state uncertainty
const I_P_NOISE: f64 = 2.;
const I_V_NOISE: f64 = 0.1;
// Noise on observing system state
const OBS_NOISE: f64 = 0.1;

/// Simple prediction model.
fn f<D: Dim>(x: &OVector<f64, D>) -> OVector<f64, D>
where
    DefaultAllocator: Allocator<D>,
{
    let f_vv: f64 = (-DT * V_GAMMA).exp();

    let mut xp = (*x).clone();
    xp[0] += DT * x[1];
    xp[1] *= f_vv;
    xp
}

/// Simple observation model.
fn h<D: Dim>(x: &OVector<f64, D>) -> Vector1<f64>
where
    DefaultAllocator: Allocator<D>,
{
    Vector1::new(x[0])
}

fn h_normalize(_z: &mut OVector<f64, Const<1>>, _z0: &OVector<f64, Const<1>>) {}

/// Numerically test the estimation operations of a TestEstimator.
///
/// Prediction und observation operations are performed and the expected KalmanState is checked.
pub fn test_estimator<D: Dim>(est: &mut dyn FatEstimator<D, U1, U1>)
where
    DefaultAllocator: Allocator<D, D>
    + Allocator<D>
    + Allocator<U1, D>
    + Allocator<D, U1>
    + Allocator<U1>
    + Allocator<U2, U2>,
{
    let d = est.dim();

    let f_vv: f64 = (-DT * V_GAMMA).exp();

    let linear_pred_model = new_copy(d, d, Matrix2::new(1., DT, 0., f_vv));
    let additive_noise = CoupledNoise {
        q: Vector1::new(DT * ((1. - f_vv) * V_NOISE).powi(2)),
        G: new_copy(d, Const::<1>, Matrix2x1::new(0.0, 1.0)),
        // q: Vector2::new(1e-4, DT * ((1. - f_vv) * V_NOISE).powi(2)),
        // G: new_copy(d, Const::<2>, Matrix2::new(1.0, 0.0, 0.0, 1.0)),
    };

    let linear_obs_model = new_copy(Const::<1>, d, Matrix1x2::new(1.0, 0.0));
    let co_obs_noise = CorrelatedNoise {
        Q: Matrix1::new(OBS_NOISE.powi(2)),
    };
    let z = &Vector1::new(1000.);

    let init_state: KalmanState<f64, D> = KalmanState {
        x: new_copy(d, Const::<1>, Vector2::new(1000., 1.5)),
        X: new_copy(d, d, Matrix2::new(I_P_NOISE.powi(2), 0.0, 0.0, I_V_NOISE.powi(2))),
    };

    est.init(&init_state).unwrap();

    let xx = est.kalman_state().unwrap();
    println!("init={:.6}{:.6}", xx.x, xx.X);
    est.trace_state();

    for _c in 0..2 {
        let predict_x = est.state().unwrap();
        let predict_xp = f(&predict_x);
        est.predict_fn(&predict_xp, f, &linear_pred_model, &additive_noise);
        let pp = KalmanEstimator::kalman_state(est).unwrap();
        println!("pred={:.6}{:.6}", pp.x, pp.X);
        est.trace_state();

        est.observe_any(&z, h, h_normalize, &linear_obs_model, &co_obs_noise).unwrap();

        let oo = est.kalman_state().unwrap();
        println!("obs={:.6}{:.6}", oo.x, oo.X);
        est.trace_state();
    }

    est.observe_any(&z, h, h_normalize, &linear_obs_model, &co_obs_noise).unwrap();

    let xx = est.kalman_state().unwrap();
    println!("final={:.6}{:.6}", xx.x, xx.X);

    expect_state(
        &KalmanState::<f64, D> { x: xx.x, X: xx.X },
        0.5 * est.allow_error_by(),
    );
}

/// Test the KalmanState is as expected.
fn expect_state<D: Dim>(state: &KalmanState<f64, D>, allow_by: f64)
where
    DefaultAllocator: Allocator<D, D> + Allocator<D>,
{
    let expect_x = vector!(1000.004971, 1.470200);
    approx::assert_relative_eq!(state.x[0], expect_x[0], max_relative = 0.00000001 * allow_by);
    approx::assert_relative_eq!(state.x[1], expect_x[1], max_relative = 0.01 * allow_by);

    approx::assert_abs_diff_eq!(state.X[(0, 0)], 0.003331, epsilon = 0.000001 * allow_by);
    approx::assert_abs_diff_eq!(state.X[(0, 1)], 0.000032, epsilon = 0.000001 * allow_by);
    approx::assert_abs_diff_eq!(state.X[(1, 1)], 0.009607, epsilon = 0.000003 * allow_by);
}
