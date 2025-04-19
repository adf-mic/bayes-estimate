/// A non-linear test with range angle observation model.
use std::f64::consts::PI;

use nalgebra::{allocator::Allocator, Const, DefaultAllocator, Dim, Dyn, U1, U2, vector, DMatrix, DVector, dvector, dmatrix};
use nalgebra::{matrix, OMatrix, OVector, Vector2};

use bayes_estimate::models::{KalmanEstimator, KalmanState};
use bayes_estimate::noise::{CorrelatedNoise, CoupledNoise};

use super::fat_estimators::*;
use super::new_copy;

pub const D: Const<2> = Const::<2>;
pub const DYN: Dyn = Dyn(3);  // Test with additional state

const RANGE_NOISE: f64 = 1.;
const ANGLE_NOISE: f64 = 0.1 * PI / 180.;
const Z_CORRELATION: f64 = 0.; // (Un)Correlated observation model

// predict model
const X_NOISE: f64 = 0.05;
const Y_NOISE: f64 = 0.09;
const XY_NOISE_COUPLING: f64 = 0.05;
const G_COUPLING: f64 = 1.0; // Coupling in addition G terms

const INIT_X_NOISE: f64 = 0.07;
const INIT_Y_NOISE: f64 = 0.10;
const INIT_XY_NOISE_CORRELATION: f64 = 0.; //0.4;
const INIT_2_NOISE: f64 = 0.09;
// Use zero for singular X
const INIT_Y2_NOISE_CORRELATION: f64 = 0.5;

// XY position of target - this is chosen so the observation angle is discontinues at -pi/+pi
const TARGET: [f64; 2] = [-11., 0.];

/// Coupled prediction model.
fn f<D: Dim>(x: &OVector<f64, D>) -> OVector<f64, D>
where
    DefaultAllocator: Allocator<D>,
{
    let mut xp = x.clone();
    xp[0] = 0.9 * x[0] + 0.1 * x[1];
    xp
}

/// range, angle observation model.
fn h<D: Dim>(x: &OVector<f64, D>) -> Vector2<f64>
where
    DefaultAllocator: Allocator<D>,
{
    let dx = TARGET[0] - x[0];
    let dy = TARGET[1] - x[1];

    Vector2::new((dx * dx + dy * dy).sqrt(), dy.atan2(dx))
}

fn normalize_angle(a: &mut f64, a0: f64) {
    let mut d = (*a - a0) % (2. * PI);
    if d >= PI {
        d -= 2. * PI
    } else if d < -PI {
        d += 2. * PI
    }
    *a = a0 + d;
}

fn h_normalize(z: &mut OVector<f64, U2>, z0: &OVector<f64, U2>) {
    normalize_angle(&mut z[1], z0[1]);
}

fn H<D: Dim>(x: &OVector<f64, D>) -> OMatrix<f64, U2, D>
where
    DefaultAllocator: Allocator<U2, D> + Allocator<D>,
{
    let dx = TARGET[0] - x[0];
    let dy = TARGET[1] - x[1];

    let mut hx = OMatrix::zeros_generic(Const::<2>, x.shape_generic().0);
    let dist_sq = dx * dx + dy * dy;
    let dist = dist_sq.sqrt();
    hx[(0, 0)] = -dx / dist;
    hx[(0, 1)] = -dy / dist;
    hx[(1, 0)] = dy / dist_sq;
    hx[(1, 1)] = -dx / dist_sq;
    hx
}

/// Numerically test the estimation operations of a TestEstimator.
///
/// Prediction und observation operations are performed and the expected KalmanState is checked.
pub fn test_estimator<D: Dim>(est: &mut dyn FatEstimator<D, U2, U2>, expect_x: DVector<f64>, expect_X: DMatrix<f64>)
where
    DefaultAllocator: Allocator<D, D>
    + Allocator<D>
    + Allocator<U1, D>
    + Allocator<D, U1>
    + Allocator<U1>
    + Allocator<U2, D>
    + Allocator<D, U2>
    + Allocator<U2>
    + Allocator<U2, U2>,
{
    let d = est.dim();

    let F = new_copy(d, d,
                     matrix![
                0.9, 0.1, 0.0;
                0.0, 1.0, 0.0;
                0.0, 0.0, 1.0
            ],
    );
    let additive_noise = CoupledNoise {
        q: Vector2::new(X_NOISE.powi(2), Y_NOISE.powi(2)),
        G: new_copy(d, Const::<2>,
                    matrix![
                    1.0, XY_NOISE_COUPLING;
                    XY_NOISE_COUPLING, 1.0;
                    G_COUPLING, G_COUPLING
                ],
        ),
    };

    let co_obs_noise = CorrelatedNoise {
        Q: matrix![
                RANGE_NOISE.powi(2), RANGE_NOISE * ANGLE_NOISE * Z_CORRELATION;
                RANGE_NOISE * ANGLE_NOISE * Z_CORRELATION, ANGLE_NOISE.powi(2)
            ],
    };

    // True position
    const TRUTH: Vector2<f64> = Vector2::new(1., 0.1);

    const INIT_XY_CORRELATION: f64 = INIT_X_NOISE * INIT_Y_NOISE * INIT_XY_NOISE_CORRELATION;
    const INIT_Y2_CORRELATION: f64 = INIT_Y_NOISE * INIT_2_NOISE * INIT_Y2_NOISE_CORRELATION;
    let init_state: KalmanState<f64, D> = KalmanState {
        // Choose initial y so that the estimated position should pass through 0 and thus the observed angle be discontinues
        x: new_copy(d, Const::<1>, vector![0., -0.05, 0.0]),
        X: new_copy(d, d,
                    matrix![
                    INIT_X_NOISE.powi(2), INIT_XY_CORRELATION, 0.;
                    INIT_XY_CORRELATION, INIT_Y_NOISE.powi(2), INIT_Y2_CORRELATION;
                    0., INIT_Y2_CORRELATION, INIT_2_NOISE.powi(2)
                ],
        ),
    };

    est.init(&init_state).unwrap();

    let xx = est.kalman_state().unwrap();
    println!("init={:.6}{:.6}", xx.x, xx.X);

    // 4 predict, observe cycles
    for _c in 0..4 {
        let predict_x = est.state().unwrap();
        let predict_xp = f(&predict_x);
        est.predict_fn(&predict_xp, f, &F, &additive_noise);
        let pp = KalmanEstimator::kalman_state(est).unwrap();
        println!("pred={:.6}{:.6}", pp.x, pp.X);

        let z = h(&TRUTH);
        let H = H(&pp.x);
        est.observe_any(&z, h, h_normalize, &H, &co_obs_noise).unwrap();

        let oo = est.kalman_state().unwrap();
        println!("obs={:.6}{:.6}", oo.x, oo.X);
    }

    // Check final state estimate
    let ff = est.kalman_state().unwrap();
    expect_state(
        &KalmanState::<f64, D> { x: ff.x, X: ff.X },
        expect_x, expect_X,
        est.allow_error_by(),
    );
}

// Expected final state estimate for a linear estimator using 'extended' linearised models.
pub fn EXPECT_X_LINEAR() -> DVector<f64> {
    dvector![0.056997, 0.092166, 0.121101]
}
// Expected final covariance estimate for a linear estimator using 'extended' linearised models.
pub fn EXPECT_XX_LINEAR() -> DMatrix<f64> {
    dmatrix![
        0.009389, 0.000102, 0.008025;
        0.,       0.000357, 0.000427;
        0.,       0.,       0.016931]
}

/// Test the KalmanState is as expected.
fn expect_state<D: Dim>(state: &KalmanState<f64, D>, expect_x: DVector<f64>, expect_X: DMatrix<f64>, allow_by: f64)
where
    DefaultAllocator: Allocator<D, D> + Allocator<D>,
{
    approx::assert_relative_eq!(state.x[0], expect_x[0], max_relative = 0.00001 * allow_by);
    approx::assert_relative_eq!(state.x[1], expect_x[1], max_relative = 0.00001 * allow_by);

    approx::assert_abs_diff_eq!(state.X[(0, 0)], expect_X[(0, 0)], epsilon = 0.000001 * allow_by);
    approx::assert_abs_diff_eq!(state.X[(0, 1)], expect_X[(0, 1)], epsilon = 0.000001 * allow_by);
    approx::assert_abs_diff_eq!(state.X[(1, 1)], expect_X[(1, 1)], epsilon = 0.000001 * allow_by);

    if state.x.nrows() > 2 {
        approx::assert_relative_eq!(state.x[2], expect_x[2], max_relative = 0.00001 * allow_by);
        approx::assert_abs_diff_eq!(state.X[(0, 2)], expect_X[(0, 2)], epsilon = 0.000001 * allow_by);
        approx::assert_abs_diff_eq!(state.X[(1, 2)], expect_X[(1, 2)], epsilon = 0.000003 * allow_by);
        approx::assert_abs_diff_eq!(state.X[(2, 2)], expect_X[(2, 2)], epsilon = 0.000003 * allow_by);
    }
}
