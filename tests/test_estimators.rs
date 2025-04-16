#![allow(non_snake_case)]
#![allow(non_upper_case_globals)]

//! Test the numerical operations of estimator implementations.
//!
//! [`covariance`], [`information`], [`information_root`], [`ud`] and [`unscented`] linearised estimator implementations are tested.
//! [`sir`] sampled estimator is tested using the same model as for the linearised estimators.
//!
//! Tests are performed with Dyn matrices and matrices with fixed dimensions.

use std::f64;
use nalgebra::allocator::Allocator;
use nalgebra::storage::Storage;
use nalgebra::{Const, DefaultAllocator, Dim, OVector, dvector, dmatrix};
use nalgebra::{DVector, Matrix, OMatrix, RealField, Vector2};
use bayes_estimate::estimators::information_root::InformationRootState;

use bayes_estimate::estimators::sir::{SampleState, SampleStateDraw};
use bayes_estimate::estimators::ud::UDState;
use bayes_estimate::estimators::unscented::{UnscentedState, UnscentedWeights};
use bayes_estimate::estimators::unscented_root::{UnscentedRootState};
use bayes_estimate::models::{InformationState, KalmanState};
use fat_estimators::*;

mod fat_estimators;

#[test]
fn simple_covariance() {
    simple::test_estimator(&mut zero_covariance(simple::D));
    simple::test_estimator(&mut zero_covariance(simple::DYN));
}

#[test]
fn rtheta_covariance() {
    rtheta::test_estimator(&mut zero_covariance(rtheta::D), rtheta::EXPECT_X_LINEAR(), rtheta::EXPECT_XX_LINEAR());
    rtheta::test_estimator(&mut zero_covariance(rtheta::DYN), rtheta::EXPECT_X_LINEAR(), rtheta::EXPECT_XX_LINEAR());
}

#[test]
fn simple_information() {
    simple::test_estimator(&mut zero_information(simple::D));
    simple::test_estimator(&mut zero_information(simple::DYN));
}

#[test]
fn rtheta_information() {
    rtheta::test_estimator(&mut zero_information(rtheta::D), rtheta::EXPECT_X_LINEAR(), rtheta::EXPECT_XX_LINEAR());
    rtheta::test_estimator(&mut zero_information(rtheta::DYN), rtheta::EXPECT_X_LINEAR(), rtheta::EXPECT_XX_LINEAR());
}

#[test]
fn simple_information_root() {
    simple::test_estimator(&mut zero_information_root(simple::D));
    simple::test_estimator(&mut zero_information_root(simple::DYN));
}

#[test]
fn rtheta_information_root() {
    rtheta::test_estimator(&mut zero_information_root(rtheta::D), rtheta::EXPECT_X_LINEAR(), rtheta::EXPECT_XX_LINEAR());
    rtheta::test_estimator(&mut zero_information_root(rtheta::DYN), rtheta::EXPECT_X_LINEAR(), rtheta::EXPECT_XX_LINEAR());
}

#[test]
fn simple_ud() {
    simple::test_estimator(&mut FatUDState {
        ud: zero_ud(simple::D),
        obs_uncorrelated: true,
    });
    simple::test_estimator(&mut FatUDState {
        ud: zero_ud(simple::D),
        obs_uncorrelated: false,
    });
    simple::test_estimator(&mut FatUDState {
        ud: zero_ud(simple::DYN),
        obs_uncorrelated: true,
    });
    simple::test_estimator(&mut FatUDState {
        ud: zero_ud(simple::DYN),
        obs_uncorrelated: false,
    });
}

#[test]
fn rtheta_ud() {
    let expect_x = dvector![0.057273, 0.092775, 0.121280];
    // UD is restricted to uncorrelated observation noise when the observation model is non-linear
    rtheta::test_estimator(&mut FatUDState {
        ud: zero_ud(rtheta::D),
        obs_uncorrelated: true,
    }, expect_x.clone_owned(), rtheta::EXPECT_XX_LINEAR());

    rtheta::test_estimator(&mut FatUDState {
        ud: zero_ud(rtheta::DYN),
        obs_uncorrelated: true,
    }, expect_x, rtheta::EXPECT_XX_LINEAR());
}

#[test]
fn simple_unscented() {
    simple::test_estimator(&mut zero_unscented(simple::D, 1.0));
    simple::test_estimator(&mut zero_unscented(simple::DYN, 1.0));
}

#[test]
fn rtheta_unscented_d2() {
    let expect_x = dvector!(0.057000, 0.092166);
    let expect_X = dmatrix![
        0.009389, 0.000102;
        0.,       0.000357];

    rtheta::test_estimator(&mut zero_unscented(rtheta::D, 1.0), expect_x, expect_X);
}

#[test]
fn rtheta_unscented_d3() {
    let expect_x = dvector!(0.057001, 0.092166, 0.121098);
    let expect_X = dmatrix![
        0.009389, 0.000102, 0.008025;
        0.,       0.000357, 0.000428;
        0.,       0.,       0.016931];

    rtheta::test_estimator(&mut zero_unscented(rtheta::DYN, 1.0), expect_x.clone_owned(), expect_X.clone_owned());
}

#[test]
fn simple_unscented_root() {
    simple::test_estimator(&mut zero_unscented_root(simple::D, 1.0));
    simple::test_estimator(&mut zero_unscented_root(simple::DYN, 1.0));
}

#[test]
fn rtheta_unscented_root_d2() {
    let expect_x = dvector!(0.057567, 0.092877);
    let expect_X = dmatrix![
        0.009364, 0.000092;
        0.,       0.000355];

    rtheta::test_estimator(&mut zero_unscented_root(rtheta::D, 1.0), expect_x, expect_X);
}

#[test]
fn rtheta_unscented_root_d3() {
    let expect_x = dvector!(0.057718, 0.092904, 0.123460);
    let expect_X = dmatrix![
        0.009380, 0.000092, 0.007961;
        0.,       0.000355, 0.000411;
        0.,       0.,       0.016652];

    rtheta::test_estimator(&mut zero_unscented_root(rtheta::DYN, 1.0), expect_x, expect_X);
}

#[test]
fn simple_sir() {
    let rng: rand::rngs::StdRng = rand::SeedableRng::seed_from_u64(1u64);
    {
        // Vector2
        let samples = vec![Vector2::<f64>::zeros(); 10000];
        simple::test_estimator(&mut FatSampleState {
            sample: SampleStateDraw { state: SampleState::equal_likelihood_samples(samples.clone()), rng: &mut rng.clone() },
            systematic_resampler: false,
            kalman_roughening: false,
        });
        simple::test_estimator(&mut FatSampleState {
            sample: SampleStateDraw { state: SampleState::equal_likelihood_samples(samples.clone()), rng: &mut rng.clone() },
            systematic_resampler: true,
            kalman_roughening: false,
        });
    }
    {
        // DVector
        let samples = vec![DVector::zeros(2); 10000];
        simple::test_estimator(&mut FatSampleState {
            sample: SampleStateDraw { state: SampleState::equal_likelihood_samples(samples.clone()), rng: &mut rng.clone() },
            systematic_resampler: false,
            kalman_roughening: false,
        });
        simple::test_estimator(&mut FatSampleState {
            sample: SampleStateDraw { state: SampleState::equal_likelihood_samples(samples.clone()), rng: &mut rng.clone() },
            systematic_resampler: true,
            kalman_roughening: false,
        });
    }
    {
        // DVector with kalman_roughening
        let samples = vec![DVector::zeros(2); 10000];
        simple::test_estimator(&mut FatSampleState {
            sample: SampleStateDraw { state: SampleState::equal_likelihood_samples(samples.clone()), rng: &mut rng.clone() },
            systematic_resampler: false,
            kalman_roughening: true,
        });
        simple::test_estimator(&mut FatSampleState {
            sample: SampleStateDraw { state: SampleState::equal_likelihood_samples(samples.clone()), rng: &mut rng.clone() },
            systematic_resampler: true,
            kalman_roughening: true,
        });
    }
}

#[test]
fn rtheta_sir() {
    let expect_x = dvector!(0.050184, 0.092121, 0.299925);
    let expect_X = dmatrix![
        0.014390, 0.000138, 0.005794;
        0.,       0.000356, 0.027531;
        0.,       0.,       0.035878];

    let rng: rand::rngs::StdRng = rand::SeedableRng::seed_from_u64(1u64);
    // DVector with kalman_roughening
    let samples = vec![DVector::zeros(rtheta::D.value()); 10000];
    let mut state = FatSampleState {
        sample: SampleStateDraw { state: SampleState::equal_likelihood_samples(samples.clone()), rng: &mut rng.clone() },
        systematic_resampler: false,
        kalman_roughening: true,
    };
    rtheta::test_estimator(&mut state, expect_x, expect_X);
}

fn zero_covariance<D: Dim>(d: D) -> KalmanState<f64, D>
    where
        DefaultAllocator: Allocator<D> + Allocator<D, D>,
{
    KalmanState {
        x: OVector::zeros_generic(d, Const::<1>),
        X: OMatrix::zeros_generic(d, d),
    }
}

fn zero_information<D: Dim>(d: D) -> InformationState<f64, D>
    where
        DefaultAllocator: Allocator<D> + Allocator<D, D>,
{
    InformationState {
        i: OVector::zeros_generic(d, Const::<1>),
        I: OMatrix::zeros_generic(d, d),
    }
}

fn zero_information_root<D: Dim>(d: D) -> InformationRootState<f64, D>
    where
        DefaultAllocator: Allocator<D> + Allocator<D, D>,
{
    InformationRootState {
        r: OVector::zeros_generic(d, Const::<1>),
        R: OMatrix::zeros_generic(d, d),
    }
}

fn zero_ud<D: Dim>(d: D) -> UDState<f64, D>
    where
        DefaultAllocator: Allocator<D> + Allocator<D, D>,
{
    UDState::new(OMatrix::<f64, D, D>::zeros_generic(d, d),
        OVector::zeros_generic(d, Const::<1>))
}


fn zero_unscented<D: Dim>(d: D, alpha: f64) -> UnscentedState<f64, D>
    where
        DefaultAllocator: Allocator<D> + Allocator<D, D>,
{
    UnscentedState {
        kalman: zero_covariance(d),
        w: UnscentedWeights::new_weights(d.value(), alpha, 2.)
    }
}

fn zero_unscented_root<D: Dim>(d: D, alpha: f64) -> UnscentedRootState<f64, D>
where
    DefaultAllocator: Allocator<D> + Allocator<D, D> + Allocator<Const<1>, D>
{
    UnscentedRootState{
        x: OVector::zeros_generic(d, Const::<1>),
        S: OMatrix::zeros_generic(d, d),
        w: UnscentedWeights::new_weights(d.value(), alpha, 2.)
    }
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


/// Simple test with linear models.
pub mod simple {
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
            + Allocator<U2, U2>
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
}

/// A non-linear test with range angle observation model.
pub mod rtheta {
    use std::f64::consts::PI;

    use nalgebra::{allocator::Allocator, Const, DefaultAllocator, Dim, Dyn, U1, U2, vector, DMatrix, DVector, dvector, dmatrix};
    use nalgebra::{matrix, OMatrix, OVector, Vector2};

    use bayes_estimate::models::{KalmanEstimator, KalmanState};
    use bayes_estimate::noise::{CorrelatedNoise, CoupledNoise};

    use super::fat_estimators::*;
    use super::new_copy;

    pub const D: Const<2> = Const::<2>;
    pub const DYN: Dyn= Dyn(3);  // Test with additional state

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
            + Allocator<U2, U2>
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
        est.trace_state();

        // 4 predict, observe cycles
        for _c in 0..4 {
            let predict_x = est.state().unwrap();
            let predict_xp = f(&predict_x);
            est.predict_fn(&predict_xp, f, &F, &additive_noise);
            let pp = KalmanEstimator::kalman_state(est).unwrap();

            let z = h(&TRUTH);
            let H = H(&pp.x);
            est.observe_any(&z, h, h_normalize, &H, &co_obs_noise).unwrap();
        }

        let xx = est.kalman_state().unwrap();
        println!("final={:.6}{:.6}", xx.x, xx.X);
        expect_state(
            &KalmanState::<f64, D> { x: xx.x, X: xx.X },
            expect_x, expect_X,
            est.allow_error_by(),
        );
    }

    pub fn EXPECT_X_LINEAR() -> DVector<f64> {
        dvector![0.056997, 0.092166, 0.121101]
    }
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
}
