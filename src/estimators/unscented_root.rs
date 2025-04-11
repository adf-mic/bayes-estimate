#![allow(non_snake_case)]

//! Julier-Uhlmann duplex 'unscented' state estimation.
//!
//! A discrete Bayesian estimator that uses the [`KalmanState`] linear representation of the system.
//!
//! The 'unscented' transform is used for non-linear state predictions and observations.
//! The transform evaluates the non-linear predict and observe functions at duplex 'sigma' points about the mean to provide an
//! estimate of the distribution. The transforms can be optimised for particular functions by vary the Kappa parameter from its usual value of 1.

use nalgebra::{allocator::Allocator, dmatrix, stack, Const, DMatrix, DefaultAllocator, Dim, DimName, Dyn, OMatrix, OVector, RealField, U1};

use crate::models::{Estimator, FunctionalObserver, FunctionalPredictor, KalmanEstimator, KalmanState};
use crate::noise::CorrelatedNoise;
use num_traits::FromPrimitive;

/// Duplex 'unscented' state estimation.
///
/// Simply the Kalman state with the kappa value required for the duplex 'unscented' transform.
pub struct SquareRootUnscentedState<N: RealField, D: Dim>
where
    DefaultAllocator: Allocator<D, D> + Allocator<D>,
{
    /// State vector
    pub x: OVector<N, D>,
    /// Square root state covariance matrix (symmetric positive semi-definite)
    pub S: DMatrix<N>,
}

impl<N: RealField, D: Dim + DimName> SquareRootUnscentedState<N, D>
    where
        DefaultAllocator: Allocator<D, D> + Allocator<D>,
{
    /// Generates sigma points from the current state and square root covariance
    fn generate_sigma_points(&self) -> Vec<OVector<N, D>> {
        let d = self.x.nrows();
        let mut sigma_points = Vec::with_capacity(2 * d + 1);

        // Add the mean
        sigma_points.push(self.x.clone());

        // Add scaled columns of the square root covariance
        let scaling_factor = N::from_usize(d).unwrap().sqrt();
        for c in 0..d {
            let sigmaCol = self.S.column(c) * scaling_factor.clone();
            sigma_points.push(&self.x + &sigmaCol);
            sigma_points.push(&self.x - &sigmaCol);
        }

        sigma_points
    }

}

impl<N: Copy + FromPrimitive + RealField, D: Dim + DimName> FunctionalPredictor<N, D>
    for SquareRootUnscentedState<N, D>
where
    DefaultAllocator: Allocator<D, D> + Allocator<D> + Allocator<U1, D>,
{
    /// Unscented state prediction with a functional prediction model and additive correlated noise.
    fn predict(
        &mut self,
        f: impl Fn(&OVector<N, D>) -> OVector<N, D>,
        noise: &CorrelatedNoise<N, D>,
    ) -> Result<(), &'static str> {
        // Generate sigma points
        let sigma_points = self.generate_sigma_points();

        // Propagate sigma points through the process model
        let propagated_points: Vec<OVector<N, D>> = sigma_points.iter()
            .map(|point| f(point))
            .collect();

        // Compute predicted state
        self.x = compute_mean(&propagated_points);

        // Compute predicted square root covariance
        let propagated_differences: Vec<OVector<N, D>> = propagated_points
            .iter()
            .map(|point| point - &self.x)
            .collect();

        let stacked_matrix = stack_columns(&propagated_differences);
        let augmented_matrix = stack![ stacked_matrix, &noise.Q.clone().cholesky().unwrap().l() ];
        self.S = augmented_matrix.qr().r().transpose();

        Ok(())
    }
}

impl<N: Copy + FromPrimitive + RealField, D: Dim + DimName, ZD: Dim + DimName> FunctionalObserver<N, D, ZD>
    for SquareRootUnscentedState<N, D>
where
    DefaultAllocator: Allocator<D, D>
        + Allocator<D>
        + Allocator<ZD>
        + Allocator<U1, ZD>
        + Allocator<ZD, D>
        + Allocator<D, ZD>
        + Allocator<ZD, ZD>
        + Allocator<U1, D>,
{
    /// Unscented state observation with a functional observation model and additive correlate noise.
    ///
    /// For discontinues functions 'h_normalise' allows the observations to be normalised about a single value.
    fn observe(
        &mut self,
        z: &OVector<N, ZD>,
        h: impl Fn(&OVector<N, D>) -> OVector<N, ZD>,
        noise: &CorrelatedNoise<N, ZD>,
    ) -> Result<(), &'static str> {
        // Generate sigma points
        let sigma_points = self.generate_sigma_points();

        // Propagate sigma points through the measurement model
        let predicted_measurements: Vec<OVector<N, ZD>> = sigma_points.iter()
            .map(|point| h(point))
            .collect();

        // Compute predicted measurement mean
        let predicted_mean = compute_mean(&predicted_measurements);

        // Compute innovation covariance and cross-covariance
        let measurement_differences: Vec<OVector<N, ZD>> = predicted_measurements.iter()
            .map(|point| point - &predicted_mean)
            .collect();

        let stacked_measurement_matrix = stack_columns(&measurement_differences);
        let augmented_measurement_matrix = stack![stacked_measurement_matrix, &noise.Q.clone().cholesky().unwrap().l() ];
        let sqrt_innovation_covariance = augmented_measurement_matrix.qr().r().transpose();

        let state_differences: Vec<OVector<N, D>> = sigma_points
            .iter()
            .map(|point| point - &self.x)
            .collect();
        let cross_covariance = compute_cross_covariance(&state_differences, &measurement_differences);

        // Compute Kalman gain
        let kalman_gain = cross_covariance *
            sqrt_innovation_covariance.clone()
            .try_inverse()
            .unwrap()
            .transpose();

        // Update state and square root covariance
        let innovation = z - predicted_mean;
        self.x += &kalman_gain * &innovation;
        self.S -= &kalman_gain * &sqrt_innovation_covariance * &kalman_gain.transpose();

        Ok(())
    }
}

impl<N: Copy + FromPrimitive + RealField, D: Dim> Estimator<N, D> for SquareRootUnscentedState<N, D>
    where
        DefaultAllocator: Allocator<D, D> + Allocator<D> + Allocator<U1, D>,
{
    fn state<'e>(&self) -> Result<OVector<N, D>, &'e str> {
        Ok(self.x.clone())
    }
}

impl<N: Copy + FromPrimitive + RealField, D: Dim> From<KalmanState<N, D>> for SquareRootUnscentedState<N, D>
    where
        DefaultAllocator: Allocator<Dyn, Dyn> + Allocator<D, D> + Allocator<D> + Allocator<U1, D>,
{
    fn from(state: KalmanState<N, D>) -> Self {
        SquareRootUnscentedState {
            x : state.x.clone(),
            S : state.X.cholesky().unwrap().l().columns(0, 1).into()
        }
    }
}

impl<N: Copy + FromPrimitive + RealField, D: Dim> KalmanEstimator<N, D> for SquareRootUnscentedState<N, D>
where
    DefaultAllocator: Allocator<D, D> + Allocator<D> + Allocator<U1, D>,
{
    fn kalman_state<'e>(&self) -> Result<KalmanState<N, D>, &'e str> {
        Ok(KalmanState {
            x : self.x.clone(),
            X : &self.S * &self.S.transpose()
        })
    }
}

/// Computes the mean of a set of sigma points
fn compute_mean<N: Copy + FromPrimitive + RealField, D: Dim>(points: &[OVector<N, D>]) -> OVector<N, D>
where DefaultAllocator: Allocator<D> {
    let n = N::from_usize(points.len()).unwrap();
    let mut pi = points.iter();
    let first = pi.next().unwrap().clone();
    let result = pi.fold(first, |acc, point| acc + point);
    result / n
}

/// Stacks a set of vectors into a matrix
fn stack_columns<N: Copy + FromPrimitive + RealField, D: DimName>(vectors: &[OVector<N, D>]) -> DMatrix<N>
where DefaultAllocator: Allocator<D> {
    let n = vectors.len();
    let dim = vectors[0].len();
    let mut matrix = DMatrix::zeros(dim, n);

    for (i, vector) in vectors.iter().by_ref().enumerate() {
        matrix.set_column(i, vector);
    }

    matrix
}

/// Computes the cross-covariance between state differences and measurement differences
fn compute_cross_covariance<N: Copy + FromPrimitive + RealField, AD: DimName, BD: DimName>(
    a: &[OVector<N, AD>],
    b: &[OVector<N, BD>],
) -> DMatrix<N> where DefaultAllocator: Allocator<AD> + Allocator<BD> + Allocator<Const<1>, BD> + Allocator<AD, BD> {
    let n = N::from_usize(a.len()).unwrap();
    let mut cross_covariance = DMatrix::zeros(a[0].len(), b[0].len());

    for (state_diff, measurement_diff) in a.iter().zip(b) {
        cross_covariance += state_diff * measurement_diff.transpose();
    }

    cross_covariance / n
}

