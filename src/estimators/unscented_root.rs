#![allow(non_snake_case)]

//! Julier-Uhlmann duplex 'unscented' state estimation.
//!
//! A discrete Bayesian estimator that uses the [`KalmanState`] linear representation of the system.
//!
//! The 'unscented' transform is used for non-linear state predictions and observations.
//! The transform evaluates the non-linear predict and observe functions at duplex 'sigma' points about the mean to provide an
//! estimate of the distribution. The transforms can be optimised for particular functions by vary the Kappa parameter from its usual value of 1.

use nalgebra::{allocator::Allocator, stack, Const, DefaultAllocator, Dim, DimMinimum, DimName, Dyn, Matrix, OMatrix, OVector, RealField, StorageMut, Vector, U1};

use crate::models::{Estimator, FunctionalObserver, FunctionalPredictor, KalmanEstimator, KalmanState};
use crate::noise::{CorrelatedNoise};
use num_traits::FromPrimitive;

/// 'unscented' square root state estimation.
///
/// Simply the Kalman state with the kappa value required for the duplex 'unscented' transform.
pub struct UnscentedRootState<N: RealField, D: Dim>
where
    DefaultAllocator: Allocator<D, D> + Allocator<D>,
{
    /// State vector
    pub x: OVector<N, D>,
    /// Square root state covariance matrix (symmetric positive semi-definite)
    pub S: OMatrix<N, D, D>,

    pub nu: N,
    pub Wm0: N,
    pub Wc0: N,
    pub W_: N
}

impl<N: Copy + RealField, D: Dim> UnscentedRootState<N, D>
    where
        DefaultAllocator: Allocator<D, D> + Allocator<D>,
{
    /// Generates sigma points from the current state and square root covariance
    pub fn new_weights(x: OVector<N, D>, S: OMatrix<N, D, D>, alpha: N, beta: N) -> Self {
        let d = N::from_usize(x.nrows()).unwrap();
        let kappa = N::from_isize(3 - x.nrows() as isize).unwrap();
        //  Calculate scaling factor for all off-center points
        let lamda = (alpha * alpha) * (d + kappa) - d;
        let c = d + lamda;
        let nu = c.sqrt();
        let Wm0 = lamda / (d + lamda);
        let Wc0 = Wm0 + (N::one() - alpha * alpha + beta);
        let W_ = (d + lamda).recip() / N::from_usize(2).unwrap();

        UnscentedRootState {
            x, S, nu, Wm0, Wc0, W_
        }
    }

    pub fn from_kalman_state(state: KalmanState<N, D>, alpha: N, beta: N) -> Self {
        Self::new_weights(state.x, state.X.cholesky().unwrap().l(), alpha, beta)
    }

    /// Generates sigma points from the current state and square root covariance
    fn generate_sigma_points(&self) -> Vec<OVector<N, D>> {
        let d = self.x.nrows();
        let mut sigma_points = Vec::with_capacity(2 * d + 1);

        // Add the mean
        sigma_points.push(self.x.clone());

        // Add scaled columns of the square root covariance
        for c in 0..d {
            let sigmaCol = self.S.column(c) * self.nu;
            sigma_points.push(&self.x + &sigmaCol);
            // sigma_points.push(&self.x - &sigmaCol);
        }
        for c in 0..d {
            let sigmaCol = self.S.column(c) * self.nu;
            // sigma_points.push(&self.x + &sigmaCol);
            sigma_points.push(&self.x - &sigmaCol);
        }

        sigma_points
    }

    /// Computes the mean of a set of sigma points
    fn compute_mean<PD: Dim>(&self, points: &[OVector<N, PD>]) -> OVector<N, PD>
    where DefaultAllocator: Allocator<PD> {
        let mut pi = points.iter();
        let first = pi.next().unwrap().clone() * self.Wm0;
        let result = pi.fold(first, |acc, point| acc + point * self.W_);
        result
    }

    /// Computes the cross-covariance of sigma points
    fn compute_cross_covariance<AD: DimName, BD: DimName>(
        &self,
        a: &[OVector<N, AD>],
        b: &[OVector<N, BD>],
    ) -> OMatrix<N, AD, BD> where DefaultAllocator: Allocator<AD> + Allocator<BD> + Allocator<Const<1>, BD> + Allocator<AD, BD> {
        let mut zipi = a.iter().zip(b);
        let point0 = zipi.next().unwrap();
        let first = point0.0 * point0.1.transpose() * self.Wm0;
        let result = zipi.fold(first, |acc, point| acc + point.0 * point.1.transpose() * self.W_);
        result
    }

}

impl<N: Copy + FromPrimitive + RealField, D: Dim + DimName> FunctionalPredictor<N, D>
    for UnscentedRootState<N, D>
where
    DefaultAllocator: Allocator<D, D> + Allocator<D> + Allocator<U1, D> + Allocator<D, Dyn>
    + Allocator<DimMinimum<D, Dyn>, Dyn> + Allocator<DimMinimum<D, Dyn>>,
{
    /// Unscented state prediction with a functional prediction model and additive correlated noise.
    fn predict(
        &mut self,
        f: impl Fn(&OVector<N, D>) -> OVector<N, D>,
        noise: &CorrelatedNoise<N, D>,
    ) -> Result<(), &'static str> {

        // Generate sigma points
        let sigma_points = self.generate_sigma_points();

        // Predict sigma points through the process model
        let predict_points: Vec<OVector<N, D>> = sigma_points.iter()
            .map(|point| f(point))
            .collect();

        // Compute predicted state mean
        self.x = self.compute_mean(&predict_points);

        // Compute predicted square root covariance
        let point_diff: Vec<OVector<N, D>> = predict_points.iter()
            .map(|point| point - &self.x)
            .collect();

        let mut noise_chol = noise.Q.clone_owned();
        cholesky_psd(&mut noise_chol);
        let augmented_matrix = stack![ &point_diff[0] * self.Wc0.sqrt(), OMatrix::<N, D, Dyn>::from_columns(&point_diff[1..]) * self.W_.sqrt(),  noise_chol ];
        let R = augmented_matrix.transpose().qr().r();

//        rank_one_update(&mut S, &mut d0, self.Wc0);
        self.S.copy_from(&R.transpose());

        Ok(())
    }
}

impl<N: Copy + FromPrimitive + RealField, D: Dim + DimName, ZD: Dim + DimName> FunctionalObserver<N, D, ZD>
    for UnscentedRootState<N, D>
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

        // Propagate sigma points through the observe model
        let predicted_obs: Vec<OVector<N, ZD>> = sigma_points.iter()
            .map(|point| h(point))
            .collect();

        // Compute predicted measurement mean
        let predicted_mean = self.compute_mean(&predicted_obs);

        // Compute cross-covariance
        let obs_diff: Vec<OVector<N, ZD>> = predicted_obs.iter()
            .map(|point| point - &predicted_mean)
            .collect();

        let state_differences: Vec<OVector<N, D>> = sigma_points.iter()
            .map(|point| point - &self.x)
            .collect();
        let cross_covariance = self.compute_cross_covariance(&state_differences, &obs_diff);
        println!("CC {:6}", cross_covariance);

        // Compute innovation covariance
        let mut noise_chol = noise.Q.clone_owned();
        cholesky_psd(&mut noise_chol);
        let augmented_matrix = stack![ &obs_diff[0] * self.Wc0.sqrt(), OMatrix::<N, ZD, Dyn>::from_columns(&obs_diff[1..]) * self.W_.sqrt(),  noise_chol ];
        let sqrt_innovation_covariance = augmented_matrix.transpose().qr().r().clone_owned();
        let zd : usize= z.nrows();
        let S = sqrt_innovation_covariance.transpose().view((0,0), (zd,zd)).clone_owned();
        println!("S {:6}", S);

        // Compute Kalman gain
        let zd = S.solve_upper_triangular(&cross_covariance.transpose()).unwrap();
        let K = S.transpose().solve_lower_triangular(&zd).unwrap().transpose();
        println!("K {:6}", K);

        // Update state and square root covariance
        let innovation = z - predicted_mean;
        self.x += &K * &innovation;
        (K * S).column_iter_mut().for_each(|ki| {
            let mut mm = ki.clone_owned();
            rank_one_update(&mut self.S, &mut mm, N::one().neg())
        });

        Ok(())
    }
}

impl<N: Copy + FromPrimitive + RealField, D: Dim> Estimator<N, D> for UnscentedRootState<N, D>
    where
        DefaultAllocator: Allocator<D, D> + Allocator<D> + Allocator<U1, D>,
{
    fn state<'e>(&self) -> Result<OVector<N, D>, &'e str> {
        Ok(self.x.clone())
    }
}

impl<N: Copy + FromPrimitive + RealField, D: Dim> KalmanEstimator<N, D> for UnscentedRootState<N, D>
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


fn cholesky_psd<N: Copy + FromPrimitive + RealField, D: Dim>(matrix: &mut OMatrix<N, D, D>) -> Option<N>
where DefaultAllocator: Allocator<D, D> {
    assert!(matrix.is_square(), "The input matrix must be square.");

    let n = matrix.nrows();

    for j in 0..n {
        for k in 0..j {
            let factor = unsafe { -matrix.get_unchecked((j, k)).clone() };

            let (mut col_j, col_k) = matrix.columns_range_pair_mut(j, k);
            let mut col_j = col_j.rows_range_mut(j..);
            let col_k = col_k.rows_range(j..);

            col_j.axpy(factor.conjugate(), &col_k, N::one());
        }

        let diag = unsafe { matrix.get_unchecked((j, j)).clone() };

        if let Some(denom) = diag.try_sqrt()
        {
            unsafe {
                *matrix.get_unchecked_mut((j, j)) = denom.clone();
            }

            let mut col = matrix.view_range_mut(j + 1.., j);
            if denom.is_zero() {
                // Possibly semi-definite, check not negative
                if col.iter().any(|e| !e.is_zero()) {
                    return None
                }
            }
            else {
                col /= denom;
            }
            continue;
        }

        // The diagonal element is either zero or its square root could not
        // be taken (e.g. for negative real numbers).
        return None;
    }

    Some(N::one())
}

/// Given the Cholesky decomposition of a matrix `M`, a scalar `sigma` and a vector `x`,
/// performs a rank one update such that we end up with the decomposition of `M + sigma * (x * x.adjoint())`.
///
/// This helper method is called by `rank_one_update` but also `insert_column` and `remove_column`
/// where it is used on a square view of the decomposition
fn rank_one_update<T: Copy + FromPrimitive + RealField, Dm, Sm, Rx, Sx>(
    chol: &mut Matrix<T, Dm, Dm, Sm>,
    x: &mut Vector<T, Rx, Sx>,
    sigma: T::RealField,
) where
    Dm: Dim,
    Rx: Dim,
    Sm: StorageMut<T, Dm, Dm>,
    Sx: StorageMut<T, Rx, U1>,
{
    // heavily inspired by Eigen's `llt_rank_update_lower` implementation https://eigen.tuxfamily.org/dox/LLT_8h_source.html
    let n = x.nrows();
    assert_eq!(
        n,
        chol.nrows(),
        "The input vector must be of the same size as the factorized matrix."
    );

    let mut beta = T::one();

    for j in 0..n {
        // updates the diagonal
        let diag = T::real(unsafe { chol.get_unchecked((j, j)).clone() });
        let diag2 = diag.clone() * diag.clone();
        let xj = unsafe { x.get_unchecked(j).clone() };
        let sigma_xj2 = sigma.clone() * T::modulus_squared(xj.clone());
        let gamma = diag2.clone() * beta.clone() + sigma_xj2.clone();
        let new_diag = (diag2.clone() + sigma_xj2.clone() / beta.clone()).sqrt();
        unsafe { *chol.get_unchecked_mut((j, j)) = T::from_real(new_diag.clone()) };
        beta += sigma_xj2 / diag2;
        // updates the terms of L
        let mut xjplus = x.rows_range_mut(j + 1..);
        let mut col_j = chol.view_range_mut(j + 1.., j);
        // temp_jplus -= (wj / T::from_real(diag)) * col_j;
        xjplus.axpy(-xj.clone() / T::from_real(diag.clone()), &col_j, T::one());
        if !gamma.is_zero() {
            // col_j = T::from_real(nljj / diag) * col_j  + (T::from_real(nljj * sigma / gamma) * T::conjugate(wj)) * temp_jplus;
            col_j.axpy(
                T::from_real(new_diag.clone() * sigma.clone() / gamma) * T::conjugate(xj),
                &xjplus,
                T::from_real(new_diag / diag),
            );
        }
    }
}

