#![allow(non_snake_case)]

//! Bayesian estimation noise models.
//!
//! Linear noise models are represented as structs.

use nalgebra::{allocator::Allocator, Const, DefaultAllocator, Dim, DimMin, OMatrix, OVector, RealField};

use crate::matrix;

/// Additive noise.
///
/// Noise represented as a the noise variance vector.
pub struct UncorrelatedNoise<N: RealField, QD: Dim>
where
    DefaultAllocator: Allocator<N, QD>,
{
    /// Noise variance
    pub q: OVector<N, QD>,
}

/// Additive noise.
///
/// Noise represented as a noise covariance matrix.
pub struct CorrelatedNoise<N: RealField, D: Dim>
where
    DefaultAllocator: Allocator<N, D, D>,
{
    /// Noise covariance
    pub Q: OMatrix<N, D, D>,
}

/// Additive noise.
///
/// Noise represented as a noise variance vector and a noise coupling matrix.
/// The noise covariance is G.q.G'.
pub struct CoupledNoise<N: RealField, D: Dim, QD: Dim>
where
    DefaultAllocator: Allocator<N, D, QD> + Allocator<N, QD>,
{
    /// Noise variance
    pub q: OVector<N, QD>,
    /// Noise coupling
    pub G: OMatrix<N, D, QD>,
}

impl<'a, N: Copy + RealField, D: Dim> CorrelatedNoise<N, D>
where
    DefaultAllocator: Allocator<N, D, D> + Allocator<N, D>,
{
    /// Creates a CorrelatedNoise from an CoupledNoise.
    pub fn from_coupled<QD: Dim>(coupled: &'a CoupledNoise<N, D, QD>) -> Self
    where
        DefaultAllocator: Allocator<N, QD, QD> + Allocator<N, D, QD> + Allocator<N, QD>,
    {
        let mut Q = OMatrix::zeros_generic(coupled.G.shape_generic().0, coupled.G.shape_generic().0);
        matrix::quadform_tr(&mut Q, N::one(), &coupled.G, &coupled.q, N::one());
        CorrelatedNoise { Q }
    }

    /// Creates a CorrelatedNoise from an UncorrelatedNoise.
    pub fn from_uncorrelated(uncorrelated: &'a UncorrelatedNoise<N, D>) -> Self
    where
        D: DimMin<D>
    {
        CorrelatedNoise{ Q: OMatrix::from_diagonal(&uncorrelated.q) }
    }
}

impl<N: Copy + RealField, D: Dim> CoupledNoise<N, D, D>
where
    DefaultAllocator: Allocator<N, D, D> + Allocator<N, D>,
{
    /// Creates a CoupledNoise from an UncorrelatedNoise.
    /// The resulting 'G' is an identity matrix.
    pub fn from_uncorrelated(uncorrelated: UncorrelatedNoise<N, D>) -> Self {
        let nrows = uncorrelated.q.shape_generic().0;
        CoupledNoise {
            q: uncorrelated.q,
            G: OMatrix::identity_generic(nrows, nrows),
        }
    }

    /// Creates a CoupledNoise from the Cholesky factor of a CorrelatedNoise.
    /// The CorrelatedNoise must be PSD.
    /// The resulting 'q' is always a vector of 1s.
    pub fn from_correlated(correlated: &CorrelatedNoise<N, D>) -> Result<Self, &'static str> {
        let d = correlated.Q.shape_generic().0;
        let cholesky = correlated.Q.clone().cholesky().ok_or("Q not PSD")?;

        Ok(CoupledNoise {
            q: OVector::repeat_generic(d, Const::<1>, N::one()),
            G: cholesky.l(),
        })
    }
}

#[cfg(test)]
mod tests {
    use nalgebra::Matrix2;

    use super::*;

    /// Simply make sure semidefinate correlated noise can be factorised
    #[test]
    fn correlated_zero_diagonal() {
        CoupledNoise::from_correlated(&CorrelatedNoise{ Q: Matrix2::<f32>::zeros() }).unwrap();
        CoupledNoise::from_correlated(&CorrelatedNoise{ Q: Matrix2::new(1., 0., 0., 0.) }).unwrap();
        CoupledNoise::from_correlated(&CorrelatedNoise{ Q: Matrix2::new(0., 0., 0., 1.) }).unwrap();
    }

    /// Simply make sure not semidefinate correlated noise cannot be factorised
    #[test]
    #[should_panic(expected = "Q not PD")]
    fn correlated_not_semidefinate() {
        CoupledNoise::from_correlated(&CorrelatedNoise{ Q: Matrix2::new(0., 1., 1., 1.) }).unwrap();
    }
}