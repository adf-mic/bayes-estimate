//! Sampling Importance Resampleing estimation.
//! Also know as a weighted Booststrap.
//!
//! References
//!  [1] "Novel approach to nonlinear-non-Guassian Bayesian state estimation"
//!   NJ Gordon, DJ Salmond, AFM Smith IEE Proceeding-F Vol.140 No.2 April 1993
//!  [2] Building Robust Simulation-based Filter for Evolving Data Sets"
//!   J Carpenter, P Clifford, P Fearnhead Technical Report Unversity of Oxford
//!
//! A variety of resampling algorithms can be used for SIR.
//! There are implementations for two algorithms:
//!   standard_resample: Standard resample algorithm from [1]
//!   systematic_resample: A Simple stratified resampler from [2]
//!
//! Samples are stored as column slices in a Matrix.
//!
//! NOTES:
//!  SIR algorithms is sensitive to the PRNG properties.
//!  In particular we require that the uniform random number range be [0..1) NOT [0..1].
//!  Quantisation generated random number must not approach the sample size.  This will result in quantisation
//!  of the resampling. For example if random identically equal to 0 becomes highly probable due to quantisation
//!  this will result in the first sample being selectively draw whatever its likelihood.
//!
//! Numerics:
//!   Resampling requires comparisons of normalised likelihoods. These may become insignificant if
//!   likelihoods have a large range. Resampling becomes ill conditioned for these samples.


use na::{DefaultAllocator, Dim, MatrixN, RealField, U1, VectorN};
use na::{Dynamic, MatrixMN, MatrixSliceMut};
use na::allocator::Allocator;
use na::storage::{CStride, RStride};
use na::storage::Storage;
use nalgebra as na;
use num_traits::{Pow, ToPrimitive};
use rand_core::RngCore;
use rand_distr::{Distribution, StandardNormal};

use crate::estimators::sir;
use crate::models::{Estimator, KalmanEstimator, KalmanState};
use crate::noise::{CorrelatedNoise, CoupledNoise};

/// Sample state using a matrix column slice.
///
/// State distribution is represented as state samples and their likelihood.
pub struct SampleState<N: RealField, D: Dim>
where
    DefaultAllocator: Allocator<N, D, Dynamic>
{
    /// State samples
    pub s: Samples<N, D>,
    /// and their likelihoods (bootstrap weights)
    pub w: Likelihoods,
    /// A PRNG use to draw random samples
    pub rng: Box<dyn RngCore>
}

/// State samples.
///
/// Each sample is a column slice of a Matrix.
pub type Samples<N, D> = MatrixMN<N, D, Dynamic>;

pub type Slice<'s, N, D> = MatrixSliceMut<'s, N, D, U1, RStride<N, D, Dynamic>, CStride<N, D, Dynamic>>;

/// likelihoods.
pub type Likelihoods = Vec<f32>;

/// Resample count.
pub type Resamples = Vec<u32>;

/// A resampling function.
pub type Resampler = dyn FnMut(&mut Likelihoods, &mut dyn RngCore) -> Result<(Resamples, u32, f32), &'static str>;

/// A roughening function.
pub type Roughener<N, D> = dyn FnMut(&mut Samples<N, D>, &mut dyn RngCore);


impl<N: RealField, D: Dim> SampleState<N, D>
where
    DefaultAllocator: Allocator<N, D, Dynamic> + Allocator<N, D>
{
    pub fn new_equal_likelihood(s: Samples<N, D>, rng: Box<dyn RngCore>) -> SampleState<N, D> {
        let samples = s.ncols();
        SampleState {
            s,
            w: vec![1f32; samples],
            rng
        }
    }

    /// Predict state using a state prediction function 'f'.
    pub fn predict(&mut self, f: fn(&Slice<N, D>) -> VectorN<N, D>)
        where
            DefaultAllocator: Allocator<N, D>
    {
        // Predict particles s using supplied prediction function
        for c in 0..self.s.ncols() {
            let mut ssi = self.s.column_mut(c);
            ssi.copy_from(&f(&ssi))
        }
    }

    pub fn predict_sampled(&mut self, f: impl Fn(&Slice<N, D>, &mut dyn RngCore) -> VectorN<N, D>)
    {
        // Predict particles s using supplied prediction function
        for si in 0..self.s.ncols() {
            let mut ssi = self.s.column_mut(si);
            let ps = f(&ssi, &mut self.rng);
            ssi.copy_from(&ps)
        }
    }

    /// Observe sample likelihoods using a likelihood function 'l'.
    /// The sample likelihoods are multiplied by the observed likelihoods.
    pub fn observe<LikelihoodFn>(&mut self, l: LikelihoodFn)
        where
            LikelihoodFn: Fn(&Slice<N, D>) -> f32,
    {
        let mut wi = self.w.iter_mut();
        for si in 0..self.s.ncols() {
            let ssi = &self.s.column_mut(si);
            let w = wi.next().unwrap();
            *w *= l(&ssi);
        }
    }

    /// Observe sample likelihoods directly.
    /// The sample likelihoods are multiplied by these likelihoods.
    pub fn observe_likelihood(&mut self, l: Likelihoods) {
        assert!(self.w.len() == l.len());
        let mut li = l.iter();
        for wi in self.w.iter_mut() {
            *wi *= li.next().unwrap();
        }
    }

    /// Resample using likelihoods and roughen the sample state.
    /// Error returns:
    ///   When the resampler fails due to numeric problems with the likelihoods
    /// Returns:
    ///  number of unique samples,
    ///  smallest normalised likelohood, to determine numerical conditioning of likehoods
    pub fn update_resample(&mut self, resampler: &mut Resampler, roughener: &mut Roughener<N, D>) -> Result<(u32, f32), &'static str>
    {
        // Resample based on likelihoods
        let (resamples, unqiue_samples, lcond) = resampler(&mut self.w, self.rng.as_mut())?;

        // select live sample and roughen
        live_samples(&mut self.s, &resamples);
        roughener(&mut self.s, self.rng.as_mut()); // Roughen samples

        self.w.fill(1.);        // Resampling results in uniform likelihoods

        Ok((unqiue_samples, lcond))
    }
}

/// Update 's' by selectively copying resamples.
/// Uses a in-place copying algorithm:
/// First copy the live samples (those resampled) to end of s.
/// Replicate live sample in-place start an the begining of s.
fn live_samples<N: RealField, D:Dim>(s: &mut Samples<N, D>, resamples: &Resamples)
    where
        DefaultAllocator: Allocator<N, D, Dynamic>,
{
    // reverse_copy_if live
    let mut si = s.ncols();
    let mut livei = si;
    for pr in resamples.iter().rev() {
        si -= 1;
        if *pr > 0 {
            livei -= 1;
            let mut cc = s.columns_range_pair_mut(livei, si);
            cc.0.copy_from(&cc.1);
        }
    }
    assert!(si == 0);

    // Replicate live samples
    si = 0;
    for pr in resamples {
        let mut res = *pr;
        if res > 0 {
            loop {
                if si != livei {
                    let mut cc = s.columns_range_pair_mut(si, livei);
                    cc.0.copy_from(&cc.1);
                }
                si += 1;
                res -= 1;
                if res == 0 { break; }
            }
            livei += 1;
        }
    }
    assert!(si == s.ncols());
    assert!(livei == s.ncols());
}

impl<N: RealField, D: Dim> Estimator<N, D> for SampleState<N, D>
    where
        DefaultAllocator: Allocator<N, D, Dynamic> + Allocator<N, D>
{
    fn state(&self) -> Result<VectorN<N, D>, &'static str> {
        // Mean of distribution: mean of particles
        let s_shape = self.s.data.shape();
        let mut x = VectorN::zeros_generic(s_shape.0, U1);
        for si in 0..self.s.ncols() {
            x += self.s.column(si);
        }
        x /= N::from_usize(self.s.ncols()).unwrap();

        Ok(x)
    }
}

/// Min max roughening.
///
/// Uses algorithm from Ref[1].
/// max-min in each state dimension in the samples determines the amount of normally distrubuted noise added to that
/// dimension for each sample.
///
/// 'k' is scaling factor for normally distributed noise
///
/// Numerics:
///  If the are very few unique samples the roughening will colapse as it is not representative of the true state distribution.
pub fn roughen_minmax<N: RealField, D:Dim>(s: &mut Samples<N, D>, k: f32, rng: &mut dyn RngCore)
where
    DefaultAllocator: Allocator<N, D, Dynamic> + Allocator<N, D>,
{
    let x_dim = s.data.shape().0;
    let x_size = x_dim.value();
    // Scale sigma by constant and state dimensions
    let sigma_scale = k * f32::pow(s.ncols() as f32, -1f32/(x_size as f32));

    // Find min and max state dimension in all states
    let mut xmin = s.column(0).clone_owned();
    let mut xmax = xmin.clone();
    for si in 0..s.ncols() { 	// Loop includes 0 to simplify code
        let mut ssi = s.column_mut(si);

        let mut mini = xmin.iter_mut();
        let mut maxi = xmax.iter_mut();

        for xd in ssi.iter_mut() {
            let minx = mini.next().unwrap();
            let maxx = maxi.next().unwrap();

            if *xd < *minx {*minx = *xd;}
            if *xd > *maxx {*maxx = *xd;}
        }
    }
    // Roughening st.dev from scaled max-min
    let sigma = (xmax - xmin) * N::from_f32(sigma_scale).unwrap();
    // Apply additive normally distributed noise to  to each state b
    for mut si in s.column_iter_mut() {
        // normally distribute noise with std dev determined by sigma for that dimension
        let normal = StandardNormal.sample_iter(&mut *rng).map(|n| {N::from_f32(n).unwrap()});
        let mut nr = VectorN::<N, D>::from_iterator_generic(x_dim, U1, normal.take(x_size));
        for (ni, n) in nr.iter_mut().enumerate() {
            *n *= sigma[ni];
        }
        // add noise
        si += nr;
    }
}

/// Couple noise roughening.
///
/// The roughening is scaled by the deviation of the noise.
///
/// 'k' is scaling factor for normally distributed noise
pub fn roughen_noise<N: RealField, D: Dim, ND: Dim>(s: &mut Samples<N, D>, noise: &CoupledNoise<N, D, ND>, k: f32, rng: &mut dyn RngCore)
    where
        DefaultAllocator: Allocator<N, D, Dynamic> + Allocator<N, D, ND> + Allocator<N, ND, ND> + Allocator<N, D> + Allocator<N, ND>
{
    // Roughening st.dev from scaled  and state dimensions
    let sigma_scale = N::from_f32(k * f32::pow(s.len() as f32, -1f32/(noise.G.nrows() as f32))).unwrap();
    let mut coupling = noise.G.clone();
    for (i, mut c) in coupling.column_iter_mut().enumerate() {
        c *= sigma_scale * noise.q[i];
    }
    let noise = sir::normal_noise_sampler_coupled(coupling);

    for mut si in s.column_iter_mut() {
        si += noise(&mut *rng);
    }
}

impl<N: RealField, D: Dim> KalmanEstimator<N, D> for SampleState<N, D>
    where
        DefaultAllocator: Allocator<N, D, Dynamic> + Allocator<N, D, D> + Allocator<N, U1, D> + Allocator<N, D>,
{
    fn init(&mut self, state: &KalmanState<N, D>) -> Result<(), &'static str> {
        for mut si in self.s.column_iter_mut() {
            si.copy_from(&state.x);
        }
        let coupled_noise = CoupledNoise::from_correlated(&CorrelatedNoise { Q: state.X.clone() })?;
        let sampler = sir::normal_noise_sampler_coupled(coupled_noise.G);
        self.predict_sampled(move |x: &Slice<N,D>, rng: &mut dyn RngCore| -> VectorN<N,D> {
            x + sampler(rng)
        });

        Ok(())
    }

    fn kalman_state(&self) -> Result<KalmanState<N, D>, &'static str> {
        let x = self.state()?;
        // Covariance of distribution: covariance of particles
        let s_shape = self.s.data.shape();
        let mut xx = MatrixN::zeros_generic(s_shape.0, s_shape.0);

        for si in self.s.column_iter() {
            let sx = si - &x;
            let sxt = sx.transpose();
            xx += sx * sxt;
        }
        xx /= N::from_usize(self.s.ncols()).unwrap();

        Ok(KalmanState { x, X: xx })
    }
}

pub fn gaussian_observation_likelihood<'r, N: RealField + ToPrimitive, D: Dim, ZD: Dim>(
    z: &'r VectorN<N, ZD>,
    h: fn(&Slice<N, D>) -> VectorN<N, ZD>,
    noise: &CorrelatedNoise<N, ZD>)
        -> impl Fn(&Slice<N, D>) -> f32 + 'r
where
    DefaultAllocator: Allocator<N, D, Dynamic> + Allocator<N, ZD, ZD> + Allocator<N, D> + Allocator<N, ZD>
{
    // Observation Likelihood for correlated Gaussian noise
    let cholesky = noise.Q.clone().cholesky().unwrap();
    let zinv = cholesky.inverse();
    let zinv_diagonal = cholesky.l_dirty().iter().step_by(noise.Q.nrows()+1);
    let determinate_zinv = zinv_diagonal.fold(N::one(), |prod: N, n: &N| prod * *n).to_f32().unwrap();

    move |x: &Slice<N, D>| -> f32 {
        let innov = z - h(x);
        let logl = innov.dot(&(&zinv * &innov)).to_f32().unwrap();
        (-0.5 * (logl + determinate_zinv.ln())).exp()
    }
}
