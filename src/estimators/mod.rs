//! A collection of Bayesian state estimators.

pub mod covariance;
pub mod information;
pub mod information_root;
#[cfg(feature = "std")]
pub mod sir;
pub mod ud;
#[cfg(feature = "std")]
pub mod unscented_duplex;
#[cfg(feature = "std")]
pub mod unscented_root;
