#![deny(unsafe_code)]
#![allow(
    clippy::needless_range_loop,
    clippy::type_complexity,
    clippy::ptr_arg,
    clippy::excessive_precision,
    // `!(x >= 0.0)` is used on purpose: it also rejects NaN
    clippy::neg_cmp_op_on_partial_ord
)]
//! # lau-stochastic-geometry
//!
//! Stochastic geometry for agent uncertainty quantification.
//!
//! Provides tools for:
//! - Poisson point processes (homogeneous and inhomogeneous)
//! - Boolean model (random grains on point processes)
//! - Voronoi tessellation and Delaunay triangulation
//! - Ripley's K-function and L-function
//! - Minkowski functionals (Euler characteristic, perimeter, area)
//! - Percolation threshold detection
//! - Gaussian random fields with Matérn covariance
//! - Agent uncertainty as spatial point patterns and random sets

/// Why a computation was refused: invalid, degenerate or too large input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeomError(pub String);

impl std::fmt::Display for GeomError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for GeomError {}

pub(crate) fn err<T>(why: &str) -> Result<T, GeomError> {
    Err(GeomError(why.to_string()))
}

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

pub mod agent_uncertainty;
pub mod boolean_model;
pub mod delaunay;
pub mod minkowski;
pub mod percolation;
pub mod poisson;
pub mod random_field;
pub mod ripley;
pub mod voronoi;

pub use agent_uncertainty::AgentUncertainty;
pub use boolean_model::BooleanModel;
pub use delaunay::DelaunayTriangulation;
pub use minkowski::MinkowskiFunctionals;
pub use percolation::PercolationDetector;
pub use poisson::{HomogeneousPoisson, InhomogeneousPoisson};
pub use random_field::GaussianRandomField;
pub use ripley::{RipleysK, RipleysL};
pub use voronoi::VoronoiTessellation;
