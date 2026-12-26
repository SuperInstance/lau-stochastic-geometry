#![deny(unsafe_code)]
#![allow(
    clippy::needless_range_loop,
    clippy::type_complexity,
    clippy::ptr_arg,
    clippy::excessive_precision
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
