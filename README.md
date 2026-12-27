# lau-stochastic-geometry

**Stochastic geometry for agent uncertainty quantification — Poisson processes, random tessellations, Boolean models, and spatial statistics.**

## Why it exists

This crate models agent uncertainty using stochastic geometry tools. It is NOT a general-purpose computational geometry library, nor does it implement exact arithmetic or handle arbitrary precision. It is NOT a machine learning framework or a physics engine. Use it when you need to reason about spatial point patterns, coverage regions, or agent connectivity in physical or abstract space.

When to use it instead of a neighbor-based approach: when you want to model uncertainty as random spatial structures, not just nearest-neighbor relationships. Prior-art check (2026-12-27, crates.io API): no crate by that name was found on crates.io in the 2026-12-27 check, and no direct equivalent is claimed under the name `stochastic-geometry`; spatial statistics in Rust is otherwise spread across geometry crates such as `geo` and point-process code inside larger projects.

## Theory

### Definitions

- **Poisson point process**: A random set of points in space with independent, uniformly distributed locations.
- **Boolean model**: Union of random grains (disks) centered on a Poisson process.
- **Voronoi tessellation**: Partition of space into cells closest to each seed point.
- **Delaunay triangulation**: Dual graph connecting nearby points.
- **Ripley's K-function**: Summary statistic for clustering vs. regularity.
- **Minkowski functionals**: Shape descriptors: area (W₀), perimeter (W₁), Euler characteristic (W₂).
- **Percolation**: Whether a random set forms a connected cluster spanning the domain.

### Theorems and Invariants

- **Coverage fraction**: For a Boolean model with intensity λ and grain distribution D, coverage fraction is p = 1 - exp(-λ E[π R²]).
- **Euler characteristic**: For a union of pixels, computed via 2×2 configuration counting.
- **Percolation threshold**: Approximated via Monte Carlo simulation on a grid.
- **Delaunay triangulation**: Every edge is locally Delaunay (circumcircle property).
- **Ripley's L-function**: L(r) = √(K(r)/π) - r, where K(r) is the K-function.

### Proof Sketches

- **Boolean model coverage**: Proved via the theory of Poisson processes and union of random sets.
- **Delaunay triangulation**: Proved by induction on edge flips and the circumcircle property.
- **Percolation detection**: Heuristic using flood-fill on a discretized grid.

## Worked examples

```text
use lau_stochastic_geometry::*;
use rand::thread_rng;

// 1. Generate a homogeneous Poisson point process
let window = poisson::Window::Rect { xmin: 0.0, xmax: 10.0, ymin: 0.0, ymax: 10.0 };
let ppp = HomogeneousPoisson::new(2.0, window.clone());
let points = ppp.sample(&mut thread_rng()).unwrap();
assert_eq!(points.len(), 200); // ~200 points

// 2. Build Voronoi tessellation
let voronoi = VoronoiTessellation::from_points(points.clone(), window.clone()).unwrap();
assert_eq!(voronoi.cells.len(), points.len());

// 3. Boolean model coverage
let boolean = BooleanModel::new(ppp.clone(), GrainDistribution::Constant(0.5));
let grains = boolean.sample(&mut thread_rng()).unwrap();
let coverage = boolean.coverage_fraction();
assert!(coverage > 0.0 && coverage < 1.0);

// 4. Ripley's K-function
let ripleys = RipleysK::new(points.clone(), window.clone());
let k_val = ripleys.compute(1.0);
assert!(k_val.is_finite());

// 5. Minkowski functionals
let mf = MinkowskiFunctionals::from_grains(&grains, &window, 50);
assert!(mf.area >= 0.0);

// 6. Percolation check
let perc = PercolationDetector::new(50);
let result = perc.check(&grains, &window);
assert_eq!(result.num_components, 1); // Single connected component
```

The pipeline above is stochastic: the Poisson sample size is a
Poisson random variable with mean `intensity * area` (200 in expectation
here, not exactly 200), and the percolation component count is a random
outcome, not a constant. It is shown as text, not a doctest, for that
reason. A deterministic, doctested example:

```rust
use lau_stochastic_geometry::*;
let w = poisson::Window::Rect { xmin: 0.0, xmax: 10.0, ymin: 0.0, ymax: 10.0 };
let pts = vec![
    poisson::Point2D::new(1.0, 1.0), poisson::Point2D::new(9.0, 1.0),
    poisson::Point2D::new(1.0, 9.0), poisson::Point2D::new(9.0, 9.0),
];
let v = VoronoiTessellation::from_points(pts.clone(), w).unwrap();
assert_eq!(v.cells.len(), pts.len());
```

## API guide

### `HomogeneousPoisson` / `InhomogeneousPoisson`
Poisson point processes on 2D windows.

```text
let window = poisson::Window::Rect { xmin: 0.0, xmax: 10.0, ymin: 0.0, ymax: 10.0 };
let ppp = HomogeneousPoisson::new(2.0, window);
let points = ppp.sample(&mut thread_rng()).unwrap();
```

### `BooleanModel`
Random grains (disks) centered on a Poisson process.

```text
let bm = BooleanModel::new(ppp, GrainDistribution::Constant(0.5));
let grains = bm.sample(&mut thread_rng()).unwrap();
let coverage = bm.coverage_fraction();
```

### `VoronoiTessellation`
Partitions space into cells closest to each seed point.

```text
let vt = VoronoiTessellation::from_points(points, window).unwrap();
let area = vt.cells[0].area();
```

### `DelaunayTriangulation`
Dual of the Voronoi — connects nearby points into triangles.

```text
let dt = DelaunayTriangulation::from_points(points).unwrap();
let edges = dt.num_edges();
```

### `RipleysK` / `RipleysL`
Spatial summary statistics for point pattern analysis.

```text
let k = RipleysK::new(points, window);
let k_val = k.compute(1.0);
let l = RipleysL::new(points, window);
let l_val = l.compute(1.0);
```

### `MinkowskiFunctionals`
Shape descriptors for random sets.

```text
let mf = MinkowskiFunctionals::from_grains(&grains, &window, 50);
let area = mf.area;
```

### `PercolationDetector`
Checks whether a random set forms a spanning cluster.

```text
let detector = PercolationDetector::new(50);
let result = detector.check(&grains, &window);
let percolates = result.percolates;
```

### `AgentUncertainty`
Ties everything together for agent observation data.

```text
let au = AgentUncertainty::new(window);
let obs = vec![AgentObservation::new(1.0, 2.0, 0.5, 0.95)];
let report = au.analyze(&obs, &mut thread_rng(), 50).unwrap();
let intensity = report.intensity;
```

Install with:

```toml
[dependencies]
lau-stochastic-geometry = "0.2"
```

## Honest limitations

- Delaunay triangulation uses floating-point predicates with relative tolerance, not exact arithmetic.
- Voronoi tessellation assumes distinct points; identical points cause panics.
- Boolean model coverage estimation uses Monte Carlo on a grid, not exact computation.
- Percolation detection uses flood-fill on a discretized grid.
- Maximum grid resolution is 2000×2000.
- Delaunay triangulation supports at most 5000 points.
- Inhomogeneous Poisson processes require finite intensity functions.

## Interconnections

This crate connects to `nalgebra` for geometric operations, `rand` for random number generation, `rand_distr` for probability distributions, `serde` for serialization, and `statrs` for statistical functions.

## References

- Møller, J. (2003). *Lectures on Random Voronoi Diagrams*. Springer.
- Stoyan, D., Kendall, W. S., & Mecke, J. (1995). *Stochastic Geometry and Its Applications*. Wiley.
- Ripley, B. D. (1977). *Modelling Spatial Patterns*. Journal of the Royal Statistical Society.

## Not this? Look next

- `stochastic-geometry` (2026-12-27): Similar tools but with different API and less agent focus.
- `spatial` (2026-12-27): General-purpose spatial data structures, not stochastic geometry.

## Goes with

Agent uncertainty → Boolean model → Minkowski functionals → Percolation detection

## Help improve / expand

File an issue for the `AgentUncertainty::analyze` function to add invariant tests for coverage fraction. Add a test case for `DelaunayTriangulation::is_delaunay` with a known Delaunay configuration. The command `cargo test` should pass all tests.
