use lau_stochastic_geometry::boolean_model::{BooleanModel, GrainDistribution};
use lau_stochastic_geometry::delaunay::DelaunayTriangulation;
use lau_stochastic_geometry::minkowski::MinkowskiFunctionals;
use lau_stochastic_geometry::poisson::{poisson_pmf, HomogeneousPoisson, Point2D, Window};
use lau_stochastic_geometry::random_field::MaternParams;
use lau_stochastic_geometry::ripley::RipleysK;
use lau_stochastic_geometry::voronoi::VoronoiTessellation;
use rand::{rngs::StdRng, Rng, SeedableRng};

const UNIT: Window = Window::Rect {
    xmin: 0.0,
    xmax: 10.0,
    ymin: 0.0,
    ymax: 10.0,
};

fn points(rng: &mut StdRng, n: usize, w: f64, h: f64) -> Vec<Point2D> {
    (0..n)
        .map(|_| Point2D::new(rng.gen::<f64>() * w, rng.gen::<f64>() * h))
        .collect()
}

#[test]
fn voronoi_cell_holds_the_points_nearest_its_seed() {
    let mut rng = StdRng::seed_from_u64(1);
    for _ in 0..50 {
        let n = rng.gen_range(1..15);
        let v = VoronoiTessellation::from_points(points(&mut rng, n, 10.0, 10.0), UNIT).unwrap();
        assert!((v.total_area() - 100.0).abs() < 1e-6, "{}", v.total_area());
        for c in &v.cells {
            // the centroid of a cell is nearest to that cell's own seed
            let k = c.vertices.len() as f64;
            let m = Point2D::new(
                c.vertices.iter().map(|p| p.x).sum::<f64>() / k,
                c.vertices.iter().map(|p| p.y).sum::<f64>() / k,
            );
            for other in &v.cells {
                assert!(m.distance_to(&c.seed) <= m.distance_to(&other.seed) + 1e-9);
            }
        }
    }
}

fn cross(o: &Point2D, a: &Point2D, b: &Point2D) -> f64 {
    (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x)
}

fn hull_area(mut p: Vec<Point2D>) -> f64 {
    p.sort_by(|a, b| (a.x, a.y).partial_cmp(&(b.x, b.y)).unwrap());
    let mut hull: Vec<Point2D> = Vec::new();
    for _ in 0..2 {
        let start = hull.len();
        for q in &p {
            while hull.len() >= start + 2
                && cross(&hull[hull.len() - 2], &hull[hull.len() - 1], q) <= 0.0
            {
                hull.pop();
            }
            hull.push(q.clone());
        }
        hull.pop();
        p.reverse();
    }
    let o = Point2D::new(0.0, 0.0);
    (0..hull.len())
        .map(|i| cross(&o, &hull[i], &hull[(i + 1) % hull.len()]))
        .sum::<f64>()
        / 2.0
}

#[test]
fn delaunay_fills_the_convex_hull_with_empty_circles() {
    let mut rng = StdRng::seed_from_u64(2);
    for case in 0..200 {
        let n = rng.gen_range(3..25);
        let h = if case % 2 == 0 { 10.0 } else { 0.05 };
        let p = points(&mut rng, n, 10.0, h);
        let want = hull_area(p.clone());
        let d = DelaunayTriangulation::from_points(p).unwrap();
        assert!(
            (d.total_area() - want).abs() < 1e-9 * want.max(1.0),
            "case {case}"
        );
        assert!(d.is_delaunay(), "case {case}");
    }
}

#[test]
fn matern_matches_tabled_bessel_values() {
    // K_0(1), K_1(1), K_1(2) from Abramowitz and Stegun, table 9.8
    let m = MaternParams::new(1.0, 2.0_f64.sqrt(), 1.0);
    assert!((m.covariance(1.0) - 0.601_907_230_197).abs() < 1e-9);
    assert!((m.covariance(2.0) - 2.0 * 0.139_865_881_817).abs() < 1e-9);
    let half = MaternParams::new(2.0, 3.0, 0.5);
    assert!((half.covariance(1.5) - 2.0 * (-0.5_f64).exp()).abs() < 1e-9);
}

#[test]
fn ripley_k_is_unbiased_for_uniform_points() {
    let mut rng = StdRng::seed_from_u64(3);
    let runs = 3000;
    let mean = (0..runs)
        .map(|_| RipleysK::new(points(&mut rng, 20, 10.0, 10.0), UNIT).compute(6.0))
        .sum::<f64>()
        / runs as f64;
    let want = std::f64::consts::PI * 36.0;
    assert!((mean - want).abs() < 0.02 * want, "{mean} {want}");
}

#[test]
fn coverage_uses_the_mean_square_radius() {
    let ppp = HomogeneousPoisson::new(0.2, UNIT);
    let bm = BooleanModel::new(ppp, GrainDistribution::Exponential { mean: 1.0 });
    let want = 1.0 - (-0.2 * std::f64::consts::PI * 2.0_f64).exp();
    assert!((bm.coverage_fraction() - want).abs() < 1e-12);
}

#[test]
fn diagonal_pixels_touch() {
    // two closed pixels that share a corner are one piece
    let w = Window::Rect {
        xmin: 0.0,
        xmax: 4.0,
        ymin: 0.0,
        ymax: 4.0,
    };
    let grains = [(Point2D::new(1.5, 1.5), 0.1), (Point2D::new(2.5, 2.5), 0.1)];
    let m = MinkowskiFunctionals::from_grains(&grains, &w, 4);
    assert_eq!(m.euler_characteristic, 1);
}

#[test]
fn pmf_is_right_past_twenty() {
    let exact: f64 = (1..=21).fold((-5.0_f64).exp(), |p, k| p * 5.0 / k as f64);
    assert!((poisson_pmf(21, 5.0) / exact - 1.0).abs() < 1e-9);
}

#[test]
fn invalid_input_is_refused_not_guessed() {
    let mut rng = StdRng::seed_from_u64(4);
    assert!(HomogeneousPoisson::new(-1.0, UNIT)
        .sample(&mut rng)
        .is_err());
    assert!(HomogeneousPoisson::new(f64::NAN, UNIT)
        .sample(&mut rng)
        .is_err());
    assert!(HomogeneousPoisson::new(1e12, UNIT)
        .sample(&mut rng)
        .is_err());
    let twice = vec![Point2D::new(1.0, 1.0), Point2D::new(1.0, 1.0)];
    assert!(VoronoiTessellation::from_points(twice.clone(), UNIT).is_err());
    assert!(DelaunayTriangulation::from_points(twice).is_err());
    assert!(MaternParams::new(-1.0, 1.0, 1.0).covariance(1.0).is_nan());
    assert!(RipleysK::new(Vec::new(), UNIT).compute(1.0).is_nan());
}
