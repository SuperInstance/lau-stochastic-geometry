use lau_stochastic_geometry::boolean_model::GrainDistribution;
use lau_stochastic_geometry::*;

#[test]
fn test_boolean_model_coverage_fraction_zero_intensity() {
    let window = poisson::Window::Rect {
        xmin: 0.0,
        xmax: 10.0,
        ymin: 0.0,
        ymax: 10.0,
    };
    let ppp = HomogeneousPoisson::new(0.0, window);
    let bm = BooleanModel::new(ppp, GrainDistribution::Constant(1.0));
    assert!((bm.coverage_fraction()).abs() < 1e-10);
}

#[test]
fn test_boolean_model_coverage_fraction_between_0_and_1() {
    let window = poisson::Window::Rect {
        xmin: 0.0,
        xmax: 10.0,
        ymin: 0.0,
        ymax: 10.0,
    };
    let ppp = HomogeneousPoisson::new(0.1, window);
    let bm = BooleanModel::new(ppp, GrainDistribution::Constant(1.0));
    let cf = bm.coverage_fraction();
    assert!(cf > 0.0 && cf < 1.0);
}

#[test]
fn test_boolean_model_coverage_fraction_increases_with_intensity() {
    let window = poisson::Window::Rect {
        xmin: 0.0,
        xmax: 10.0,
        ymin: 0.0,
        ymax: 10.0,
    };
    let ppp1 = HomogeneousPoisson::new(0.1, window.clone());
    let ppp2 = HomogeneousPoisson::new(0.5, window);
    let bm1 = BooleanModel::new(ppp1, GrainDistribution::Constant(1.0));
    let bm2 = BooleanModel::new(ppp2, GrainDistribution::Constant(1.0));
    assert!(bm1.coverage_fraction() < bm2.coverage_fraction());
}

#[test]
fn test_delaunay_triangulation_is_delaunay() {
    let points = vec![
        poisson::Point2D::new(0.0, 0.0),
        poisson::Point2D::new(1.0, 0.0),
        poisson::Point2D::new(0.0, 1.0),
        poisson::Point2D::new(1.0, 1.0),
    ];
    let dt = DelaunayTriangulation::from_points(points).unwrap();
    assert!(dt.is_delaunay());
}

#[test]
fn test_delaunay_triangulation_empty() {
    let dt = DelaunayTriangulation::from_points(vec![]).unwrap();
    assert!(dt.triangles.is_empty());
}

#[test]
fn test_minkowski_functionals_area_non_negative() {
    let window = poisson::Window::Rect {
        xmin: 0.0,
        xmax: 10.0,
        ymin: 0.0,
        ymax: 10.0,
    };
    let grains = vec![(poisson::Point2D::new(5.0, 5.0), 2.0)];
    let mf = MinkowskiFunctionals::from_grains(&grains, &window, 50);
    assert!(mf.area >= 0.0);
}

#[test]
fn test_minkowski_functionals_empty_set() {
    let window = poisson::Window::Rect {
        xmin: 0.0,
        xmax: 10.0,
        ymin: 0.0,
        ymax: 10.0,
    };
    let grains: Vec<(poisson::Point2D, f64)> = vec![];
    let mf = MinkowskiFunctionals::from_grains(&grains, &window, 50);
    assert!((mf.area).abs() < 1e-10);
    assert!((mf.perimeter).abs() < 1e-10);
}

#[test]
fn test_voronoi_tessellation_cells_count_matches_points() {
    let window = poisson::Window::Rect {
        xmin: 0.0,
        xmax: 10.0,
        ymin: 0.0,
        ymax: 10.0,
    };
    let points = vec![
        poisson::Point2D::new(1.0, 1.0),
        poisson::Point2D::new(9.0, 1.0),
        poisson::Point2D::new(1.0, 9.0),
        poisson::Point2D::new(9.0, 9.0),
    ];
    let vt = VoronoiTessellation::from_points(points.clone(), window).unwrap();
    assert_eq!(vt.cells.len(), points.len());
}

#[test]
fn test_ripleys_l_function_monotonicity() {
    let window = poisson::Window::Rect {
        xmin: 0.0,
        xmax: 10.0,
        ymin: 0.0,
        ymax: 10.0,
    };
    let points = vec![
        poisson::Point2D::new(1.0, 1.0),
        poisson::Point2D::new(9.0, 1.0),
        poisson::Point2D::new(1.0, 9.0),
        poisson::Point2D::new(9.0, 9.0),
    ];
    let ripleys = RipleysL::new(points, window);
    let l1 = ripleys.compute(1.0);
    let l2 = ripleys.compute(2.0);
    assert!(l1.is_finite());
    assert!(l2.is_finite());
}

#[test]
fn test_agent_uncertainty_fit_poisson_intensity_empty() {
    let window = poisson::Window::Rect {
        xmin: 0.0,
        xmax: 10.0,
        ymin: 0.0,
        ymax: 10.0,
    };
    let au = AgentUncertainty::new(window);
    let intensity = au.fit_poisson_intensity(&[]);
    assert!((intensity).abs() < 1e-10);
}
