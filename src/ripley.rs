//! Ripley's K-function and L-function for spatial point pattern analysis.

use crate::poisson::Point2D;
use crate::poisson::Window;

/// Ripley's K-function estimator.
#[derive(Debug, Clone)]
pub struct RipleysK {
    pub points: Vec<Point2D>,
    pub window: Window,
}

impl RipleysK {
    pub fn new(points: Vec<Point2D>, window: Window) -> Self {
        Self { points, window }
    }

    /// Ripley's K at radius `r` with the translation edge correction
    /// (Ohser). NaN with fewer than two points, more than 5000, a point outside
    /// the window, or a radius too large to correct.
    pub fn compute(&self, r: f64) -> f64 {
        let n = self.points.len();
        if !(2..=5000).contains(&n)
            || !(r >= 0.0)
            || self.window.validate().is_err()
            || !self.points.iter().all(|p| self.window.contains(p))
        {
            return f64::NAN;
        }
        let area = self.window.area();
        let mut sum = 0.0;
        for i in 0..n {
            for j in 0..n {
                if i == j || self.points[i].distance_to(&self.points[j]) > r {
                    continue;
                }
                let overlap = self.overlap(&self.points[i], &self.points[j]);
                if overlap <= area * 1e-12 {
                    return f64::NAN;
                }
                sum += 1.0 / overlap;
            }
        }
        sum * area * area / (n as f64 * (n - 1) as f64)
    }

    /// Compute K(r) for multiple radii.
    pub fn compute_curve(&self, radii: &[f64]) -> Vec<(f64, f64)> {
        radii.iter().map(|&r| (r, self.compute(r))).collect()
    }

    /// Area shared by the window and its copy moved by `q - p`.
    fn overlap(&self, p: &Point2D, q: &Point2D) -> f64 {
        match self.window {
            Window::Rect { .. } => {
                (self.window.width() - (q.x - p.x).abs())
                    * (self.window.height() - (q.y - p.y).abs())
            }
            Window::Disk { radius, .. } => {
                let d = p.distance_to(q).min(2.0 * radius);
                2.0 * radius * radius * (d / (2.0 * radius)).acos()
                    - 0.5 * d * (4.0 * radius * radius - d * d).max(0.0).sqrt()
            }
        }
    }

    /// Theoretical K(r) for CSR (Complete Spatial Randomness) in 2D: K(r) = π r².
    pub fn csr_k(r: f64) -> f64 {
        std::f64::consts::PI * r * r
    }
}

/// Ripley's L-function: L(r) = √(K(r) / π) - r.
/// Under CSR, L(r) = 0. Clustering gives L(r) > 0, regularity gives L(r) < 0.
#[derive(Debug, Clone)]
pub struct RipleysL {
    pub k: RipleysK,
}

impl RipleysL {
    pub fn new(points: Vec<Point2D>, window: Window) -> Self {
        Self {
            k: RipleysK::new(points, window),
        }
    }

    /// Compute L(r).
    pub fn compute(&self, r: f64) -> f64 {
        let k_r = self.k.compute(r);
        (k_r / std::f64::consts::PI).sqrt() - r
    }

    /// Compute L(r) for multiple radii.
    pub fn compute_curve(&self, radii: &[f64]) -> Vec<(f64, f64)> {
        radii.iter().map(|&r| (r, self.compute(r))).collect()
    }

    /// Under CSR, L(r) = 0 for all r.
    pub fn csr_l(_r: f64) -> f64 {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::poisson::{HomogeneousPoisson, Window};
    use rand::{thread_rng, Rng};

    fn rect_window() -> Window {
        Window::Rect {
            xmin: 0.0,
            xmax: 10.0,
            ymin: 0.0,
            ymax: 10.0,
        }
    }

    #[test]
    fn test_k_function_csr_near_theoretical() {
        // For CSR, K(r) ≈ π r²
        let mut rng = thread_rng();
        let ppp = HomogeneousPoisson::new(2.0, rect_window());
        let points = ppp.sample(&mut rng).unwrap();
        let k = RipleysK::new(points, rect_window());

        let r = 1.0;
        let k_val = k.compute(r);
        let theoretical = std::f64::consts::PI * r * r;
        // Allow generous tolerance due to sampling
        assert!(
            (k_val - theoretical).abs() < 5.0,
            "K({r}) = {k_val}, expected ~{theoretical}"
        );
    }

    #[test]
    fn test_k_function_zero_points() {
        let k = RipleysK::new(vec![], rect_window());
        assert!(k.compute(1.0).is_nan());
    }

    #[test]
    fn test_k_function_one_point() {
        let k = RipleysK::new(vec![Point2D::new(5.0, 5.0)], rect_window());
        assert!(k.compute(1.0).is_nan());
    }

    #[test]
    fn test_k_function_increases_with_r() {
        let mut rng = thread_rng();
        let ppp = HomogeneousPoisson::new(1.0, rect_window());
        let points = ppp.sample(&mut rng).unwrap();
        let k = RipleysK::new(points, rect_window());

        let k1 = k.compute(0.5);
        let k2 = k.compute(1.0);
        let k3 = k.compute(2.0);
        assert!(k1 <= k2, "K(0.5)={k1} should be ≤ K(1.0)={k2}");
        assert!(k2 <= k3, "K(1.0)={k2} should be ≤ K(2.0)={k3}");
    }

    #[test]
    fn test_l_function_near_zero_for_csr() {
        let mut rng = thread_rng();
        let ppp = HomogeneousPoisson::new(2.0, rect_window());
        let points = ppp.sample(&mut rng).unwrap();
        let l = RipleysL::new(points, rect_window());

        let l_val = l.compute(1.0);
        // Under CSR, L(r) ≈ 0
        assert!(l_val.abs() < 2.0, "L(1.0) = {l_val}, expected near 0");
    }

    #[test]
    fn test_l_function_csr_constant() {
        assert!((RipleysL::csr_l(1.0)).abs() < 1e-10);
        assert!((RipleysL::csr_l(5.0)).abs() < 1e-10);
    }

    #[test]
    fn test_csr_k_formula() {
        let r = 2.0;
        assert!((RipleysK::csr_k(r) - std::f64::consts::PI * 4.0).abs() < 1e-10);
    }

    #[test]
    fn test_compute_curve() {
        let k = RipleysK::new(
            vec![Point2D::new(1.0, 1.0), Point2D::new(2.0, 2.0)],
            rect_window(),
        );
        let curve = k.compute_curve(&[0.5, 1.0, 2.0]);
        assert_eq!(curve.len(), 3);
        assert!((curve[0].0 - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_l_function_curve() {
        let l = RipleysL::new(
            vec![Point2D::new(1.0, 1.0), Point2D::new(2.0, 2.0)],
            rect_window(),
        );
        let curve = l.compute_curve(&[0.5, 1.0]);
        assert_eq!(curve.len(), 2);
    }

    #[test]
    fn test_k_function_clustered_pattern() {
        // Create a clustered pattern: points near origin
        let points: Vec<Point2D> = (0..20)
            .map(|_| {
                Point2D::new(
                    rand::thread_rng().gen_range(-0.5..0.5),
                    rand::thread_rng().gen_range(-0.5..0.5),
                )
            })
            .collect();
        let w = Window::Rect {
            xmin: -5.0,
            xmax: 5.0,
            ymin: -5.0,
            ymax: 5.0,
        };
        let k = RipleysK::new(points, w);
        let k_val = k.compute(1.0);
        let theoretical = std::f64::consts::PI;
        // Clustered → K(r) > π r²
        assert!(
            k_val > theoretical,
            "Clustered K(1)={k_val} should be > π={theoretical}"
        );
    }
}
