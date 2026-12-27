//! Delaunay triangulation from random points.

use crate::poisson::Point2D;
use crate::{err, GeomError};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// A triangle defined by three vertex indices.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Triangle {
    pub i: usize,
    pub j: usize,
    pub k: usize,
}

impl Triangle {
    /// Compute the circumcircle of the triangle defined by three points.
    pub fn circumcircle(&self, points: &[Point2D]) -> (Point2D, f64) {
        let a = &points[self.i];
        let b = &points[self.j];
        let c = &points[self.k];

        let d = 2.0 * (a.x * (b.y - c.y) + b.x * (c.y - a.y) + c.x * (a.y - b.y));
        if d.abs() < 1e-12 {
            // Degenerate
            let cx = (a.x + b.x + c.x) / 3.0;
            let cy = (a.y + b.y + c.y) / 3.0;
            return (Point2D::new(cx, cy), 0.0);
        }

        let ux = ((a.x * a.x + a.y * a.y) * (b.y - c.y)
            + (b.x * b.x + b.y * b.y) * (c.y - a.y)
            + (c.x * c.x + c.y * c.y) * (a.y - b.y))
            / d;
        let uy = ((a.x * a.x + a.y * a.y) * (c.x - b.x)
            + (b.x * b.x + b.y * b.y) * (a.x - c.x)
            + (c.x * c.x + c.y * c.y) * (b.x - a.x))
            / d;

        let center = Point2D::new(ux, uy);
        let radius = center.distance_to(a);
        (center, radius)
    }

    /// Area of the triangle.
    pub fn area(&self, points: &[Point2D]) -> f64 {
        let a = &points[self.i];
        let b = &points[self.j];
        let c = &points[self.k];
        ((b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y)).abs() / 2.0
    }

    /// Perimeter of the triangle.
    pub fn perimeter(&self, points: &[Point2D]) -> f64 {
        let a = &points[self.i];
        let b = &points[self.j];
        let c = &points[self.k];
        a.distance_to(b) + b.distance_to(c) + c.distance_to(a)
    }

    /// Check if a point is inside the circumcircle.
    pub fn in_circumcircle(&self, points: &[Point2D], p: &Point2D) -> bool {
        let (center, radius) = self.circumcircle(points);
        center.distance_to(p) < radius
    }
}

/// Delaunay triangulation result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DelaunayTriangulation {
    /// Input points.
    pub points: Vec<Point2D>,
    /// Triangles.
    pub triangles: Vec<Triangle>,
}

impl DelaunayTriangulation {
    /// Delaunay triangulation: a sweep triangulation of the convex hull, then
    /// edge flips until every edge is locally Delaunay. Points must be finite
    /// and distinct; at most 5000. Collinear input gives no triangles. The
    /// predicates use f64 with a relative tolerance, not exact arithmetic.
    pub fn from_points(points: Vec<Point2D>) -> Result<Self, GeomError> {
        if points.len() > 5000 {
            return err("at most 5000 points");
        }
        if points
            .iter()
            .any(|p| !(p.x.abs() <= 1e60 && p.y.abs() <= 1e60))
        {
            return err("points must be finite and at most 1e60 in size");
        }
        let mut order: Vec<usize> = (0..points.len()).collect();
        order.sort_by(|&a, &b| {
            (points[a].x.total_cmp(&points[b].x)).then(points[a].y.total_cmp(&points[b].y))
        });
        if order
            .windows(2)
            .any(|w| points[w[0]].x == points[w[1]].x && points[w[0]].y == points[w[1]].y)
        {
            return err("two points are at the same place");
        }
        let mut tris = sweep(&points, &order);
        flip_to_delaunay(&points, &mut tris)?;
        let triangles = tris
            .into_iter()
            .map(|[i, j, k]| Triangle { i, j, k })
            .collect();
        Ok(DelaunayTriangulation { points, triangles })
    }

    /// Total area of all triangles.
    pub fn total_area(&self) -> f64 {
        self.triangles.iter().map(|t| t.area(&self.points)).sum()
    }

    /// Mean triangle area.
    pub fn mean_triangle_area(&self) -> f64 {
        if self.triangles.is_empty() {
            return 0.0;
        }
        self.total_area() / self.triangles.len() as f64
    }

    /// Mean edge length.
    pub fn mean_edge_length(&self) -> f64 {
        let mut edges = std::collections::HashSet::new();
        let mut total = 0.0;
        let mut count = 0usize;

        for tri in &self.triangles {
            for (a, b) in [(tri.i, tri.j), (tri.j, tri.k), (tri.k, tri.i)] {
                let key = if a < b { (a, b) } else { (b, a) };
                if edges.insert(key) {
                    total += self.points[a].distance_to(&self.points[b]);
                    count += 1;
                }
            }
        }

        if count == 0 {
            0.0
        } else {
            total / count as f64
        }
    }

    /// Number of edges.
    pub fn num_edges(&self) -> usize {
        let mut edges = std::collections::HashSet::new();
        for tri in &self.triangles {
            for (a, b) in [(tri.i, tri.j), (tri.j, tri.k), (tri.k, tri.i)] {
                let key = if a < b { (a, b) } else { (b, a) };
                edges.insert(key);
            }
        }
        edges.len()
    }

    /// Check that no point lies inside the circumcircle of any triangle.
    pub fn is_delaunay(&self) -> bool {
        self.triangles.iter().all(|t| {
            let mut v = [t.i, t.j, t.k];
            if orient(&self.points, v[0], v[1], v[2]) < 0 {
                v.swap(1, 2);
            }
            (0..self.points.len()).all(|p| v.contains(&p) || !inside(&self.points, v, p))
        })
    }
}

/// +1 counter-clockwise, -1 clockwise, 0 collinear within rounding.
fn orient(p: &[Point2D], a: usize, b: usize, c: usize) -> i8 {
    let l = (p[b].x - p[a].x) * (p[c].y - p[a].y);
    let r = (p[b].y - p[a].y) * (p[c].x - p[a].x);
    if (l - r).abs() <= 1e-14 * (l.abs() + r.abs()) {
        0
    } else if l > r {
        1
    } else {
        -1
    }
}

/// Is `d` strictly inside the circle through the counter-clockwise triangle?
fn inside(p: &[Point2D], t: [usize; 3], d: usize) -> bool {
    let row = |i: usize| {
        let (x, y) = (p[i].x - p[d].x, p[i].y - p[d].y);
        (x, y, x * x + y * y)
    };
    let (a, b, c) = (row(t[0]), row(t[1]), row(t[2]));
    let terms = [
        a.2 * b.0 * c.1,
        -a.2 * c.0 * b.1,
        b.2 * c.0 * a.1,
        -b.2 * a.0 * c.1,
        c.2 * a.0 * b.1,
        -c.2 * b.0 * a.1,
    ];
    let det: f64 = terms.iter().sum();
    det > 1e-12 * terms.iter().map(|t| t.abs()).sum::<f64>()
}

/// Add points from left to right, joining each to the hull edges it can see.
fn sweep(p: &[Point2D], order: &[usize]) -> Vec<[usize; 3]> {
    let mut tris = Vec::new();
    let Some(k) = (2..order.len()).find(|&k| orient(p, order[0], order[1], order[k]) != 0) else {
        return tris;
    };
    let apex = order[k];
    let mut chain = order[..k].to_vec();
    if orient(p, chain[0], chain[1], apex) < 0 {
        chain.reverse();
    }
    for w in chain.windows(2) {
        tris.push([w[0], w[1], apex]);
    }
    // counter-clockwise hull
    let mut hull = chain;
    hull.push(apex);
    for &q in &order[k + 1..] {
        let n = hull.len();
        let sees: Vec<bool> = (0..n)
            .map(|i| orient(p, hull[i], hull[(i + 1) % n], q) < 0)
            .collect();
        // the visible edges are one run; find where it starts
        let Some(first) = (0..n).find(|&i| sees[i] && !sees[(i + n - 1) % n]) else {
            continue;
        };
        let len = (0..n).take_while(|&s| sees[(first + s) % n]).count();
        for s in 0..len {
            let (a, b) = (hull[(first + s) % n], hull[(first + s + 1) % n]);
            tris.push([b, a, q]);
        }
        let mut next = vec![q];
        next.extend((0..=n - len).map(|s| hull[(first + len + s) % n]));
        hull = next;
    }
    tris
}

fn flip_to_delaunay(p: &[Point2D], tris: &mut [[usize; 3]]) -> Result<(), GeomError> {
    for _pass in 0..4 * p.len() + 50 {
        // directed edge -> (triangle, opposite vertex)
        let mut edges = HashMap::new();
        for (t, v) in tris.iter().enumerate() {
            for e in 0..3 {
                edges.insert((v[e], v[(e + 1) % 3]), (t, v[(e + 2) % 3]));
            }
        }
        let mut touched = vec![false; tris.len()];
        let mut flipped = false;
        for t in 0..tris.len() {
            for e in 0..3 {
                if touched[t] {
                    break;
                }
                let v = tris[t];
                let (a, b, c) = (v[e], v[(e + 1) % 3], v[(e + 2) % 3]);
                let Some(&(u, d)) = edges.get(&(b, a)) else {
                    continue;
                };
                if !touched[u]
                    && inside(p, v, d)
                    && orient(p, a, d, c) > 0
                    && orient(p, d, b, c) > 0
                {
                    tris[t] = [a, d, c];
                    tris[u] = [d, b, c];
                    touched[t] = true;
                    touched[u] = true;
                    flipped = true;
                }
            }
        }
        if !flipped {
            return Ok(());
        }
    }
    err("edge flipping did not finish (points too close to degenerate)")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::poisson::{HomogeneousPoisson, Window};
    use rand::thread_rng;

    #[test]
    fn test_delaunay_from_grid() {
        let points = vec![
            Point2D::new(0.0, 0.0),
            Point2D::new(1.0, 0.0),
            Point2D::new(0.0, 1.0),
            Point2D::new(1.0, 1.0),
        ];
        let dt = DelaunayTriangulation::from_points(points).unwrap();
        // A quad should triangulate to exactly 2 triangles
        assert_eq!(dt.triangles.len(), 2);
    }

    #[test]
    fn test_delaunay_triangle_area() {
        let points = vec![
            Point2D::new(0.0, 0.0),
            Point2D::new(4.0, 0.0),
            Point2D::new(0.0, 3.0),
        ];
        let dt = DelaunayTriangulation::from_points(points).unwrap();
        assert_eq!(dt.triangles.len(), 1);
        let area = dt.triangles[0].area(&dt.points);
        assert!((area - 6.0).abs() < 1e-10, "Area was {area}");
    }

    #[test]
    fn test_delaunay_is_valid() {
        let w = Window::Rect {
            xmin: 0.0,
            xmax: 10.0,
            ymin: 0.0,
            ymax: 10.0,
        };
        let ppp = HomogeneousPoisson::new(0.3, w);
        let mut rng = thread_rng();
        let points = ppp.sample(&mut rng).unwrap();
        if points.len() < 3 {
            return;
        }
        let dt = DelaunayTriangulation::from_points(points).unwrap();
        assert!(dt.is_delaunay(), "Triangulation is not Delaunay valid");
    }

    #[test]
    fn test_delaunay_empty() {
        let dt = DelaunayTriangulation::from_points(vec![]).unwrap();
        assert!(dt.triangles.is_empty());
    }

    #[test]
    fn test_delaunay_two_points() {
        let points = vec![Point2D::new(0.0, 0.0), Point2D::new(1.0, 1.0)];
        let dt = DelaunayTriangulation::from_points(points).unwrap();
        assert!(dt.triangles.is_empty());
    }

    #[test]
    fn test_delaunay_from_poisson() {
        let w = Window::Rect {
            xmin: 0.0,
            xmax: 10.0,
            ymin: 0.0,
            ymax: 10.0,
        };
        let ppp = HomogeneousPoisson::new(0.5, w);
        let mut rng = thread_rng();
        let points = ppp.sample(&mut rng).unwrap();
        if points.len() < 3 {
            return;
        }
        let dt = DelaunayTriangulation::from_points(points).unwrap();
        // Euler formula: T ≤ 2n - 5 for convex hull
        let n = dt.points.len();
        assert!(dt.triangles.len() <= 2 * n - 2);
    }

    #[test]
    fn test_mean_edge_length_positive() {
        let w = Window::Rect {
            xmin: 0.0,
            xmax: 10.0,
            ymin: 0.0,
            ymax: 10.0,
        };
        let ppp = HomogeneousPoisson::new(1.0, w);
        let mut rng = thread_rng();
        let points = ppp.sample(&mut rng).unwrap();
        if points.len() < 3 {
            return;
        }
        let dt = DelaunayTriangulation::from_points(points).unwrap();
        if !dt.triangles.is_empty() {
            assert!(dt.mean_edge_length() > 0.0);
        }
    }

    #[test]
    fn test_circumcircle() {
        let points = vec![
            Point2D::new(0.0, 0.0),
            Point2D::new(2.0, 0.0),
            Point2D::new(1.0, 1.0),
        ];
        let dt = DelaunayTriangulation::from_points(points).unwrap();
        let (center, radius) = dt.triangles[0].circumcircle(&dt.points);
        assert!((center.x - 1.0).abs() < 1e-8, "cx={}", center.x);
        assert!(radius > 0.0);
    }

    #[test]
    fn test_triangle_perimeter() {
        let points = vec![
            Point2D::new(0.0, 0.0),
            Point2D::new(3.0, 0.0),
            Point2D::new(0.0, 4.0),
        ];
        let dt = DelaunayTriangulation::from_points(points).unwrap();
        let perim = dt.triangles[0].perimeter(&dt.points);
        assert!((perim - 12.0).abs() < 1e-10);
    }

    #[test]
    fn test_delaunay_serialization() {
        let points = vec![
            Point2D::new(0.0, 0.0),
            Point2D::new(1.0, 0.0),
            Point2D::new(0.0, 1.0),
        ];
        let dt = DelaunayTriangulation::from_points(points).unwrap();
        let json = serde_json::to_string(&dt).unwrap();
        let deserialized: DelaunayTriangulation = serde_json::from_str(&json).unwrap();
        assert_eq!(deserialized.triangles.len(), 1);
    }
}
