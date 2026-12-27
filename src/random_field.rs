//! Gaussian random fields with Matérn covariance.

use crate::poisson::Window;
use crate::{err, GeomError};
use nalgebra::DMatrix;
use rand::Rng;
use rand_distr::Normal;
use serde::{Deserialize, Serialize};
use statrs::function::gamma::ln_gamma;

/// Parameters for the Matérn covariance kernel.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MaternParams {
    /// Variance (sill).
    pub sigma_sq: f64,
    /// Range parameter.
    pub range: f64,
    /// Smoothness parameter (ν).
    pub smoothness: f64,
}

impl MaternParams {
    pub fn new(sigma_sq: f64, range: f64, smoothness: f64) -> Self {
        Self {
            sigma_sq,
            range,
            smoothness,
        }
    }

    /// Matern covariance at distance `h`. NaN for invalid parameters, a
    /// negative distance, or a smoothness above 50.
    pub fn covariance(&self, h: f64) -> f64 {
        if !self.is_valid() || !(h >= 0.0) {
            return f64::NAN;
        }
        if h < 1e-12 {
            return self.sigma_sq;
        }
        let nu = self.smoothness;
        let z = (2.0 * nu).sqrt() * h / self.range;
        if !(z > 1e-150) {
            return self.sigma_sq;
        }
        let log_scale = (1.0 - nu) * std::f64::consts::LN_2 - ln_gamma(nu) + nu * z.ln();
        // K_nu(z) = integral over t >= 0 of exp(-z cosh t) cosh(nu t), by the
        // trapezoidal rule, added up after scaling so that nothing overflows
        let step = 0.02;
        let mut sum = 0.0;
        for i in 0..40_000 {
            let t = f64::from(i) * step;
            let log_cosh = nu * t + (-2.0 * nu * t).exp().ln_1p() - std::f64::consts::LN_2;
            let exponent = log_scale + log_cosh - z * t.cosh();
            let weight = if i == 0 { 0.5 } else { 1.0 };
            sum += weight * exponent.exp();
            if z * t.sinh() > nu && exponent < -60.0 {
                break;
            }
        }
        self.sigma_sq * (sum * step).min(1.0)
    }

    fn is_valid(&self) -> bool {
        [self.sigma_sq, self.range, self.smoothness]
            .iter()
            .all(|v| *v > 0.0 && v.is_finite())
            && self.smoothness <= 50.0
    }

    /// Special case: exponential covariance (ν = 0.5).
    pub fn exponential_covariance(sigma_sq: f64, range: f64, h: f64) -> f64 {
        sigma_sq * (-h / range).exp()
    }

    /// Special case: squared exponential / Gaussian covariance (ν → ∞).
    pub fn squared_exponential_covariance(sigma_sq: f64, range: f64, h: f64) -> f64 {
        sigma_sq * (-(h * h) / (2.0 * range * range)).exp()
    }
}

/// Gaussian random field simulator.
#[derive(Debug, Clone)]
pub struct GaussianRandomField {
    /// Matérn covariance parameters.
    pub params: MaternParams,
    /// Grid resolution.
    pub grid_res: usize,
}

impl GaussianRandomField {
    pub fn new(params: MaternParams, grid_res: usize) -> Self {
        Self { params, grid_res }
    }

    /// Sample a field on a grid of at most 64 by 64 cells.
    pub fn sample<R: Rng + ?Sized>(
        &self,
        window: &Window,
        rng: &mut R,
    ) -> Result<DMatrix<f64>, GeomError> {
        if !self.params.is_valid() {
            return err("Matern parameters must be positive, smoothness at most 50");
        }
        let cov = |h| self.params.covariance(h);
        gaussian_grid(&cov, self.params.sigma_sq, window, self.grid_res, rng)
    }

    /// Sample with the exponential covariance.
    pub fn sample_exponential<R: Rng + ?Sized>(
        sigma_sq: f64,
        range: f64,
        window: &Window,
        grid_res: usize,
        rng: &mut R,
    ) -> Result<DMatrix<f64>, GeomError> {
        if !(sigma_sq > 0.0 && sigma_sq.is_finite() && range > 0.0) {
            return err("sigma_sq and range must be positive");
        }
        let cov = |h| MaternParams::exponential_covariance(sigma_sq, range, h);
        gaussian_grid(&cov, sigma_sq, window, grid_res, rng)
    }

    /// Compute the field variance empirically.
    pub fn field_variance(field: &DMatrix<f64>) -> f64 {
        let mean = field.iter().sum::<f64>() / (field.nrows() * field.ncols()) as f64;
        let var = field.iter().map(|v| (v - mean).powi(2)).sum::<f64>()
            / (field.nrows() * field.ncols()) as f64;
        var
    }

    /// Compute the field mean.
    pub fn field_mean(field: &DMatrix<f64>) -> f64 {
        field.iter().sum::<f64>() / (field.nrows() * field.ncols()) as f64
    }

    /// Threshold the field to create a binary excursion set.
    pub fn excursion_set(field: &DMatrix<f64>, threshold: f64) -> DMatrix<bool> {
        field.map(|v| v > threshold)
    }
}

/// A zero-mean Gaussian vector with the given covariance on grid cell centres.
fn gaussian_grid<R: Rng + ?Sized>(
    covariance: &dyn Fn(f64) -> f64,
    variance: f64,
    window: &Window,
    n: usize,
    rng: &mut R,
) -> Result<DMatrix<f64>, GeomError> {
    window.validate()?;
    if !(1..=64).contains(&n) {
        return err("grid_res must be 1 to 64");
    }
    let dx = window.width() / n as f64;
    let dy = window.height() / n as f64;
    let at = |k: usize| (((k / n) as f64) * dx, ((k % n) as f64) * dy);
    let cov = DMatrix::from_fn(n * n, n * n, |i, j| {
        let (a, b) = (at(i), at(j));
        covariance((a.0 - b.0).hypot(a.1 - b.1))
    });
    // a tiny diagonal term only if rounding makes the matrix indefinite
    let chol = [0.0, 1e-10, 1e-8, 1e-6]
        .iter()
        .find_map(|jitter| {
            let mut m = cov.clone();
            for i in 0..n * n {
                m[(i, i)] += jitter * variance;
            }
            m.cholesky()
        })
        .ok_or_else(|| GeomError("covariance matrix is not positive definite".into()))?;
    let normal = Normal::new(0.0, 1.0).map_err(|e| GeomError(e.to_string()))?;
    let z = nalgebra::DVector::from_fn(n * n, |_, _| rng.sample(normal));
    let field = chol.l() * z;
    Ok(DMatrix::from_fn(n, n, |i, j| field[i * n + j]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::thread_rng;

    fn rect_window() -> Window {
        Window::Rect {
            xmin: 0.0,
            xmax: 1.0,
            ymin: 0.0,
            ymax: 1.0,
        }
    }

    #[test]
    fn test_matern_covariance_at_zero() {
        let params = MaternParams::new(1.0, 0.5, 1.0);
        let cov = params.covariance(0.0);
        assert!((cov - 1.0).abs() < 1e-6, "C(0) = {cov}, expected 1.0");
    }

    #[test]
    fn test_matern_covariance_decreases() {
        let params = MaternParams::new(1.0, 0.5, 0.5);
        let c1 = params.covariance(0.1);
        let c2 = params.covariance(1.0);
        assert!(c1 > c2, "C(0.1)={c1} should be > C(1.0)={c2}");
    }

    #[test]
    fn test_matern_covariance_positive() {
        let params = MaternParams::new(2.0, 0.5, 1.5);
        for h in [0.0, 0.1, 0.5, 1.0, 2.0, 5.0] {
            assert!(
                params.covariance(h) >= 0.0,
                "C({h}) = {}",
                params.covariance(h)
            );
        }
    }

    #[test]
    fn test_exponential_covariance() {
        let c = MaternParams::exponential_covariance(1.0, 1.0, 0.0);
        assert!((c - 1.0).abs() < 1e-10);
        let c = MaternParams::exponential_covariance(1.0, 1.0, 1.0);
        assert!((c - (-1.0f64).exp()).abs() < 1e-10);
    }

    #[test]
    fn test_squared_exponential_covariance() {
        let c = MaternParams::squared_exponential_covariance(1.0, 1.0, 0.0);
        assert!((c - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_grf_sample_shape() {
        let params = MaternParams::new(1.0, 0.5, 0.5);
        let grf = GaussianRandomField::new(params, 5);
        let mut rng = thread_rng();
        let field = grf.sample(&rect_window(), &mut rng).unwrap();
        assert_eq!(field.nrows(), 5);
        assert_eq!(field.ncols(), 5);
    }

    #[test]
    fn test_grf_sample_variance() {
        let sigma_sq = 1.0;
        let params = MaternParams::new(sigma_sq, 0.3, 0.5);
        let grf = GaussianRandomField::new(params, 8);
        let mut rng = thread_rng();

        let mut variances = Vec::new();
        for _ in 0..10 {
            let field = grf.sample(&rect_window(), &mut rng).unwrap();
            variances.push(GaussianRandomField::field_variance(&field));
        }

        let mean_var: f64 = variances.iter().sum::<f64>() / variances.len() as f64;
        // Variance should be in reasonable range (within 5x of sigma_sq)
        assert!(
            mean_var > 0.01 && mean_var < 10.0 * sigma_sq,
            "Mean variance = {mean_var}"
        );
    }

    #[test]
    fn test_grf_field_mean_near_zero() {
        let params = MaternParams::new(1.0, 0.3, 0.5);
        let grf = GaussianRandomField::new(params, 10);
        let mut rng = thread_rng();

        let mut means = Vec::new();
        for _ in 0..20 {
            let field = grf.sample(&rect_window(), &mut rng).unwrap();
            means.push(GaussianRandomField::field_mean(&field));
        }

        let overall_mean: f64 = means.iter().sum::<f64>() / means.len() as f64;
        assert!(overall_mean.abs() < 2.0, "Overall mean = {overall_mean}");
    }

    #[test]
    fn test_excursion_set() {
        let field = DMatrix::from_row_slice(2, 2, &[0.5, -0.5, 1.5, -1.0]);
        let exc = GaussianRandomField::excursion_set(&field, 0.0);
        assert!(exc[(0, 0)]);
        assert!(!exc[(0, 1)]);
        assert!(exc[(1, 0)]);
        assert!(!exc[(1, 1)]);
    }

    #[test]
    fn test_gamma_function() {
        // Γ(1) = 1
        use statrs::function::gamma::gamma;
        assert!((gamma(1.0) - 1.0).abs() < 1e-6);
        // Γ(2) = 1
        assert!((gamma(2.0) - 1.0).abs() < 1e-6);
        // Γ(3) = 2
        assert!((gamma(3.0) - 2.0).abs() < 1e-5);
        // Γ(0.5) = √π
        assert!((gamma(0.5) - std::f64::consts::PI.sqrt()).abs() < 1e-5);
    }

    #[test]
    fn test_sample_exponential() {
        let mut rng = thread_rng();
        let field =
            GaussianRandomField::sample_exponential(1.0, 0.5, &rect_window(), 5, &mut rng).unwrap();
        assert_eq!(field.nrows(), 5);
        assert_eq!(field.ncols(), 5);
    }
}
