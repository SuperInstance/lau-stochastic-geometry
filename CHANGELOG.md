# Changelog

## 0.2.0

- Voronoi cells kept the other seed’s half-plane; they now hold the points nearest their own seed.
- Matern covariance used the wrong Bessel function for integer smoothness.
- Delaunay rebuilt (sweep plus edge flips): the old one lost triangles near the hull.
- Ripley K uses the translation edge correction; coverage uses E[R^2]; Euler number counts diagonal contact; confidence radius is the 2D Gaussian one; Poisson sampling and factorials are exact.
- Sampling, tessellation and analysis return `Result`; nothing panics on invalid input.
