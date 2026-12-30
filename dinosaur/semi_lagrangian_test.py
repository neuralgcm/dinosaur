# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for dinosaur.semi_lagrangian."""


import dataclasses
import functools

from absl.testing import absltest
from absl.testing import parameterized
from dinosaur import coordinate_systems
from dinosaur import lagrange_interpolation
from dinosaur import primitive_equations
from dinosaur import semi_lagrangian
from dinosaur import semi_lagrangian_gather
from dinosaur import sigma_coordinates
from dinosaur import spherical_harmonic
import jax
import jax.numpy as jnp
import numpy as np


jax.config.parse_flags_with_absl()


class _PaddedSphericalHarmonics(spherical_harmonic.FastSphericalHarmonics):
  """Pads the nodal shape to a multiple of 8, also without sharding."""

  @functools.cached_property
  def nodal_shape(self):
    return tuple(-(-n // 8) * 8 for n in self.nodal_limits)


class GeometryTest(parameterized.TestCase):

  def test_cartesian_round_trip(self):
    rng = np.random.RandomState(0)
    lon = rng.uniform(0, 2 * np.pi, size=100)
    sin_lat = np.sin(rng.uniform(-np.pi / 2, np.pi / 2, size=100))
    r = semi_lagrangian.lon_lat_to_cartesian(lon, sin_lat)
    np.testing.assert_allclose(
        np.linalg.norm(r, axis=0), np.ones(100), atol=1e-6
    )
    lon2, sin_lat2 = semi_lagrangian.cartesian_to_lon_sin_lat(r)
    np.testing.assert_allclose(sin_lat2, sin_lat, atol=1e-6)
    lon_error = np.abs(np.asarray(lon2) - lon)
    lon_error = np.minimum(lon_error, 2 * np.pi - lon_error)
    np.testing.assert_allclose(lon_error, np.zeros(100), atol=1e-5)

  def test_wind_round_trip(self):
    rng = np.random.RandomState(1)
    lon = rng.uniform(0, 2 * np.pi, size=50)
    sin_lat = np.sin(rng.uniform(-1.5, 1.5, size=50))
    u = rng.normal(size=50)
    v = rng.normal(size=50)
    w = semi_lagrangian.cartesian_wind(u, v, lon, sin_lat)
    # the Cartesian wind is tangent: w · r = 0.
    r = semi_lagrangian.lon_lat_to_cartesian(lon, sin_lat)
    np.testing.assert_allclose((w * r).sum(0), np.zeros(50), atol=1e-6)
    u2, v2 = semi_lagrangian.tangent_wind(w, lon, sin_lat)
    np.testing.assert_allclose(u2, u, atol=1e-6)
    np.testing.assert_allclose(v2, v, atol=1e-6)

  def test_parallel_transport_is_identity_for_same_point(self):
    rng = np.random.RandomState(2)
    lon = rng.uniform(0, 2 * np.pi, size=20)
    sin_lat = np.sin(rng.uniform(-1.5, 1.5, size=20))
    r = semi_lagrangian.lon_lat_to_cartesian(lon, sin_lat)
    w = semi_lagrangian.cartesian_wind(
        rng.normal(size=20), rng.normal(size=20), lon, sin_lat
    )
    np.testing.assert_allclose(
        semi_lagrangian.parallel_transport(w, r, r), w, atol=1e-6
    )

  def test_parallel_transport_properties(self):
    rng = np.random.RandomState(3)
    n = 50
    lon_a = rng.uniform(0, 2 * np.pi, size=n)
    sin_lat_a = np.sin(rng.uniform(-1.5, 1.5, size=n))
    lon_b = lon_a + rng.uniform(-0.3, 0.3, size=n)
    sin_lat_b = np.sin(np.arcsin(sin_lat_a) + rng.uniform(-0.2, 0.2, size=n))
    r_a = semi_lagrangian.lon_lat_to_cartesian(lon_a, sin_lat_a)
    r_b = semi_lagrangian.lon_lat_to_cartesian(lon_b, sin_lat_b)
    w = semi_lagrangian.cartesian_wind(
        rng.normal(size=n), rng.normal(size=n), lon_a, sin_lat_a
    )
    w_b = semi_lagrangian.parallel_transport(w, r_a, r_b)
    with self.subTest('preserves norm'):
      np.testing.assert_allclose(
          np.linalg.norm(w_b, axis=0), np.linalg.norm(w, axis=0), atol=1e-5
      )
    with self.subTest('tangent at target'):
      np.testing.assert_allclose((w_b * r_b).sum(0), np.zeros(n), atol=1e-5)
    with self.subTest('maps source to target'):
      np.testing.assert_allclose(
          semi_lagrangian.parallel_transport(np.asarray(r_a), r_a, r_b),
          r_b,
          atol=1e-5,
      )

  def test_parallel_transport_along_equator(self):
    # Transport from (lon=0) to (lon=π/2) along the equator: the north vector
    # is unchanged and the east vector remains east.
    r_a = np.array([1.0, 0.0, 0.0])[:, np.newaxis]
    r_b = np.array([0.0, 1.0, 0.0])[:, np.newaxis]
    north = np.array([0.0, 0.0, 1.0])[:, np.newaxis]
    east_a = np.array([0.0, 1.0, 0.0])[:, np.newaxis]
    east_b = np.array([-1.0, 0.0, 0.0])[:, np.newaxis]
    np.testing.assert_allclose(
        semi_lagrangian.parallel_transport(north, r_a, r_b), north, atol=1e-6
    )
    np.testing.assert_allclose(
        semi_lagrangian.parallel_transport(east_a, r_a, r_b), east_b, atol=1e-6
    )


class InterpolatorTest(parameterized.TestCase):
  # method='gather' takes any number of points; the default on TPU doesn't.

  @parameterized.parameters(
      dict(order='linear', limiter=None),
      dict(order='linear', limiter='quasi_monotone'),
      dict(order='cubic', limiter=None),
      dict(order='cubic', limiter='quasi_monotone'),
  )
  def test_exact_for_constants(self, order, limiter):
    grid = spherical_harmonic.Grid.T21()
    interpolator = semi_lagrangian.GridInterpolator(
        grid, order, limiter, method='gather'
    )
    field = 2.5 * jnp.ones(grid.nodal_shape)
    rng = np.random.RandomState(0)
    lon = rng.uniform(0, 2 * np.pi, size=200)
    sin_lat = np.sin(rng.uniform(-np.pi / 2, np.pi / 2, size=200))
    values = interpolator(field, jnp.asarray(lon), jnp.asarray(sin_lat))
    np.testing.assert_allclose(values, 2.5 * np.ones(200), rtol=1e-6)

  @parameterized.parameters(
      dict(order='linear', degree=1),
      dict(order='cubic', degree=3),
  )
  def test_exact_for_polynomials(self, order, degree):
    """Interpolation reproduces polynomials in (lon, lat) up to stencil order."""
    grid = spherical_harmonic.Grid.T21()
    lon_mesh, sin_lat_mesh = grid.nodal_mesh
    phi_mesh = np.arcsin(sin_lat_mesh)

    def poly(lon, phi):
      return sum(
          (0.3 + 0.1 * k) * lon**k + (0.5 - 0.2 * k) * phi**k
          for k in range(degree + 1)
      ) + lon**degree * phi**degree * 0.05

    field = jnp.asarray(poly(lon_mesh, phi_mesh))
    interpolator = semi_lagrangian.GridInterpolator(
        grid, order, method='gather'
    )
    # Interior points, away from the longitude wrap (where the unwrapped
    # coordinate makes lon**k non-periodic) and away from the pole halo.
    rng = np.random.RandomState(1)
    lon = rng.uniform(1.0, 5.0, size=300)
    phi = rng.uniform(-1.2, 1.2, size=300)
    values = interpolator(field, jnp.asarray(lon), jnp.asarray(np.sin(phi)))
    np.testing.assert_allclose(values, poly(lon, phi), rtol=2e-5, atol=2e-5)

  def test_longitude_wrap_periodicity(self):
    grid = spherical_harmonic.Grid.T21()
    lon_mesh, sin_lat_mesh = grid.nodal_mesh
    field = jnp.asarray(np.sin(2 * lon_mesh) * (1 - sin_lat_mesh**2))
    interpolator = semi_lagrangian.GridInterpolator(
        grid, order='cubic', method='gather'
    )
    rng = np.random.RandomState(2)
    # points straddling the wrap at lon = 0 == 2π.
    lon = rng.uniform(-0.2, 0.2, size=100)
    sin_lat = np.sin(rng.uniform(-1.0, 1.0, size=100))
    values = interpolator(field, jnp.asarray(lon), jnp.asarray(sin_lat))
    values_shifted = interpolator(
        field, jnp.asarray(lon + 2 * np.pi), jnp.asarray(sin_lat)
    )
    with self.subTest('periodic'):
      # not bit-identical: weights are computed with unwrapped coordinates,
      # so adding 2π perturbs them at float32 rounding level.
      np.testing.assert_allclose(values, values_shifted, atol=1e-5)
    with self.subTest('accurate across the wrap'):
      expected = np.sin(2 * lon) * (1 - sin_lat**2)
      np.testing.assert_allclose(values, expected, atol=1e-4)

  def test_cross_pole_interpolation(self):
    """Interpolation beyond the last ring uses correct cross-pole halos."""
    grid = spherical_harmonic.Grid.T42()
    lon_mesh, sin_lat_mesh = grid.nodal_mesh

    def smooth(r):
      # low-degree polynomial in Cartesian coordinates = band-limited field.
      return 1.0 + r[0] + 2.0 * r[1] * r[2] + r[2] ** 2 - 0.5 * r[0] * r[1]

    field = jnp.asarray(
        smooth(np.stack(semi_lagrangian.lon_lat_to_cartesian(
            lon_mesh, sin_lat_mesh)))
    )
    interpolator = semi_lagrangian.GridInterpolator(
        grid, order='cubic', method='gather'
    )
    rng = np.random.RandomState(3)
    # Points at and around both poles, poleward of the last grid ring.
    max_phi = np.arcsin(grid.nodal_axes[1]).max()
    phi = np.concatenate([
        rng.uniform(max_phi, np.pi / 2, size=100),
        rng.uniform(-np.pi / 2, -max_phi, size=100),
        [np.pi / 2, -np.pi / 2],
    ])
    lon = rng.uniform(0, 2 * np.pi, size=phi.size)
    expected = smooth(
        np.stack(semi_lagrangian.lon_lat_to_cartesian(lon, np.sin(phi)))
    )
    values = interpolator(field, jnp.asarray(lon), jnp.asarray(np.sin(phi)))
    np.testing.assert_allclose(values, expected, atol=1e-4)

  def test_batched_interpolation(self):
    grid = spherical_harmonic.Grid.T21()
    rng = np.random.RandomState(4)
    fields = jnp.asarray(rng.normal(size=(3,) + grid.nodal_shape))
    lon = rng.uniform(0, 2 * np.pi, size=(3, 10))
    sin_lat = np.sin(rng.uniform(-1.4, 1.4, size=(3, 10)))
    interpolator = semi_lagrangian.GridInterpolator(
        grid, order='cubic', method='gather'
    )
    batched = interpolator(fields, jnp.asarray(lon), jnp.asarray(sin_lat))
    for k in range(3):
      single = interpolator(
          fields[k], jnp.asarray(lon[k]), jnp.asarray(sin_lat[k])
      )
      np.testing.assert_allclose(batched[k], single, atol=1e-6)

  def test_unknown_limiter_is_rejected(self):
    grid = spherical_harmonic.Grid.T21()
    with self.assertRaisesRegex(ValueError, 'unknown interpolation limiter'):
      semi_lagrangian.GridInterpolator(grid, 'cubic', limiter='bogus')
    with self.assertRaisesRegex(ValueError, 'unknown interpolation limiter'):
      semi_lagrangian.interpolate_3d(
          jnp.zeros((2,) + grid.nodal_shape),
          grid,
          jnp.zeros((3,)),
          jnp.zeros((3,)),
          jnp.zeros((3,)),
          sigma_nodes=np.array([0.25, 0.75]),
          limiter='bogus',
      )

  def test_grids_with_pole_nodes_are_rejected(self):
    grid = spherical_harmonic.Grid(
        longitude_wavenumbers=22,
        total_wavenumbers=23,
        longitude_nodes=64,
        latitude_nodes=33,
        latitude_spacing='equiangular_with_poles',
    )
    interpolator = semi_lagrangian.GridInterpolator(grid, method='gather')
    field = jnp.zeros(grid.nodal_shape)
    points = jnp.zeros((4,))
    with self.assertRaisesRegex(ValueError, 'nodes at the poles'):
      interpolator(field, points, points)

  def test_batched_interpolation_shape_mismatch_raises(self):
    grid = spherical_harmonic.Grid.T21()
    fields = jnp.zeros((3,) + grid.nodal_shape)
    points = jnp.zeros((2, 10))
    interpolator = semi_lagrangian.GridInterpolator(grid)
    with self.assertRaisesRegex(ValueError, 'batched interpolation'):
      interpolator(fields, points, points)

  def test_monotone_limiter(self):
    """Cubic interpolation overshoots on sharp fields; the limiter does not."""
    grid = spherical_harmonic.Grid.T21()
    _, sin_lat_mesh = grid.nodal_mesh
    field = jnp.asarray((sin_lat_mesh > 0).astype(np.float64))  # 0/1 step
    rng = np.random.RandomState(5)
    lon = jnp.asarray(rng.uniform(0, 2 * np.pi, size=1000))
    sin_lat = jnp.asarray(np.sin(rng.uniform(-0.3, 0.3, size=1000)))
    unlimited = semi_lagrangian.GridInterpolator(
        grid, 'cubic', method='gather'
    )(field, lon, sin_lat)
    limited = semi_lagrangian.GridInterpolator(
        grid, 'cubic', 'quasi_monotone', method='gather'
    )(field, lon, sin_lat)
    with self.subTest('cubic overshoots without limiter'):
      self.assertLess(np.min(np.asarray(unlimited)), -1e-3)
      self.assertGreater(np.max(np.asarray(unlimited)), 1 + 1e-3)
    with self.subTest('limiter prevents new extrema'):
      self.assertGreaterEqual(np.min(np.asarray(limited)), 0.0)
      self.assertLessEqual(np.max(np.asarray(limited)), 1.0)

  def test_interpolate_3d_linear_in_sigma(self):
    grid = spherical_harmonic.Grid.T21()
    vertical = sigma_coordinates.SigmaCoordinates.equidistant(8)
    centers = vertical.centers
    lon_mesh, sin_lat_mesh = grid.nodal_mesh
    horizontal = 1 + 0.3 * np.asarray(sin_lat_mesh)

    field = jnp.asarray(
        (2.0 + 3.0 * centers)[:, np.newaxis, np.newaxis] * horizontal
    )
    rng = np.random.RandomState(6)
    shape = (8, 12)
    lon = jnp.asarray(rng.uniform(0, 2 * np.pi, size=shape))
    sin_lat = jnp.asarray(np.sin(rng.uniform(-1.4, 1.4, size=shape)))
    # includes out-of-range sigma to exercise constant extrapolation.
    sigma = jnp.asarray(rng.uniform(-0.2, 1.2, size=shape))
    values = semi_lagrangian.interpolate_3d(
        field, grid, lon, sin_lat, sigma, sigma_nodes=centers, order='linear',
        method='gather',
    )
    sigma_clipped = np.clip(sigma, centers[0], centers[-1])
    horizontal_at_points = 1 + 0.3 * np.asarray(sin_lat)
    expected = (2.0 + 3.0 * sigma_clipped) * horizontal_at_points
    # bilinear horizontal interpolation of a linear-in-sin_lat field is not
    # exact in phi, so allow a modest tolerance.
    np.testing.assert_allclose(values, expected, rtol=1e-3)

  def test_interpolate_3d_cubic_in_sigma(self):
    """Cubic vertical interpolation is exact for cubics away from boundaries.

    The horizontal profile is constant so all error is vertical; sigma
    points are restricted to interior cells (the first and last cells
    degrade to linear by design, tested separately).
    """
    grid = spherical_harmonic.Grid.T21()
    centers = sigma_coordinates.SigmaCoordinates.equidistant(10).centers

    def profile(sigma):
      return 1.0 + sigma - 2.0 * sigma**2 + 3.0 * sigma**3

    field = jnp.asarray(
        np.broadcast_to(
            profile(centers)[:, np.newaxis, np.newaxis],
            (10,) + grid.nodal_shape,
        )
    )
    rng = np.random.RandomState(8)
    shape = (6, 20)
    lon = jnp.asarray(rng.uniform(0, 2 * np.pi, size=shape))
    sin_lat = jnp.asarray(np.sin(rng.uniform(-1.4, 1.4, size=shape)))
    # interior cells only: [centers[1], centers[-2]]
    sigma = jnp.asarray(rng.uniform(centers[1], centers[-2], size=shape))
    kwargs = dict(sigma_nodes=centers, order='cubic', method='gather')
    cubic = semi_lagrangian.interpolate_3d(
        field, grid, lon, sin_lat, sigma, vertical_order='cubic', **kwargs
    )
    np.testing.assert_allclose(cubic, profile(np.asarray(sigma)), rtol=1e-5)
    linear = semi_lagrangian.interpolate_3d(
        field, grid, lon, sin_lat, sigma, vertical_order='linear', **kwargs
    )
    linear_error = np.abs(np.asarray(linear) - profile(np.asarray(sigma)))
    cubic_error = np.abs(np.asarray(cubic) - profile(np.asarray(sigma)))
    self.assertLess(cubic_error.max(), 0.05 * linear_error.max())

  def test_interpolate_3d_cubic_degrades_to_linear_at_boundaries(self):
    """Within the first and last cells, cubic vertical equals linear."""
    grid = spherical_harmonic.Grid.T21()
    centers = sigma_coordinates.SigmaCoordinates.equidistant(6).centers
    rng = np.random.RandomState(9)
    field = jnp.asarray(rng.normal(size=(6,) + grid.nodal_shape))
    shape = (40,)
    lon = jnp.asarray(rng.uniform(0, 2 * np.pi, size=shape))
    sin_lat = jnp.asarray(np.sin(rng.uniform(-1.4, 1.4, size=shape)))
    # points in the first and last cells, plus out-of-range extrapolation.
    sigma = jnp.asarray(
        np.concatenate([
            rng.uniform(-0.1, centers[1], size=20),
            rng.uniform(centers[-2], 1.1, size=20),
        ])
    )
    results = {}
    for vertical_order in ('linear', 'cubic'):
      results[vertical_order] = semi_lagrangian.interpolate_3d(
          field, grid, lon, sin_lat, sigma,
          sigma_nodes=centers, order='cubic', vertical_order=vertical_order,
          method='gather',
      )
    # The two orders sum the same terms through differently structured
    # programs, so in float32 they agree to rounding of the O(1) stencil
    # values, not bit for bit.
    np.testing.assert_allclose(
        results['cubic'], results['linear'], rtol=1e-5, atol=1e-5
    )

  def test_interpolate_3d_cubic_requires_four_levels(self):
    grid = spherical_harmonic.Grid.T21()
    with self.assertRaisesRegex(ValueError, 'at least 4 levels'):
      semi_lagrangian.interpolate_3d(
          jnp.zeros((3,) + grid.nodal_shape),
          grid,
          jnp.zeros(()),
          jnp.zeros(()),
          jnp.zeros(()),
          sigma_nodes=np.array([0.2, 0.5, 0.8]),
          vertical_order='cubic',
      )

  @parameterized.parameters(
      dict(vertical_order='linear'), dict(vertical_order='cubic')
  )
  def test_interpolate_3d_monotone(self, vertical_order):
    grid = spherical_harmonic.Grid.T21()
    vertical = sigma_coordinates.SigmaCoordinates.equidistant(6)
    rng = np.random.RandomState(7)
    field = jnp.asarray(
        np.maximum(rng.normal(size=(6,) + grid.nodal_shape), 0.0)
    )
    shape = (6, 20)
    lon = jnp.asarray(rng.uniform(0, 2 * np.pi, size=shape))
    sin_lat = jnp.asarray(np.sin(rng.uniform(-1.5, 1.5, size=shape)))
    sigma = jnp.asarray(rng.uniform(0, 1, size=shape))
    values = semi_lagrangian.interpolate_3d(
        field,
        grid,
        lon,
        sin_lat,
        sigma,
        sigma_nodes=vertical.centers,
        method='gather',
        order='cubic',
        limiter='quasi_monotone',
        vertical_order=vertical_order,
    )
    self.assertGreaterEqual(np.min(np.asarray(values)), 0.0)


class BermejoCondeCorrectionTest(parameterized.TestCase):

  @parameterized.parameters(-1.0, 1.0)
  def test_removes_excess_within_bounds(self, sign):
    high = np.array([1.0, 2.0, 3.0, 4.0], np.float32)
    low = np.array([1.0, 1.5, 3.5, 4.0], np.float32)
    mass = np.array([1.0, 2.0, 4.0, 8.0], np.float32)
    correct = lambda excess: semi_lagrangian.bermejo_conde_correction(
        high, low, sign * excess, mass
    )
    with self.subTest('small excess'):
      correction = correct(0.5)
      np.testing.assert_allclose(np.sum(correction * mass), -sign * 0.5)
      # Only one of the values is on the side that allows a correction.
      changed = np.arange(4) == (1 if sign > 0 else 2)
      np.testing.assert_array_equal(correction != 0, changed)
    with self.subTest('large excess'):
      corrected = high + correct(100.0)
      self.assertTrue(np.all(corrected >= np.minimum(high, low)))
      self.assertTrue(np.all(corrected <= np.maximum(high, low)))

  @parameterized.parameters(0.0, 1e-25)
  def test_gradients_of_small_or_equal_fields(self, scale):
    high = scale * jnp.array([1.0, 2.0], jnp.float32)
    low = scale * jnp.array([1.0, 1.5], jnp.float32)
    mass = jnp.ones(2, jnp.float32)

    def loss(high, low):
      excess = 0.5 * jnp.sum((high - low) * mass)
      return jnp.sum(
          semi_lagrangian.bermejo_conde_correction(high, low, excess, mass)
      )

    gradients = jax.grad(loss, argnums=(0, 1))(high, low)
    self.assertTrue(np.all(np.isfinite(gradients)))


class MonotoneWindTransportTest(parameterized.TestCase):

  def _solid_body(self, grid):
    lon_mesh, sin_lat_mesh = grid.nodal_mesh
    cos_lat = np.sqrt(1 - sin_lat_mesh**2)
    u = jnp.asarray(np.broadcast_to(cos_lat, grid.nodal_shape))
    v = jnp.zeros(grid.nodal_shape)
    return u, v

  def test_limiter_is_inert_for_smooth_winds(self):
    """Solid-body winds are within every bracketing cell's range."""
    grid = spherical_harmonic.Grid.T21()
    u, v = self._solid_body(grid)
    departure = semi_lagrangian.horizontal_departure_points(
        u, v, grid, dt=0.1
    )
    results = {}
    for limiter in (None, 'quasi_monotone'):
      interpolator = semi_lagrangian.GridInterpolator(grid, 'cubic', limiter)
      results[limiter] = semi_lagrangian.transport_wind_2d(
          u, v, departure, interpolator
      )
    for a, b in zip(results[None], results['quasi_monotone']):
      np.testing.assert_allclose(a, b, atol=1e-6)

  def test_limiter_acts_on_rough_winds(self):
    """A grid-scale wind field engages the clip (results differ)."""
    grid = spherical_harmonic.Grid.T21()
    u_smooth, v_smooth = self._solid_body(grid)
    rng = np.random.RandomState(0)
    u = u_smooth + 0.3 * jnp.asarray(
        rng.standard_normal(grid.nodal_shape)
    )
    v = v_smooth + 0.3 * jnp.asarray(
        rng.standard_normal(grid.nodal_shape)
    )
    departure = semi_lagrangian.horizontal_departure_points(
        u_smooth, v_smooth, grid, dt=0.3
    )
    unlimited = semi_lagrangian.transport_wind_2d(
        u, v, departure, semi_lagrangian.GridInterpolator(grid, 'cubic')
    )
    limited = semi_lagrangian.transport_wind_2d(
        u,
        v,
        departure,
        semi_lagrangian.GridInterpolator(grid, 'cubic', 'quasi_monotone'),
    )
    difference = max(
        float(np.abs(np.asarray(a) - np.asarray(b)).max())
        for a, b in zip(unlimited, limited)
    )
    self.assertGreater(difference, 1e-4)


class DifferentiabilityTest(parameterized.TestCase):

  def test_gradients_through_transport(self):
    grid = spherical_harmonic.Grid.T21()
    coords = coordinate_systems.CoordinateSystem(
        grid, sigma_coordinates.SigmaCoordinates.equidistant(4)
    )
    layers = coords.vertical.layers
    rng = np.random.RandomState(0)
    u = jnp.asarray(0.1 * rng.normal(size=(layers,) + grid.nodal_shape))
    v = jnp.asarray(0.1 * rng.normal(size=(layers,) + grid.nodal_shape))
    sigma_dot = jnp.asarray(
        0.01 * rng.normal(size=(layers + 1,) + grid.nodal_shape)
    )
    field = jnp.asarray(rng.normal(size=(layers,) + grid.nodal_shape))
    interpolator = semi_lagrangian.GridInterpolator(grid, order='cubic')

    @jax.jit
    def loss(u, v, sigma_dot, field):
      departure = semi_lagrangian.departure_points_3d(
          u, v, sigma_dot, coords, dt=0.3
      )
      out = semi_lagrangian.transport_scalar(
          field, departure, coords.vertical, interpolator
      )
      return jnp.sum(out**2)

    grads = jax.grad(loss, argnums=(0, 1, 2, 3))(u, v, sigma_dot, field)
    for grad in grads:
      self.assertTrue(np.all(np.isfinite(np.asarray(grad))))
    # gradients w.r.t. winds flow through the departure points.
    self.assertGreater(np.abs(np.asarray(grads[0])).max(), 0.0)
    self.assertGreater(np.abs(np.asarray(grads[3])).max(), 0.0)

  def test_gradients_finite_for_interpolation_at_the_pole(self):
    """Interpolating exactly at a pole must not produce NaN gradients."""
    grid = spherical_harmonic.Grid.T21()
    rng = np.random.RandomState(1)
    field = jnp.asarray(rng.normal(size=grid.nodal_shape))
    interpolator = semi_lagrangian.GridInterpolator(
        grid, order='cubic', method='gather'
    )

    def loss(sin_lat):
      lon = jnp.asarray([0.3, 1.0, 2.0])
      return jnp.sum(interpolator(field, lon, sin_lat) ** 2)

    # points at and within float32 rounding of both poles.
    sin_lat = jnp.asarray([1.0, -1.0, 1.0 - 1e-8])
    grad = jax.grad(loss)(sin_lat)
    self.assertTrue(np.all(np.isfinite(np.asarray(grad))))


class InterpolationTest(parameterized.TestCase):

  def test_constant_limiter_bound_reference_has_no_effect(self):
    grid = spherical_harmonic.Grid.T21()
    layers = 6
    centers = sigma_coordinates.SigmaCoordinates.equidistant(layers).centers
    rng = np.random.RandomState(17)
    field = rng.normal(size=(layers,) + grid.nodal_shape)
    points = (
        rng.uniform(0, 2 * np.pi, size=(5, 9)),
        np.sin(rng.uniform(-1.5, 1.5, size=(5, 9))),
        rng.uniform(-0.05, 1.05, size=(5, 9)),
    )
    interpolate = lambda reference: semi_lagrangian.interpolate_3d(
        jnp.asarray(field, jnp.float32),
        grid,
        *(jnp.asarray(x, jnp.float32) for x in points),
        centers,
        limiter='quasi_monotone',
        vertical_order='cubic',
        limiter_bound_reference=reference,
        method='gather',
    )
    np.testing.assert_allclose(
        interpolate(jnp.full((layers,), 288.0, dtype=jnp.float32)),
        interpolate(None),
        rtol=1e-6,
        atol=1e-6,
    )

  def test_multichannel_transport(self):
    grid = spherical_harmonic.Grid.T21()
    coords = coordinate_systems.CoordinateSystem(
        grid, sigma_coordinates.SigmaCoordinates.equidistant(6)
    )
    layers = coords.vertical.layers
    rng = np.random.RandomState(99)
    u = jnp.asarray(0.1 * rng.normal(size=(layers,) + grid.nodal_shape), jnp.float32)
    v = jnp.asarray(0.1 * rng.normal(size=(layers,) + grid.nodal_shape), jnp.float32)
    sigma_dot = jnp.asarray(
        0.02 * rng.normal(size=(layers + 1,) + grid.nodal_shape), jnp.float32
    )
    dep_g = semi_lagrangian.departure_points_3d(
        u, v, sigma_dot, coords, dt=0.2, method='gather'
    )

    tracers = jnp.asarray(
        np.maximum(rng.normal(size=(11, layers) + grid.nodal_shape), 0.0),
        jnp.float32,
    )
    interp_g = semi_lagrangian.GridInterpolator(
        grid, 'cubic', 'quasi_monotone', method='gather'
    )
    out_g = semi_lagrangian.transport_scalar(
        tracers, dep_g, coords.vertical, interp_g, vertical_order='cubic'
    )
    self.assertGreaterEqual(float(jnp.min(out_g)), 0.0)
    for idx in (0, 5, 10):
      single = semi_lagrangian.transport_scalar(
          tracers[idx], dep_g, coords.vertical, interp_g, vertical_order='cubic'
      )
      np.testing.assert_allclose(out_g[idx], single, rtol=1e-6, atol=1e-6)

  def test_transport_wind_and_scalars_matches_separate_transports(self):
    grid = spherical_harmonic.Grid.T21()
    coords = coordinate_systems.CoordinateSystem(
        grid, sigma_coordinates.SigmaCoordinates.equidistant(8)
    )
    layers = coords.vertical.layers
    rng = np.random.RandomState(21)
    shape = (layers,) + grid.nodal_shape
    u = jnp.asarray(0.05 * rng.normal(size=shape), jnp.float32)
    v = jnp.asarray(0.05 * rng.normal(size=shape), jnp.float32)
    sigma_dot = jnp.asarray(
        0.01 * rng.normal(size=(layers + 1,) + grid.nodal_shape), jnp.float32
    )
    scalars = jnp.asarray(1.0 + np.abs(rng.normal(size=(4,) + shape)), jnp.float32)
    departure = semi_lagrangian.departure_points_3d(
        u, v, sigma_dot, coords, dt=0.5, method='gather'
    )
    options = dict(vertical_order='cubic', max_vertical_shift=4)

    def interpolator(order='cubic', limiter='quasi_monotone'):
      return semi_lagrangian.GridInterpolator(
          grid, order, limiter, method='gather', max_lat_shift=4
      )

    expected_u, expected_v = semi_lagrangian.transport_wind(
        u, v, departure, coords.vertical, interpolator(limiter=None),
        planetary_rotation_rate=1.0, **options,
    )
    expected_unlimited = semi_lagrangian.transport_scalar(
        scalars, departure, coords.vertical,
        interpolator(limiter=None), **options,
    )
    expected_limited = semi_lagrangian.transport_scalar(
        scalars, departure, coords.vertical, interpolator(), **options
    )
    expected_low_order = semi_lagrangian.transport_scalar(
        scalars, departure, coords.vertical,
        interpolator(order='linear', limiter=None),
        vertical_order='linear', max_vertical_shift=4,
    )
    actual = semi_lagrangian.transport_wind_and_scalars(
        u, v, scalars, departure, coords.vertical, interpolator(),
        limited_scalar_start=1, low_order_scalar_start=2,
        planetary_rotation_rate=1.0, **options,
    )
    tol = dict(rtol=2e-5, atol=2e-5)
    np.testing.assert_allclose(actual.u, expected_u, **tol)
    np.testing.assert_allclose(actual.v, expected_v, **tol)
    # The limiter applies to the scalars from `limited_scalar_start` on.
    np.testing.assert_allclose(
        actual.scalars[:1], expected_unlimited[:1], **tol
    )
    np.testing.assert_allclose(
        actual.scalars[1:], expected_limited[1:], **tol
    )
    np.testing.assert_allclose(
        actual.low_order_scalars,
        expected_low_order[2:],
        rtol=1e-4,
        atol=1e-4,
    )
    # The result has the same fields whether or not a low-order
    # interpolation is requested.
    plain = semi_lagrangian.transport_wind_and_scalars(
        u, v, scalars, departure, coords.vertical, interpolator(),
        limited_scalar_start=1, planetary_rotation_rate=1.0, **options,
    )
    self.assertEqual(plain.low_order_scalars.shape, (0,) + shape)
    np.testing.assert_allclose(plain.scalars, actual.scalars, **tol)
    transport = functools.partial(
        semi_lagrangian.transport_wind_and_scalars,
        departure=departure,
        vertical=coords.vertical,
        interpolator=interpolator(),
    )
    with self.assertRaisesRegex(ValueError, 'expected scalars of shape'):
      transport(u, v, scalars[0])
    with self.assertRaisesRegex(ValueError, 'limited_scalar_start'):
      transport(u, v, scalars, limited_scalar_start=-1)
    with self.assertRaisesRegex(ValueError, 'low_order_scalar_start'):
      transport(u, v, scalars, low_order_scalar_start=-1)

  def test_low_order_scalars_are_not_limited(self):
    """Unwindowed linear+limited transport keeps low_order_scalars unlimited."""
    coords = coordinate_systems.CoordinateSystem(
        spherical_harmonic.Grid.T21(),
        sigma_coordinates.SigmaCoordinates.equidistant(4),
    )
    grid = coords.horizontal
    layers = coords.vertical.layers
    rng = np.random.RandomState(31)
    shape = (layers,) + grid.nodal_shape
    u = jnp.asarray(0.05 * rng.normal(size=shape), jnp.float32)
    v = jnp.asarray(0.05 * rng.normal(size=shape), jnp.float32)
    sigma_dot = jnp.asarray(
        0.01 * rng.normal(size=(layers + 1,) + grid.nodal_shape), jnp.float32
    )
    scalars = jnp.asarray(
        1.0 + np.abs(rng.normal(size=(4,) + shape)), jnp.float32
    )
    departure = semi_lagrangian.departure_points_3d(
        u, v, sigma_dot, coords, dt=0.5, method='gather'
    )
    interpolator = semi_lagrangian.GridInterpolator(
        grid, 'linear', 'quasi_monotone', method='gather', max_lat_shift=None
    )
    actual = semi_lagrangian.transport_wind_and_scalars(
        u,
        v,
        scalars,
        departure,
        coords.vertical,
        interpolator,
        vertical_order='linear',
        limited_scalar_start=2,
        low_order_scalar_start=1,
        max_vertical_shift=None,
    )
    expected_low_order = semi_lagrangian.transport_scalar(
        scalars[1:],
        departure,
        coords.vertical,
        semi_lagrangian.GridInterpolator(
            grid, 'linear', None, method='gather', max_lat_shift=None
        ),
        vertical_order='linear',
        max_vertical_shift=None,
    )
    np.testing.assert_allclose(
        actual.low_order_scalars, expected_low_order, rtol=1e-4, atol=1e-4
    )

  def test_nodal_padding_and_orography_helpers(self):
    padded_grid = spherical_harmonic.Grid(
        longitude_wavenumbers=22,
        total_wavenumbers=23,
        longitude_nodes=68,
        latitude_nodes=34,
        spherical_harmonics_impl=_PaddedSphericalHarmonics,
    )
    self.assertEqual(padded_grid.nodal_shape, (72, 40))
    self.assertEqual(padded_grid.nodal_padding, (4, 6))
    coords = coordinate_systems.CoordinateSystem(
        padded_grid, sigma_coordinates.SigmaCoordinates.equidistant(4)
    )

    rng = np.random.RandomState(12)
    orography_unpadded = jnp.asarray(rng.normal(size=(68, 34)), jnp.float32)
    orography_padded = jnp.pad(orography_unpadded, [(0, 4), (0, 6)])
    np.testing.assert_allclose(
        primitive_equations.truncated_modal_orography(orography_unpadded, coords),
        primitive_equations.truncated_modal_orography(orography_padded, coords),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        primitive_equations.filtered_modal_orography(orography_unpadded, coords),
        primitive_equations.filtered_modal_orography(orography_padded, coords),
        atol=1e-6,
    )
    with self.assertRaisesRegex(ValueError, 'expected a nodal array'):
      primitive_equations.truncated_modal_orography(jnp.zeros((10, 10)), coords)

    u = jnp.pad(
        jnp.asarray(0.1 * rng.normal(size=(4, 68, 34)), jnp.float32),
        [(0, 0), (0, 4), (0, 6)],
    )
    v = jnp.pad(
        jnp.asarray(0.1 * rng.normal(size=(4, 68, 34)), jnp.float32),
        [(0, 0), (0, 4), (0, 6)],
    )
    sigma_dot = jnp.zeros((5, 72, 40), dtype=jnp.float32)
    def transport(coords, *fields):
      dep = semi_lagrangian.departure_points_3d(
          *fields, coords, dt=0.2, method='gather'
      )
      interpolator = semi_lagrangian.GridInterpolator(
          coords.horizontal, 'cubic', 'quasi_monotone', method='gather'
      )
      return semi_lagrangian.transport_wind(
          *fields[:2],
          dep,
          coords.vertical,
          interpolator,
          planetary_rotation_rate=1.0,
      )

    grid = dataclasses.replace(
        padded_grid,
        spherical_harmonics_impl=spherical_harmonic.RealSphericalHarmonics,
    )
    self.assertEqual(grid.nodal_shape, (68, 34))
    no_padding = (..., slice(68), slice(34))
    expected = transport(
        coordinate_systems.CoordinateSystem(grid, coords.vertical),
        *(x[no_padding] for x in (u, v, sigma_dot)),
    )
    for a, b in zip(transport(coords, u, v, sigma_dot), expected):
      # Rounding of departure points is amplified next to the poles.
      np.testing.assert_allclose(a[no_padding], b, atol=1e-4)
      # Padded entries must remain strictly zero.
      np.testing.assert_array_equal(a[:, 68:, :], 0.0)
      np.testing.assert_array_equal(a[:, :, 34:], 0.0)

  def test_no_channels_or_points(self):
    grid = spherical_harmonic.Grid.T21()
    centers = sigma_coordinates.SigmaCoordinates.equidistant(6).centers
    points = jnp.zeros((3, 6, *grid.nodal_shape), jnp.float32)
    fields = jnp.zeros((4, 6, *grid.nodal_shape), jnp.float32)
    interpolate = functools.partial(
        semi_lagrangian._interpolate_3d_mixed,
        grid=grid,
        sigma_nodes=centers,
        trilinear_channel_start=1,
    )
    for num_channels, points in ((0, points), (4, points[:, :0])):
      lon, sin_lat, sigma = points
      out, low_order = interpolate(
          fields[:num_channels], lon=lon, sin_lat=sin_lat, sigma=sigma
      )
      self.assertEqual(out.shape, (num_channels, *lon.shape))
      self.assertEqual(low_order.shape, (max(num_channels - 1, 0), *lon.shape))

  def test_field_of_wrong_shape(self):
    grid = spherical_harmonic.Grid.T21()
    centers = sigma_coordinates.SigmaCoordinates.equidistant(6).centers
    field = jnp.zeros((2, 3, 5, *grid.nodal_shape), jnp.float32)
    message = r'\[\.\.\., 6, 64, 32\]; got \(2, 3, 5, 64, 32\)'
    with self.assertRaisesRegex(ValueError, message):
      semi_lagrangian.interpolate_3d(field, grid, *field[0], centers)

  def test_unknown_method(self):
    with self.assertRaisesRegex(ValueError, 'unknown interpolation method'):
      grid = spherical_harmonic.Grid.T21()
      semi_lagrangian.GridInterpolator(grid, method='bogus')  # pytype: disable=wrong-arg-types

  def test_interpolate_3d_mixed_no_trilinear_channels(self):
    # `trilinear_channel_start == C` leaves no trilinear channels.
    grid = spherical_harmonic.Grid.T21()
    layers = 8
    centers = sigma_coordinates.SigmaCoordinates.equidistant(layers).centers
    lon_mesh, sin_lat_mesh = grid.nodal_mesh
    shape = (layers,) + grid.nodal_shape
    lon = jnp.broadcast_to(jnp.asarray(lon_mesh, jnp.float32), shape)
    sin_lat = jnp.broadcast_to(jnp.asarray(sin_lat_mesh, jnp.float32), shape)
    sigma = jnp.broadcast_to(
        jnp.asarray(centers, jnp.float32)[:, np.newaxis, np.newaxis], shape
    )
    num_channels = 10
    fields = jnp.ones((num_channels, layers) + grid.nodal_shape, jnp.float32)
    out, out_lin = semi_lagrangian._interpolate_3d_mixed(
        fields,
        grid,
        lon,
        sin_lat,
        sigma,
        centers,
        order='cubic',
        limiter='quasi_monotone',
        limited_channel_start=4,
        trilinear_channel_start=num_channels,
        vertical_order='cubic',
        method='gather',
    )
    self.assertEqual(out.shape, (num_channels,) + shape)
    self.assertEqual(out_lin.shape, (0,) + shape)
    self.assertEqual(out_lin.dtype, fields.dtype)
    np.testing.assert_allclose(out, 1.0, atol=1e-5)

  def test_interpolate_3d_mixed_partial_limiting_and_trilinear(self):
    grid = spherical_harmonic.Grid.T21()
    coords = coordinate_systems.CoordinateSystem(
        grid, sigma_coordinates.SigmaCoordinates.equidistant(16)
    )
    layers = coords.vertical.layers
    rng = np.random.RandomState(23)
    u = jnp.asarray(0.2 * rng.normal(size=(layers,) + grid.nodal_shape), jnp.float32)
    v = jnp.asarray(0.2 * rng.normal(size=(layers,) + grid.nodal_shape), jnp.float32)
    sigma_dot = jnp.zeros((layers + 1,) + grid.nodal_shape, dtype=jnp.float32)
    sigma_dot = sigma_dot.at[1:-1].set(
        jnp.asarray(0.05 * rng.normal(size=(layers - 1,) + grid.nodal_shape), jnp.float32)
    )
    fields = jnp.asarray(
        jnp.maximum(0.5 + rng.normal(size=(7, layers) + grid.nodal_shape), 0.0),
        jnp.float32,
    )

    dep_g = semi_lagrangian.departure_points_3d(
        u, v, sigma_dot, coords, dt=0.25, method='gather'
    )

    ref_unlim = semi_lagrangian.interpolate_3d(
        fields[:4],
        grid,
        dep_g.lon,
        dep_g.sin_lat,
        dep_g.sigma,
        coords.vertical.centers,
        order='cubic',
        limiter=None,
        vertical_order='cubic',
        method='gather',
    )
    ref_lim = semi_lagrangian.interpolate_3d(
        fields[4:],
        grid,
        dep_g.lon,
        dep_g.sin_lat,
        dep_g.sigma,
        coords.vertical.centers,
        order='cubic',
        limiter='quasi_monotone',
        vertical_order='cubic',
        method='gather',
    )
    ref_trilin = semi_lagrangian.interpolate_3d(
        fields[4:],
        grid,
        dep_g.lon,
        dep_g.sin_lat,
        dep_g.sigma,
        coords.vertical.centers,
        order='linear',
        limiter=None,
        vertical_order='linear',
        method='gather',
    )
    ref_high = jnp.concatenate([ref_unlim, ref_lim], axis=0)

    out_high, out_low = semi_lagrangian._interpolate_3d_mixed(
        fields,
        grid,
        dep_g.lon,
        dep_g.sin_lat,
        dep_g.sigma,
        coords.vertical.centers,
        order='cubic',
        limiter='quasi_monotone',
        limited_channel_start=4,
        trilinear_channel_start=4,
        vertical_order='cubic',
        method='gather',
    )
    np.testing.assert_allclose(out_high, ref_high, rtol=2e-5, atol=5e-5)
    np.testing.assert_allclose(out_low, ref_trilin, rtol=2e-5, atol=5e-5)
    self.assertGreaterEqual(float(jnp.min(out_high[4:])), 0.0)
    self.assertGreaterEqual(float(jnp.min(out_low)), 0.0)


# Window half-width of the out-of-window tests, and the displacement range (in
# grid cells) of their departure points: beyond the window, by up to 2S + 3.
_SHIFT = 2
_FAR = (3.0, 7.0)


def _far_queries(grid, layers, seed, dtype=np.float32, cells=_FAR):
  """Grid-aligned [layers, *nodal_shape] queries displaced by `cells`."""
  rng = np.random.RandomState(seed)
  lon_mesh, sin_lat_mesh = grid.nodal_mesh
  phi_mesh = np.arcsin(sin_lat_mesh)
  shape = (layers,) + grid.nodal_shape

  def shifts():
    return rng.uniform(*cells, size=shape) * rng.choice([-1.0, 1.0], size=shape)

  phi = np.clip(
      phi_mesh + shifts() * np.pi / grid.latitude_nodes,
      -np.pi / 2 + 1e-4,
      np.pi / 2 - 1e-4,
  )
  lon = (lon_mesh + rng.uniform(-0.3, 0.3, size=shape)) % (2 * np.pi)
  centers = sigma_coordinates.SigmaCoordinates.equidistant(layers).centers
  sigma = np.clip(
      centers[:, np.newaxis, np.newaxis] + shifts() / layers,
      centers[0] - 0.02,
      centers[-1] + 0.02,
  )
  return tuple(jnp.asarray(x, dtype) for x in (lon, np.sin(phi), sigma))


def _library_phi(sin_lat):
  s = jnp.clip(sin_lat, -1, 1)
  return jnp.arctan2(s, jnp.sqrt(jnp.maximum(1 - jnp.square(s), 1e-12)))


def _reference_clamp(grid, nodes, sin_lat, sigma, order, shift):
  """The window clamp, written out independently of the library's code.

  Query [k, i, j] arrives at halo-extended latitude row a = j + 2 and level
  k: its latitude is clamped to [φ_ext[a - S], φ_ext[a + S + 1]) and its σ to
  [z[k - S], z[k + S + 1]) (indices clipped to the axes; the upper bounds one
  ulp below the node). The clamped latitude is handed back as sin(latitude),
  nudged by whole ulps until the arctan2 maps it a few ulps inside the
  interval (the library's arctan2, compiled in another program, may round
  differently by an ulp), so it represents the clamped point, in the same
  bracketing cell, to within the resolution of sin(latitude).
  """
  phi_ext = np.asarray(lagrange_interpolation.latitude_halo_axis(grid))
  n_ext = phi_ext.size
  c_min, c_max = (0, n_ext - 2) if order == 'linear' else (1, n_ext - 3)
  a = np.minimum(np.arange(grid.nodal_shape[1]), grid.latitude_nodes - 1) + 2
  dtype = sin_lat.dtype
  lo = phi_ext[np.clip(a - shift, c_min, c_max)].astype(dtype)
  hi = np.nextafter(
      phi_ext[np.clip(a + shift, c_min, c_max) + 1].astype(dtype),
      np.asarray(-np.inf, dtype),
  )
  phi = _library_phi(sin_lat)
  sl = jnp.where((phi < lo) | (phi > hi), jnp.sin(jnp.clip(phi, lo, hi)), sin_lat)
  one = jnp.ones_like(sl)
  lo_in, hi_in = jnp.asarray(lo), jnp.asarray(hi)
  for _ in range(4):
    lo_in = jnp.nextafter(lo_in, jnp.full_like(lo_in, jnp.inf))
    hi_in = jnp.nextafter(hi_in, jnp.full_like(hi_in, -jnp.inf))
  for _ in range(32):
    q = _library_phi(sl)
    sl = jnp.where(
        q > hi_in,
        jnp.nextafter(sl, -one),
        jnp.where(q < lo_in, jnp.nextafter(sl, one), sl),
    )
  z = np.asarray(nodes).astype(dtype)
  k = np.minimum(np.arange(sigma.shape[0]), z.size - 1)
  hi_i = np.minimum(k + shift + 1, z.size - 1)
  z_lo = z[np.maximum(k - shift, 0)]
  z_hi = np.where(
      hi_i < z.size - 1, np.nextafter(z[hi_i], np.asarray(-np.inf, dtype)),
      z[hi_i],
  )
  sg = jnp.clip(sigma, z_lo[:, None, None], z_hi[:, None, None])
  return sl, sg


class WindowClampTest(parameterized.TestCase):
  """Departure points beyond the stencil windows are clamped to them.

  Whenever windows are given, both methods clamp the query into them. The tests
  of the 'pallas' kernel compare it with 'gather'.
  """

  def _assert_close(self, actual, desired, scale, rel=1e-5):
    np.testing.assert_allclose(actual, desired, rtol=0, atol=rel * scale)

  @parameterized.product(
      order=('linear', 'cubic'),
      vertical_order=('linear', 'cubic'),
      limiter=(None, 'quasi_monotone'),
      use_ref=(False, True),
  )
  def test_interpolate_3d(
      self, order, vertical_order, limiter, use_ref
  ):
    if use_ref and limiter is None:
      return
    grid = spherical_harmonic.Grid.T21()
    layers = 12
    centers = sigma_coordinates.SigmaCoordinates.equidistant(layers).centers
    lon, sin_lat, sigma = _far_queries(grid, layers, seed=1)
    rng = np.random.RandomState(2)
    # strictly positive, so a dropped stencil weight would show up as a zero.
    field = jnp.asarray(
        1.0 + np.abs(rng.normal(size=(2, layers) + grid.nodal_shape)),
        jnp.float32,
    )
    ref = (
        jnp.asarray(np.linspace(220.0, 295.0, layers), jnp.float32)
        if use_ref
        else None
    )
    kw = dict(
        order=order,
        limiter=limiter,
        vertical_order=vertical_order,
        limiter_bound_reference=ref,
        max_lat_shift=_SHIFT,
        max_vertical_shift=_SHIFT,
    )
    interp = lambda method, **k: semi_lagrangian.interpolate_3d(
        field, grid, lon, sin_lat, sigma, centers, method=method, **(kw | k)
    )
    out_g = interp('gather')
    scale = float(jnp.max(field)) + (295.0 if use_ref else 0.0)
    self.assertGreater(float(jnp.min(out_g)), 0.0)

    # The departures are beyond the windows: the clamp must act.
    out_unclamped = interp('gather', max_lat_shift=None, max_vertical_shift=None)
    self.assertGreater(float(jnp.max(jnp.abs(out_unclamped - out_g))), 1e-2)

    # Gather with windows interpolates at the independently clamped points.
    sl_c, sg_c = _reference_clamp(grid, centers, sin_lat, sigma, order, _SHIFT)
    out_ref = semi_lagrangian.interpolate_3d(
        field, grid, lon, sl_c, sg_c, centers, method='gather',
        **(kw | dict(max_lat_shift=None, max_vertical_shift=None)),
    )
    self._assert_close(out_g, out_ref, scale, rel=2e-5)

  @parameterized.parameters('linear', 'cubic')
  def test_mixed_limiting_and_trilinear(self, order):
    grid = spherical_harmonic.Grid.T21()
    layers = 8
    centers = sigma_coordinates.SigmaCoordinates.equidistant(layers).centers
    lon, sin_lat, sigma = _far_queries(grid, layers, seed=3)
    rng = np.random.RandomState(4)
    fields = jnp.asarray(
        1.0 + np.abs(rng.normal(size=(5, layers) + grid.nodal_shape)),
        jnp.float32,
    )

    def mixed():
      return semi_lagrangian._interpolate_3d_mixed(
          fields, grid, lon, sin_lat, sigma, centers, order=order,
          limiter='quasi_monotone', limited_channel_start=2,
          trilinear_channel_start=3, vertical_order='cubic', method='gather',
          max_lat_shift=_SHIFT, max_vertical_shift=_SHIFT,
      )

    high_g, low_g = mixed()
    self.assertGreater(float(jnp.min(high_g)), 0.0)
    self.assertGreater(float(jnp.min(low_g)), 0.0)
    # The trilinear output is the trilinear interpolation at the same
    # (clamped) query, also when computed on its own.
    low_alone = semi_lagrangian.interpolate_3d(
        fields[3:], grid, lon, sin_lat, sigma, centers, order='linear',
        vertical_order='linear', method='gather', max_lat_shift=_SHIFT,
        max_vertical_shift=_SHIFT,
    )
    self._assert_close(low_g, low_alone, float(jnp.max(fields)))

  def test_shifts_none_disables_the_clamp(self):
    grid = spherical_harmonic.Grid.T21()
    layers = 8
    centers = sigma_coordinates.SigmaCoordinates.equidistant(layers).centers
    lon, sin_lat, sigma = _far_queries(grid, layers, seed=5)
    field = jnp.asarray(
        np.random.RandomState(6).normal(size=(layers,) + grid.nodal_shape),
        jnp.float32,
    )
    interp = lambda **k: semi_lagrangian.interpolate_3d(
        field, grid, lon, sin_lat, sigma, centers, order='cubic',
        vertical_order='cubic', method='gather', **k
    )
    unclamped = interp(max_lat_shift=None, max_vertical_shift=None)
    # Either shift None disables the clamp in both directions.
    np.testing.assert_array_equal(
        interp(max_lat_shift=_SHIFT, max_vertical_shift=None), unclamped
    )
    np.testing.assert_array_equal(
        interp(max_lat_shift=None, max_vertical_shift=_SHIFT), unclamped
    )
    # Windows wider than the displacements leave every query unchanged.
    wide = interp(max_lat_shift=10, max_vertical_shift=10)
    np.testing.assert_array_equal(wide, unclamped)
    # Arbitrary (not grid-aligned) query layouts are never clamped.
    pts = (lon[:, :5, :7], sin_lat[:, :5, :7], sigma[:, :5, :7])
    out = semi_lagrangian.interpolate_3d(
        field, grid, *pts, centers, order='cubic', vertical_order='cubic',
        method='gather', max_lat_shift=_SHIFT, max_vertical_shift=_SHIFT,
    )
    np.testing.assert_allclose(out, unclamped[:, :5, :7], rtol=1e-5, atol=1e-5)

  def test_departure_points(self):
    grid = spherical_harmonic.Grid.T21()
    layers = 24
    coords = coordinate_systems.CoordinateSystem(
        grid, sigma_coordinates.SigmaCoordinates.equidistant(layers)
    )
    lon_mesh, sin_lat_mesh = grid.nodal_mesh
    cos_lat = np.sqrt(1 - sin_lat_mesh**2)
    k = np.arange(layers)[:, np.newaxis, np.newaxis]
    # winds carrying midpoints several cells beyond the midpoint windows
    # (half-width 1 for shifts of 2).
    u = 0.6 * cos_lat * (1 + 0.3 * np.sin(2 * lon_mesh + k))
    v = 0.6 * cos_lat * np.sin(lon_mesh + 0.5 * k)
    b = coords.vertical.boundaries[:, np.newaxis, np.newaxis]
    sigma_dot = np.broadcast_to(
        0.25 * np.sin(np.pi * b) * (1 + 0.5 * np.cos(lon_mesh)),
        (layers + 1,) + grid.nodal_shape,
    )
    u, v, sigma_dot = (jnp.asarray(x, jnp.float32) for x in (u, v, sigma_dot))
    clamped = semi_lagrangian.departure_points_3d(
        u, v, sigma_dot, coords, 1.0, method='gather', iterations=3,
        max_lat_shift=_SHIFT, max_vertical_shift=_SHIFT,
    )
    # the departures really are far: several cells, beyond the windows.
    unclamped = semi_lagrangian.departure_points_3d(
        u, v, sigma_dot, coords, 1.0, method='gather', iterations=3
    )
    self.assertGreater(
        float(jnp.max(jnp.abs(unclamped.sigma - clamped.sigma))), 1e-2
    )
    self.assertGreater(
        float(jnp.max(jnp.abs(unclamped.cartesian - clamped.cartesian))), 1e-2
    )

  def test_fused_wind_and_sigma_dot_match_separate_interpolations(self):
    grid = spherical_harmonic.Grid.T21()
    layers = 8
    vertical = sigma_coordinates.SigmaCoordinates.equidistant(layers)
    centers, boundaries = vertical.centers, vertical.boundaries
    lon, sin_lat, sigma = _far_queries(grid, layers, seed=9)
    rng = np.random.RandomState(10)
    wind = jnp.asarray(rng.normal(size=(3, layers) + grid.nodal_shape),
                       jnp.float32)
    sd = jnp.asarray(rng.normal(size=(layers + 1,) + grid.nodal_shape),
                     jnp.float32)
    point = (lon, sin_lat, sigma)
    shifts = dict(max_lat_shift=_SHIFT, max_vertical_shift=_SHIFT)
    separate = lambda field, nodes: semi_lagrangian.interpolate_3d(
        field, grid, *point, nodes, order='linear', method='gather', **shifts
    )
    ref_w, ref_sd = separate(wind, centers), separate(sd, boundaries)
    fused_g = semi_lagrangian_gather.interpolate_3d_wind_and_sigma_dot(
        wind, sd, grid, *point, centers, boundaries, **shifts
    )
    np.testing.assert_allclose(fused_g[0], ref_w, rtol=0, atol=2e-5)
    np.testing.assert_allclose(fused_g[1], ref_sd, rtol=0, atol=2e-5)

  def test_clamped_values_are_bounded_by_the_window(self):
    grid = spherical_harmonic.Grid.T21()
    layers = 10
    centers = sigma_coordinates.SigmaCoordinates.equidistant(layers).centers
    lon, sin_lat, sigma = _far_queries(grid, layers, seed=11)
    rng = np.random.RandomState(12)
    field_np = 1.0 + np.abs(rng.normal(size=(layers,) + grid.nodal_shape))
    field = jnp.asarray(field_np, jnp.float32)
    out = semi_lagrangian.interpolate_3d(
        field, grid, lon, sin_lat, sigma, centers, order='linear',
        vertical_order='linear', method='gather', max_lat_shift=_SHIFT,
        max_vertical_shift=_SHIFT,
    )
    out = np.asarray(out)
    # (Bi/tri)linear interpolation inside the window of arrival (k, j) is a
    # convex combination of nodes on rows j - S - 1 ... j + S + 1 (clipped;
    # the cross-pole halo rows are other longitudes of the polar rows) and
    # levels k - S ... k + S + 1.
    n_lat = grid.latitude_nodes
    for kk in range(layers):
      z = slice(max(kk - _SHIFT, 0), kk + _SHIFT + 2)
      for j in range(n_lat):
        rows = slice(max(j - _SHIFT - 1, 0), min(j + _SHIFT + 2, n_lat))
        window = field_np[z, :, rows]
        col = out[kk, :, j]
        self.assertGreaterEqual(col.min(), window.min() * (1 - 1e-6))
        self.assertLessEqual(col.max(), window.max() * (1 + 1e-6))

  def test_pole_adjacent_and_end_levels(self):
    grid = spherical_harmonic.Grid.T21()
    layers = 8
    centers = sigma_coordinates.SigmaCoordinates.equidistant(layers).centers
    n_lat = grid.latitude_nodes
    lon_mesh, sin_lat_mesh = grid.nodal_mesh
    phi_mesh = np.arcsin(sin_lat_mesh)
    phi_ext = lagrange_interpolation.latitude_halo_axis(grid)
    shape = (layers,) + grid.nodal_shape
    rows = np.arange(n_lat)
    polar = np.minimum(rows, n_lat - 1 - rows) < 2
    north = rows >= n_lat // 2
    # On the two rows nearest each pole: departures poleward of the row
    # (towards the pole, within the cell over the pole: never clamped) on
    # even longitudes, and 5 rows equatorward (clamped) on odd ones.
    poleward = np.where(
        north, 0.5 * (phi_mesh + np.pi / 2), 0.5 * (phi_mesh - np.pi / 2)
    )
    equatorward = phi_ext[np.clip(rows + 2 + np.where(north, -5, 5), 0, None)]
    even = (np.arange(grid.nodal_shape[0]) % 2 == 0)[:, np.newaxis]
    phi = np.where(polar, np.where(even, poleward, equatorward), phi_mesh)
    phi = np.broadcast_to(phi, shape)
    lon = np.broadcast_to(lon_mesh + 0.05, shape) % (2 * np.pi)
    # Top and bottom levels: departures 5 levels inward (clamped) and beyond
    # the end nodes (clipped to them, as without windows).
    sigma = np.broadcast_to(
        centers[:, np.newaxis, np.newaxis], shape
    ).copy()
    sigma[0] = np.where(even, centers[5], -0.5)
    sigma[-1] = np.where(even, centers[-6], 1.5)
    lon, sin_lat, sigma = (
        jnp.asarray(x, jnp.float32) for x in (lon, np.sin(phi), sigma)
    )
    field = jnp.asarray(
        1.0 + np.abs(np.random.RandomState(13).normal(size=shape)), jnp.float32
    )
    kw = dict(order='cubic', vertical_order='cubic',
              max_lat_shift=_SHIFT, max_vertical_shift=_SHIFT)
    interp = lambda m, s, **k: semi_lagrangian.interpolate_3d(
        field, grid, lon, s, sigma, centers, method=m, **(kw | k)
    )
    out_g = interp('gather', sin_lat)
    scale = float(jnp.max(field))
    unclamped = interp(
        'gather', sin_lat, max_lat_shift=None, max_vertical_shift=None
    )
    # Middle levels: polar departures towards the pole are not clamped,
    # equatorward ones are (and differ).
    mid = slice(1, layers - 1)
    pole_cols = np.nonzero(polar)[0]
    np.testing.assert_array_equal(
        out_g[mid][:, ::2][..., pole_cols], unclamped[mid][:, ::2][..., pole_cols]
    )
    self.assertGreater(
        float(jnp.max(jnp.abs(out_g[mid][:, 1::2][..., pole_cols]
                              - unclamped[mid][:, 1::2][..., pole_cols]))),
        1e-3,
    )
    # End levels: beyond the end nodes is the same as at them; 5 levels
    # inward is clamped to the window edge.
    sl_c, sg_c = _reference_clamp(grid, centers, sin_lat, sigma, 'cubic',
                                  _SHIFT)
    self.assertTrue(np.all(np.asarray(sg_c[0, 1::2]) == np.float32(centers[0])))
    self.assertTrue(np.all(np.asarray(sg_c[-1, 1::2])
                           == np.float32(centers[-1])))
    self.assertTrue(np.all(np.asarray(sg_c[0, ::2]) < centers[3]))
    out_ref = semi_lagrangian.interpolate_3d(
        field, grid, lon, sl_c, sg_c, centers, method='gather',
        **(kw | dict(max_lat_shift=None, max_vertical_shift=None)),
    )
    self._assert_close(out_g, out_ref, scale, rel=2e-5)

  def test_gradients_through_clamped_queries(self):
    grid = spherical_harmonic.Grid.T21()
    layers = 6
    centers = sigma_coordinates.SigmaCoordinates.equidistant(layers).centers
    lon, sin_lat, sigma = _far_queries(grid, layers, seed=14)
    # include points exactly on a pole.
    sin_lat = sin_lat.at[:, 0, :2].set(-1.0).at[:, 1, -2:].set(1.0)
    field = jnp.asarray(
        np.random.RandomState(15).normal(size=(layers,) + grid.nodal_shape),
        jnp.float32,
    )

    def loss(f, x, y, z):
      out = semi_lagrangian.interpolate_3d(
          f, grid, x, y, z, centers, order='cubic', vertical_order='cubic',
          method='gather', max_lat_shift=_SHIFT, max_vertical_shift=_SHIFT,
      )
      return jnp.sum(out**2)

    args = (field, lon, sin_lat, sigma)
    grads = jax.grad(loss, argnums=(0, 1, 2, 3))(*args)
    for g in grads:
      self.assertTrue(np.all(np.isfinite(np.asarray(g))))
    # a clamped coordinate has zero gradient.
    _, sg_c = _reference_clamp(grid, centers, sin_lat, sigma, 'cubic', _SHIFT)
    clamped = np.asarray(sg_c != sigma) & (np.asarray(sigma) > centers[0]) & (
        np.asarray(sigma) < centers[-1]
    )
    self.assertGreater(clamped.sum(), 0)
    np.testing.assert_array_equal(np.asarray(grads[3])[clamped], 0.0)


if __name__ == '__main__':
  absltest.main()
