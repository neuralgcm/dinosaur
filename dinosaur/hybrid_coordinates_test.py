# Copyright 2025 Google LLC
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
"""Tests for hybrid coordinates and their helper methods."""

from absl.testing import absltest
from absl.testing import parameterized
from dinosaur import hybrid_coordinates
from dinosaur import scales
from dinosaur import sigma_coordinates
from dinosaur import spherical_harmonic
from dinosaur import units
import jax.numpy as jnp
import numpy as np


def _broadcast(*args):
  """Reshapes `args` so that they will broadcast over `len(args)` dimensions."""
  broadcasted = []
  for j, arg in enumerate(args):
    shape = [1] * len(args)
    shape[j] = -1
    broadcasted.append(np.asarray(arg).reshape(shape))
  return broadcasted


# pylint: disable=unbalanced-tuple-unpacking


def quadratic_function(p, lon, lat):
  """A test function for vertical differentiation and integration."""
  return p**2 * (1 + np.cos(lon) * np.cos(lat))


def quadratic_integral(p, lon, lat):
  """The indefinite integral of `quadratic_function` with respect to `p`."""
  return p**3 / 3 * (1 + np.cos(lon) * np.cos(lat))


def exponential_function(p, lon, lat):
  """A test function for vertical differentiation and integration."""
  return np.exp(p / 1000) * np.cos(lon) * np.sin(lat)


def exponential_integral(p, lon, lat):
  """The indefinite integral of `exponential_function` with respect to `p`."""
  return 1000 * np.exp(p / 1000) * np.cos(lon) * np.sin(lat)


def quadratic_sigma_function(sigma, lon, lat):
  """A test function for vertical differentiation w.r.t. sigma."""
  sigma, lon, lat = _broadcast(sigma, lon, lat)
  return sigma**2 * (1 + np.cos(lon) * np.cos(lat))


def quadratic_sigma_derivative(sigma, lon, lat):
  """The derivative of `quadratic_sigma_function` with respect to `sigma`."""
  sigma, lon, lat = _broadcast(sigma, lon, lat)
  return 2 * sigma * (1 + np.cos(lon) * np.cos(lat))


def quadratic_sigma_integral(sigma, lon, lat):
  """The indefinite integral of `quadratic_sigma_function` wrt `sigma`."""
  sigma, lon, lat = _broadcast(sigma, lon, lat)
  return sigma**3 / 3 * (1 + np.cos(lon) * np.cos(lat))


def exponential_sigma_function(sigma, lon, lat):
  """A test function for vertical differentiation w.r.t. sigma."""
  sigma, lon, lat = _broadcast(sigma, lon, lat)
  return np.exp(sigma) * np.cos(lon) * np.sin(lat)


def exponential_sigma_integral(sigma, lon, lat):
  """The indefinite integral of `exponential_sigma_function` wrt `sigma`."""
  sigma, lon, lat = _broadcast(sigma, lon, lat)
  return np.exp(sigma) * np.cos(lon) * np.sin(lat)

exponential_sigma_derivative = exponential_sigma_function


# pylint: enable=unbalanced-tuple-unpacking


def _sigma_test_cases():
  return (
      dict(
          testcase_name='QuadraticSigma',
          test_function=quadratic_sigma_function,
          derivative_function=quadratic_sigma_derivative,
          integral_function=quadratic_sigma_integral,
          layers=np.array([10, 20, 40, 80, 160, 320]),
          grid_resolution=8,
      ),
      dict(
          testcase_name='ExponentialSigma',
          test_function=exponential_sigma_function,
          derivative_function=exponential_sigma_derivative,
          integral_function=exponential_sigma_integral,
          layers=np.array([10, 20, 40, 80, 160]),
          grid_resolution=16,
      ),
  )


def _pressure_test_cases():
  return (
      dict(
          testcase_name='Quadratic',
          test_function=quadratic_function,
          integral_function=quadratic_integral,
          layers=np.array([10, 20, 40, 80, 160, 320]),
          grid_resolution=8,
      ),
      dict(
          testcase_name='Exponential',
          test_function=exponential_function,
          integral_function=exponential_integral,
          layers=np.array([10, 20, 40, 80, 160]),
          grid_resolution=16,
      ),
  )


def _test_error_scaling(layers, errors, error_scaling):
  """Checks that `errors` scales with `layers` according to `error_scaling`."""
  log_error_ratios = np.diff(np.log(errors))
  log_expected_ratios = np.diff(np.log(error_scaling(layers)))
  np.testing.assert_allclose(log_error_ratios, log_expected_ratios, atol=0.1)


class HybridCoordinatesTest(parameterized.TestCase):

  def test_initialization_raises_on_unequal_lengths(self):
    with self.assertRaisesWithLiteralMatch(
        ValueError,
        'Expected `a_boundaries` and `b_boundaries` to have the same length, '
        'got 2 and 3.',
    ):
      hybrid_coordinates.HybridCoordinates(
          a_boundaries=np.array([1, 2]),
          b_boundaries=np.array([1, 2, 3]),
      )

  def test_from_dimensionless_coefficients(self):
    a_coeffs = np.array([0.0, 0.1, 0.2])
    b_coeffs = np.array([0.5, 0.6, 0.7])
    p0 = 1000.0
    levels = hybrid_coordinates.HybridCoordinates.from_coefficients(
        a_coeffs, b_coeffs, p0
    )
    np.testing.assert_allclose(levels.a_boundaries, a_coeffs * p0)
    np.testing.assert_allclose(levels.b_boundaries, b_coeffs)

  def test_analytic_levels(self):
    n_levels = 10
    p_top = 10.0
    p0 = 1000.0
    levels = hybrid_coordinates.HybridCoordinates.analytic_levels(
        n_levels=n_levels, p_top=p_top, p0=p0
    )
    self.assertLen(levels.a_boundaries, n_levels + 1)
    self.assertLen(levels.b_boundaries, n_levels + 1)
    # Check boundary conditions
    self.assertAlmostEqual(levels.a_boundaries[0], p_top)
    self.assertAlmostEqual(levels.b_boundaries[0], 0.0)
    self.assertAlmostEqual(levels.a_boundaries[-1], 0.0)
    self.assertAlmostEqual(levels.b_boundaries[-1], 1.0)

  @parameterized.named_parameters(
      dict(
          testcase_name='analytic_defaults',
          levels=hybrid_coordinates.HybridCoordinates.analytic_levels(32),
          expected_range=(600.0, 700.0),
      ),
      dict(
          testcase_name='ecmwf137',
          levels=hybrid_coordinates.HybridCoordinates.ECMWF137(),
          expected_range=(200.0, 320.0),
      ),
      dict(
          testcase_name='sigma_like',
          levels=hybrid_coordinates.HybridCoordinates.from_sigma_levels(
              sigma_coordinates.SigmaCoordinates.equidistant(8)
          ),
          expected_range=(0.0, 0.0),
      ),
  )
  def test_minimum_surface_pressure(self, levels, expected_range):
    """Layers are all positive exactly above `minimum_surface_pressure`."""
    minimum = levels.minimum_surface_pressure
    low, high = expected_range
    self.assertGreaterEqual(minimum, low)
    self.assertLessEqual(minimum, high)
    self.assertTrue((levels.layer_thickness(minimum + 1.0) > 0).all())
    if minimum > 0:
      self.assertTrue((levels.layer_thickness(minimum - 1.0) <= 0).any())

  def test_minimum_surface_pressure_rejects_invalid_layers(self):
    """Layers that no surface pressure can make positive are an error."""
    with self.subTest('decreasing B'):
      with self.assertRaisesRegex(ValueError, 'non-decreasing'):
        _ = hybrid_coordinates.HybridCoordinates(
            a_boundaries=np.array([0.0, 100.0, 0.0]),
            b_boundaries=np.array([0.0, 0.6, 0.5]),
        ).minimum_surface_pressure
    with self.subTest('pure pressure layer without thickness'):
      with self.assertRaisesRegex(ValueError, 'positive'):
        _ = hybrid_coordinates.HybridCoordinates(
            a_boundaries=np.array([0.0, 100.0, 100.0, 0.0]),
            b_boundaries=np.array([0.0, 0.0, 0.0, 1.0]),
        ).minimum_surface_pressure

  def test_ecmwf137_interpolated_with_model_top(self):
    """`p_top` drops the ECMWF interfaces above it before interpolating."""
    levels = hybrid_coordinates.HybridCoordinates.ecmwf137_interpolated(
        32, p_top=10.0
    )
    self.assertEqual(levels.layers, 32)
    # the top interface is the first ECMWF interface at or below 10 hPa
    # (for a standard surface pressure), and is a pure pressure level
    self.assertGreaterEqual(levels.a_boundaries[0], 10.0)
    self.assertLess(levels.a_boundaries[0], 12.0)
    self.assertEqual(levels.b_boundaries[0], 0.0)
    self.assertEqual(levels.b_boundaries[-1], 1.0)
    self.assertTrue((levels.layer_thickness(1013.25) > 0).all())
    default = hybrid_coordinates.HybridCoordinates.ecmwf137_interpolated(32)
    self.assertEqual(default.a_boundaries[0], 0.0)

  def test_from_sigma_levels(self):
    sigma_levels = sigma_coordinates.SigmaCoordinates.equidistant(10)
    hybrid_levels = hybrid_coordinates.HybridCoordinates.from_sigma_levels(
        sigma_levels
    )
    np.testing.assert_allclose(hybrid_levels.a_boundaries, 0.0)
    np.testing.assert_allclose(
        hybrid_levels.b_boundaries, sigma_levels.boundaries
    )

  @parameterized.named_parameters(*_pressure_test_cases())
  def test_cumulative_integral_over_pressure_downward(
      self, test_function, integral_function, layers, grid_resolution, **_
  ):
    """Tests `cumulative_integral_over_pressure` in the downward direction."""
    grid = spherical_harmonic.Grid.with_wavenumbers(grid_resolution)
    lon, lat = np.meshgrid(grid.nodal_axes[0], grid.nodal_axes[1])
    surface_pressure = 1000.0 + 100 * np.cos(lon) * np.cos(lat)
    total_errors = []
    expected_integral, computed_integral = None, None  # make pytype happy.
    for nlayers in layers:
      levels = hybrid_coordinates.HybridCoordinates.analytic_levels(nlayers)
      centers = levels.pressure_centers(surface_pressure)
      boundaries = levels.pressure_boundaries(surface_pressure)
      x = test_function(centers, lon, lat)
      indefinite_integral = integral_function(boundaries, lon, lat)
      expected_integral = indefinite_integral[1:] - indefinite_integral[0]
      computed_integral = hybrid_coordinates.cumulative_integral_over_pressure(
          x, jnp.asarray(surface_pressure), levels
      )
      total_errors.append(
          np.abs(expected_integral[-1] - computed_integral[-1]).max()
      )
    with self.subTest('Convergence'):
      error_scaling = lambda l: 1 / l**2
      _test_error_scaling(layers, total_errors, error_scaling)
    with self.subTest('Accuracy'):
      np.testing.assert_allclose(
          expected_integral[-1], computed_integral[-1], rtol=1e-2
      )

  @parameterized.named_parameters(*_pressure_test_cases())
  def test_cumulative_integral_over_pressure_upward(
      self, test_function, integral_function, layers, grid_resolution, **_
  ):
    """Tests `cumulative_integral_over_pressure` in the upward direction."""
    grid = spherical_harmonic.Grid.with_wavenumbers(grid_resolution)
    lon, lat = np.meshgrid(grid.nodal_axes[0], grid.nodal_axes[1])
    surface_pressure = 1000.0 + 100 * np.cos(lon) * np.cos(lat)
    total_errors = []
    expected_integral, computed_integral = None, None  # make pytype happy.
    for nlayers in layers:
      levels = hybrid_coordinates.HybridCoordinates.analytic_levels(nlayers)
      centers = levels.pressure_centers(surface_pressure)
      boundaries = levels.pressure_boundaries(surface_pressure)
      x = test_function(centers, lon, lat)
      indefinite_integral = integral_function(boundaries, lon, lat)
      expected_integral = -(indefinite_integral[:-1] - indefinite_integral[-1])
      computed_integral = hybrid_coordinates.cumulative_integral_over_pressure(
          x, jnp.asarray(surface_pressure), levels, downward=False
      )
      total_errors.append(
          np.abs(expected_integral[0] - computed_integral[0]).max()
      )
    with self.subTest('Convergence'):
      error_scaling = lambda l: 1 / l**2
      _test_error_scaling(layers, total_errors, error_scaling)
    with self.subTest('Accuracy'):
      np.testing.assert_allclose(
          expected_integral[0], computed_integral[0], rtol=1e-2
      )

  @parameterized.named_parameters(*_pressure_test_cases())
  def test_integral_over_pressure(
      self, test_function, integral_function, layers, grid_resolution, **_
  ):
    """Tests `integral_over_pressure` converges to correct values."""
    grid = spherical_harmonic.Grid.with_wavenumbers(grid_resolution)
    lon, lat = np.meshgrid(grid.nodal_axes[0], grid.nodal_axes[1])
    surface_pressure = 1000.0 + 100 * np.cos(lon) * np.cos(lat)
    total_errors = []
    expected_integral, computed_integral = None, None  # make pytype happy.
    for nlayers in layers:
      levels = hybrid_coordinates.HybridCoordinates.analytic_levels(nlayers)
      centers = levels.pressure_centers(surface_pressure)
      boundaries = levels.pressure_boundaries(surface_pressure)
      x = test_function(centers, lon, lat)
      indefinite_integral = integral_function(boundaries, lon, lat)
      expected_integral = indefinite_integral[-1] - indefinite_integral[0]
      computed_integral = hybrid_coordinates.integral_over_pressure(
          x, jnp.asarray(surface_pressure), levels, keepdims=False
      )
      total_errors.append(
          np.abs(expected_integral - computed_integral).max()
      )
    with self.subTest('Convergence'):
      error_scaling = lambda l: 1 / l**2
      _test_error_scaling(layers, total_errors, error_scaling)
    with self.subTest('Accuracy'):
      np.testing.assert_allclose(
          expected_integral, computed_integral, rtol=1e-2
      )

  @parameterized.named_parameters(*_sigma_test_cases())
  def test_cumulative_integral_over_sigma(
      self, test_function, integral_function, layers, grid_resolution, **_
  ):
    """Tests `cumulative_integral_over_sigma` converges to correct values."""
    grid = spherical_harmonic.Grid.with_wavenumbers(grid_resolution)
    lon, lat = grid.nodal_axes
    total_errors = []
    expected_integral, computed_integral = None, None  # make pytype happy.
    for nlayers in layers:
      levels = hybrid_coordinates.HybridCoordinates.analytic_levels(
          nlayers, stretch_exponent=1.0, sigma_exponent=1.0)
      centers = levels.b_centers
      boundaries = levels.b_boundaries
      x = test_function(centers, lon, lat)
      indefinite_integral = integral_function(boundaries, lon, lat)
      expected_integral = indefinite_integral[1:] - indefinite_integral[0]
      computed_integral = hybrid_coordinates.cumulative_integral_over_sigma(
          x, levels
      )
      total_errors.append(
          np.abs(expected_integral[-1] - computed_integral[-1]).max()
      )
    with self.subTest('Convergence'):
      error_scaling = lambda l: 1 / l**2
      _test_error_scaling(layers, total_errors, error_scaling)
    with self.subTest('Accuracy'):
      np.testing.assert_allclose(
          expected_integral[-1], computed_integral[-1], rtol=1e-2
      )

  @parameterized.named_parameters(*_sigma_test_cases())
  def test_integral_over_sigma(
      self, test_function, integral_function, layers, grid_resolution, **_
  ):
    """Tests `integral_over_sigma` converges to correct values."""
    grid = spherical_harmonic.Grid.with_wavenumbers(grid_resolution)
    lon, lat = grid.nodal_axes
    total_errors = []
    expected_integral, computed_integral = None, None  # make pytype happy.
    for nlayers in layers:
      levels = hybrid_coordinates.HybridCoordinates.analytic_levels(
          nlayers, stretch_exponent=1.0, sigma_exponent=1.0)
      centers = levels.b_centers
      boundaries = levels.b_boundaries
      x = test_function(centers, lon, lat)
      indefinite_integral = integral_function(boundaries, lon, lat)
      expected_integral = indefinite_integral[-1] - indefinite_integral[0]
      computed_integral = hybrid_coordinates.integral_over_sigma(
          x, levels, keepdims=False
      )
      total_errors.append(
          np.abs(expected_integral - computed_integral).max()
      )
    with self.subTest('Convergence'):
      error_scaling = lambda l: 1 / l**2
      _test_error_scaling(layers, total_errors, error_scaling)
    with self.subTest('Accuracy'):
      np.testing.assert_allclose(
          expected_integral, computed_integral, rtol=1e-2
      )

  @parameterized.named_parameters(*_sigma_test_cases())
  def test_centered_difference(
      self, test_function, derivative_function, layers, grid_resolution, **_
  ):
    """Tests `centered_difference` against the closed form derivative."""
    grid = spherical_harmonic.Grid.with_wavenumbers(grid_resolution)
    lon, lat = grid.nodal_axes
    # Note that we only test accuracy for derivatives at the finest resolution.
    levels = hybrid_coordinates.HybridCoordinates.analytic_levels(
        layers[-1], sigma_exponent=1.0, stretch_exponent=1.0
    )
    centers = levels.b_centers
    boundaries = levels.b_boundaries[1:-1]
    x = test_function(centers, lon, lat)
    expected_derivative = derivative_function(boundaries, lon, lat)
    computed_derivative = hybrid_coordinates.centered_difference(x, levels)
    np.testing.assert_allclose(
        expected_derivative, computed_derivative, atol=1e-3
    )


class SpatialHybridLevelsTest(absltest.TestCase):

  def test_from_uniform(self):
    levels = hybrid_coordinates.HybridCoordinates.ecmwf137_interpolated(8)
    spatial = hybrid_coordinates.SpatialHybridLevels.from_uniform(levels)
    surface_pressure = np.linspace(600, 1000, 12).reshape(1, 4, 3)
    x = np.random.RandomState(0).normal(size=(8, 4, 3))
    self.assertEqual(spatial.layers, 8)
    for name in ('pressure_boundaries', 'pressure_centers', 'layer_thickness'):
      with self.subTest(name):
        np.testing.assert_allclose(
            getattr(spatial, name)(surface_pressure),
            getattr(levels, name)(surface_pressure),
            rtol=1e-5,
        )
    for fn in (
        hybrid_coordinates.integral_over_pressure,
        hybrid_coordinates.cumulative_integral_over_pressure,
    ):
      with self.subTest(fn.__name__):
        np.testing.assert_allclose(
            fn(x, surface_pressure, spatial),
            fn(x, surface_pressure, levels),
            rtol=1e-4,
        )

  def test_from_modal_parameters(self):
    """Gradients match closed-form derivatives of a nonlinear function."""
    grid = spherical_harmonic.Grid.with_wavenumbers(21)
    lon, sin_lat = grid.nodal_mesh
    cos_lat = np.sqrt(1 - sin_lat**2)
    # q = cos(lat) sin(lon), cos(lat) ∇q = (cos(lat) cos(lon),
    #                                       -cos(lat) sin(lat) sin(lon))
    q = cos_lat * np.sin(lon)
    cos_lat_grad_q = (cos_lat * np.cos(lon), -cos_lat * sin_lat * np.sin(lon))
    weights = np.array([0.0, 1.0, 0.0])[:, np.newaxis, np.newaxis]

    def coefficients_fn(params):
      return (
          100 * weights * jnp.exp(params['q']),
          0.5 * weights * params['q'] ** 2,
      )

    levels = hybrid_coordinates.SpatialHybridLevels.from_modal_parameters(
        coefficients_fn, {'q': grid.to_modal(q)}, grid
    )
    levels = levels.scale_pressure(2.0)
    self.assertEqual(levels.layers, 2)
    kwargs = dict(rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(
        levels.a_boundaries, 200 * weights * np.exp(q), **kwargs
    )
    np.testing.assert_allclose(
        levels.b_boundaries, 0.5 * weights * q**2, atol=1e-5
    )
    surface_pressure = 1000.0
    actual = levels.cos_lat_grad_pressure(surface_pressure)
    for i in range(2):
      expected = (
          weights
          * (200 * np.exp(q) + surface_pressure * q)
          * cos_lat_grad_q[i]
      )
      np.testing.assert_allclose(actual[i], expected, rtol=1e-4, atol=1e-2)


if __name__ == '__main__':
  absltest.main()
