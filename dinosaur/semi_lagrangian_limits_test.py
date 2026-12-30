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

"""Tests for semi_lagrangian_limits."""

import dataclasses
from unittest import mock

from absl.testing import absltest
from dinosaur import coordinate_systems
from dinosaur import hybrid_coordinates
from dinosaur import primitive_equations
from dinosaur import primitive_equations_states
from dinosaur import scales
from dinosaur import semi_lagrangian
from dinosaur import semi_lagrangian_limits
from dinosaur import sigma_coordinates
from dinosaur import spherical_harmonic
from dinosaur import units
from dinosaur import xarray_utils
import jax.numpy as jnp
import numpy as np

s_units = scales.units


def _minutes(physics_specs, minutes):
  return float(physics_specs.nondimensionalize(minutes * s_units.minute))


def _hybrid_setup(levels):
  """An equation and a state on `levels`."""
  specs = units.SimUnits.from_si()
  coords = coordinate_systems.CoordinateSystem(
      spherical_harmonic.Grid.T21(), levels
  )
  init_fn, aux_features = primitive_equations_states.steady_state_jw(
      coords, specs
  )
  orography = primitive_equations.truncated_modal_orography(
      aux_features[xarray_utils.OROGRAPHY], coords
  )
  ref_temps = aux_features[xarray_utils.REF_TEMP_KEY]
  equation = primitive_equations.SemiLagrangianPrimitiveEquationsHybrid(
      ref_temps, orography, coords, specs
  )
  return equation, init_fn(), ref_temps, orography


def _uniform_flow(equation, wind, pressure_velocity, boundaries):
  """Wind and, away from the top and bottom, vertical velocity as given."""
  specs, coords = equation.physics_specs, equation.coords
  layers = coords.vertical.layers
  shape = (layers,) + coords.horizontal.nodal_shape
  v = specs.nondimensionalize(wind * s_units.m / s_units.s)
  rate = specs.nondimensionalize(pressure_velocity * 1e-5 / s_units.s)
  profile = np.minimum(1, np.minimum(boundaries / 0.3, (1 - boundaries) / 0.1))
  sigma_dot = jnp.asarray(
      rate * np.broadcast_to(profile, shape[1:] + (layers + 1,)).T, jnp.float32
  ).swapaxes(1, 2)
  v = jnp.full(shape, v, jnp.float32)
  return primitive_equations.NodalVelocities(
      u=jnp.zeros_like(v),
      v=v,
      sigma_dot=sigma_dot,
      u_mean=jnp.zeros_like(v[:1]),
      v_mean=v[:1],
  )


class SemiLagrangianLimitsTest(absltest.TestCase):

  def test_limits_from_speeds(self):
    hybrid = hybrid_coordinates.HybridCoordinates.ecmwf137_interpolated(
        32, p_top=10.0
    )
    equation, _, ref_temps, orography = _hybrid_setup(hybrid)
    specs, grid = equation.physics_specs, equation.coords.horizontal
    dt = _minutes(specs, 180)
    speeds = dict(
        max_meridional_wind=100 * s_units.m / s_units.s,
        max_pressure_velocity=4 * s_units.Pa / s_units.s,
    )
    # 100 m/s for 3 h are 1080 km, and rows are 5.5 degrees or 616 km apart.
    # 4 Pa/s for 3 h are 432 hPa.
    limits = semi_lagrangian_limits.limits_for_speeds(equation, dt, **speeds)
    self.assertEqual(limits['max_lat_shift'], 2)
    pressure = 1000 * equation._reference_vertical_nodes.centers
    crossed = max(
        ((pressure < p) & (pressure > p - 432)).sum()
        for p in pressure[(pressure > 300) & (pressure < 900)]
    )
    self.assertBetween(limits['max_vertical_shift'], crossed, crossed + 2)

    sigma_equation = primitive_equations.SemiLagrangianPrimitiveEquations(
        np.full(10, 288.0) * specs.nondimensionalize(1 * s_units.degK),
        orography,
        coordinate_systems.CoordinateSystem(
            grid, sigma_coordinates.SigmaCoordinates.equidistant(10)
        ),
        specs,
    )
    for sign in (1, -1):
      limits = semi_lagrangian_limits.limits_for_speeds(
          sigma_equation, sign * dt, **speeds
      )
      # 0.432 in units of layers with a thickness of 0.1, rounded up.
      self.assertEqual(limits, dict(max_lat_shift=2, max_vertical_shift=5))
    for kwargs in [
        dict(max_pressure_velocity=5 * s_units.m / s_units.s),
        dict(max_meridional_wind=150.0),
        dict(max_meridional_wind=-1 * s_units.m / s_units.s),
    ]:
      with self.subTest(kwargs=str(kwargs)):
        with self.assertRaises(ValueError):
          semi_lagrangian_limits.limits_for_speeds(equation, dt, **kwargs)

  def test_default_limits_are_in_cells(self):
    for num_levels, expected in [(32, 6), (64, 13)]:
      with self.subTest(num_levels=num_levels):
        levels = hybrid_coordinates.HybridCoordinates.ecmwf137_interpolated(
            num_levels, p_top=10.0
        )
        equation, _, _, _ = _hybrid_setup(levels)
        self.assertEqual(equation.max_lat_shift, 2)
        self.assertEqual(
            primitive_equations.resolve_max_vertical_shift(equation), expected
        )
        changed = dataclasses.replace(
            equation, max_lat_shift=1, max_vertical_shift=None
        )
        self.assertEqual(changed.max_lat_shift, 1)
        self.assertIsNone(
            primitive_equations.resolve_max_vertical_shift(changed)
        )
        # 'auto' follows the levels.
        coarse, _, ref_temps, _ = _hybrid_setup(
            hybrid_coordinates.HybridCoordinates.ecmwf137_interpolated(
                8, p_top=10.0
            )
        )
        changed = dataclasses.replace(
            equation, coords=coarse.coords, reference_temperature=ref_temps
        )
        self.assertEqual(
            primitive_equations.resolve_max_vertical_shift(changed),
            primitive_equations.resolve_max_vertical_shift(coarse),
        )

  def test_displacements(self):
    levels = hybrid_coordinates.HybridCoordinates.ecmwf137_interpolated(
        8, p_top=10.0
    )
    equation, state, _, _ = _hybrid_setup(levels)
    dt = _minutes(equation.physics_specs, 360)
    limits = semi_lagrangian_limits.limits_for_speeds(
        equation,
        dt,
        max_meridional_wind=100 * s_units.m / s_units.s,
        max_pressure_velocity=5 * s_units.Pa / s_units.s,
    )
    limited = dataclasses.replace(equation, **limits)
    boundaries = equation._reference_vertical_nodes.boundaries
    for wind, omega, is_clamped in [(100, 5, False), (250, 25, True)]:
      with self.subTest(wind=wind):
        flow = _uniform_flow(equation, wind, omega, boundaries)
        with mock.patch.object(
            type(equation), 'nodal_velocities', return_value=flow
        ):
          result = semi_lagrangian_limits.displacements(
              limited, state, dt
          )
          unlimited = semi_lagrangian_limits.displacements(
              dataclasses.replace(
                  equation, max_lat_shift=None, max_vertical_shift=None
              ),
              state,
              dt,
          )
        # Rows are 5.5 degrees or 616 km apart. Some trajectories end at a pole.
        rows = wind * 6 * 3.6 / 616
        self.assertBetween(float(result['lat']), 0.8 * rows, rows)
        self.assertEqual(result['vertical'].shape, (8,))
        self.assertEqual(result['lat_limit'], limits['max_lat_shift'])
        self.assertEqual(result['vertical_limit'], limits['max_vertical_shift'])
        for name in ('lat', 'vertical'):
          self.assertEqual(
              float(result[f'{name}_clamped_fraction']) > 0, is_clamped
          )
          beyond = result[name].max() > result[f'{name}_limit']
          self.assertEqual(bool(beyond), is_clamped)
        self.assertEqual(set(unlimited), {'lat', 'vertical'})

  def test_compares_displacements_with_the_limits(self):
    grid = spherical_harmonic.Grid.T21()
    centers = (np.arange(8) + 0.5) / 8
    lon, sin_lat = np.broadcast_arrays(*grid.nodal_mesh, np.ones((8, 1, 1)))[:2]
    lat, sigma = np.arcsin(sin_lat), centers[:, None, None] * np.ones_like(lon)
    row = np.diff(grid.latitudes).min()
    # A quarter of the points come from 2.5 rows and 2.5 levels further.
    moved = np.arange(lon.shape[1]) % 4 == 0
    moved = moved[:, None] & np.ones(lon.shape, bool)
    lat = np.where(moved, lat - 2.5 * row * np.sign(lat), lat)
    sigma = np.where(moved & (sigma < 0.5), sigma + 2.5 / 8, sigma)
    departure = semi_lagrangian.DeparturePoints(
        semi_lagrangian.lon_lat_to_cartesian(lon, jnp.sin(lat)),
        jnp.asarray(sigma, jnp.float32),
    )
    for shift, expected in [(1, 1), (3, 0)]:
      with self.subTest(shift=shift):
        result = semi_lagrangian_limits._in_cells(
            departure, grid, centers, shift, shift
        )
        self.assertAlmostEqual(
            float(result['lat_clamped_fraction']), expected / 4, places=5
        )
        self.assertAlmostEqual(
            float(result['vertical_clamped_fraction']), expected / 8, places=5
        )
        self.assertBetween(float(result['lat']), 2.4, 2.5)
        np.testing.assert_allclose(
            result['vertical'], [2.5] * 4 + [0] * 4, atol=1e-5
        )


if __name__ == '__main__':
  absltest.main()
