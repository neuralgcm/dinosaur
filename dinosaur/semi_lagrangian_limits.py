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

"""Limits on the displacements of semi-Lagrangian transport, in grid cells.

Semi-Lagrangian equations clamp departure points that lie further than
`max_lat_shift` rows or `max_vertical_shift` levels from their arrival points,
without a warning. These functions help to choose both limits for a resolution
and time step, before running a model: `limits_for_speeds` from physical speeds,
and `displacements` from the winds of a state.
"""

from __future__ import annotations

import dataclasses

from dinosaur import lagrange_interpolation
from dinosaur import primitive_equations
from dinosaur import scales
from dinosaur import semi_lagrangian
from dinosaur import spherical_harmonic
from dinosaur import typing
import jax.numpy as jnp
import numpy as np

Quantity = typing.Quantity

_SemiLagrangianEquation = (
    primitive_equations.SemiLagrangianPrimitiveEquations
    | primitive_equations.SemiLagrangianPrimitiveEquationsHybrid
)


def limits_for_speeds(
    equation: _SemiLagrangianEquation,
    dt: float,
    max_meridional_wind: Quantity = 100 * scales.units('m/s'),
    max_pressure_velocity: Quantity = 10 * scales.units('Pa/s'),
) -> dict[str, int]:
  """Smallest limits that allow for the given speeds.

  Use `dataclasses.replace(equation, **limits_for_speeds(equation, dt))` to set
  them.

  Args:
    equation: the semi-Lagrangian equation, whose own limits are ignored.
    dt: time step, which must be known when tracing.
    max_meridional_wind: largest wind in latitude.
    max_pressure_velocity: largest vertical velocity at a surface pressure of
      1000 hPa. It decreases towards the top and bottom of the atmosphere (see
      `semi_lagrangian.default_max_vertical_shift`).

  Returns:
    `max_lat_shift` and `max_vertical_shift`, at least one cell each.
  """
  for speed, unit in [
      (max_meridional_wind, 'm/s'),
      (max_pressure_velocity, 'Pa/s'),
  ]:
    if not (isinstance(speed, Quantity) and speed.is_compatible_with(unit)):
      raise ValueError(f'expected a quantity in units like {unit}: {speed}')
    if not speed.magnitude > 0:
      raise ValueError(f'speeds must be positive: {speed}')
  dt = abs(float(dt))
  specs, grid = equation.physics_specs, equation.coords.horizontal
  # Sharded grids can have padding after the last latitude.
  spacing = np.diff(np.asarray(grid.latitudes)[: grid.latitude_nodes]).min()
  distance = specs.nondimensionalize(max_meridional_wind) * dt / grid.radius
  sigma_displacement = dt * specs.nondimensionalize(
      max_pressure_velocity / (1000 * scales.units.hPa)
  )
  centers = primitive_equations.transport_vertical_nodes(equation).centers
  return dict(
      max_lat_shift=max(1, int(np.ceil(distance / spacing - 1e-6))),
      max_vertical_shift=semi_lagrangian.default_max_vertical_shift(
          centers, sigma_displacement
      ),
  )


def displacements(
    equation: _SemiLagrangianEquation,
    state: primitive_equations.State,
    dt: float,
) -> dict[str, jnp.ndarray]:
  """Compares displacements in a time step with the equation's limits.

  Args:
    equation: the semi-Lagrangian equation, with its limits.
    state: state to take the winds from.
    dt: time step.

  Returns:
    A dictionary with

    - 'lat': largest displacement in latitude cells;
    - 'vertical': largest displacement in levels, for each arrival level;
    - 'lat_limit' and 'vertical_limit': the limits of the equation;
    - 'lat_clamped_fraction' and 'vertical_clamped_fraction': fractions of the
      points that the limits move.

    Entries of a limit that is None are left out.
  """
  unlimited = dataclasses.replace(
      equation,
      max_lat_shift=None,
      max_vertical_shift=None,
      interpolation_method='gather',
  )
  departure = unlimited.departure_points(unlimited.nodal_velocities(state), dt)
  return _in_cells(
      departure.full,
      equation.coords.horizontal,
      primitive_equations.transport_vertical_nodes(equation).centers,
      equation.max_lat_shift,
      primitive_equations.resolve_max_vertical_shift(equation),
      equation.interpolation_order,
  )


def _in_cells(
    departure: semi_lagrangian.DeparturePoints,
    grid: spherical_harmonic.Grid,
    centers: np.ndarray,
    max_lat_shift: int | None,
    max_vertical_shift: int | None,
    order: str = 'cubic',
) -> dict[str, jnp.ndarray]:
  """The results of `displacements`, from departure points without limits."""
  latitudes = np.asarray(grid.latitudes)[: grid.latitude_nodes]
  lat = jnp.arcsin(jnp.clip(departure.sin_lat, -1, 1))
  sigma = departure.sigma

  def cells(x, nodes, index):
    position = jnp.interp(x, jnp.asarray(nodes, x.dtype), np.arange(nodes.size))
    return jnp.abs(position - index)

  rows = cells(lat, latitudes, np.arange(lat.shape[-1]))
  # Padding after the last latitude does not count.
  rows = rows[..., : latitudes.size]
  num_levels = sigma.shape[0]
  levels = cells(
      sigma,
      np.asarray(centers),
      np.arange(num_levels)[:, np.newaxis, np.newaxis],
  )
  result = {'lat': rows.max(), 'vertical': levels.max(axis=(1, 2))}
  if max_lat_shift is not None:
    lo, hi = lagrange_interpolation.lat_clamp_bounds(
        grid, max_lat_shift, order, lat.dtype
    )
    clamped = ((lat < lo) | (lat > hi))[..., : latitudes.size]
    result['lat_limit'] = jnp.asarray(max_lat_shift)
    result['lat_clamped_fraction'] = jnp.mean(clamped)
  if max_vertical_shift is not None:
    lo, hi = lagrange_interpolation.level_clamp_bounds(
        centers, num_levels, max_vertical_shift, sigma.dtype
    )
    lo, hi = (x[:, jnp.newaxis, jnp.newaxis] for x in (lo, hi))
    # Departure points lie on or between the first and last layer centers.
    result['vertical_limit'] = jnp.asarray(max_vertical_shift)
    result['vertical_clamped_fraction'] = jnp.mean((sigma < lo) | (sigma > hi))
  return result
