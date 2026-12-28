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

"""Semi-Lagrangian interpolation by reading the stencil points directly.

This module clamps the queries to their windows and splits the work among the
devices of a mesh. The interpolation is in `lagrange_interpolation`.

If the grid is split over devices, each of them interpolates at its own arrival
points. For this it needs all longitudes, and the latitudes and levels that are
within the windows of these points, which it gets from the other devices.
Without limits, it needs everything.
"""

from dinosaur import lagrange_interpolation
from dinosaur import semi_lagrangian_matmul
from dinosaur import spherical_harmonic
from dinosaur import typing
import jax
import jax.numpy as jnp

Array = typing.Array
P = jax.sharding.PartitionSpec

# pylint: disable=protected-access


def _run(
    function,
    grid: spherical_harmonic.Grid,
    fields,
    queries,
    constants,
    lat_bounds,
    level_bounds,
    *,
    max_lat_shift: int | None,
    max_vertical_shift: int | None,
    vertical: bool = True,
):
  """Calls `function` with the arguments, on every device for its own part.

  Args:
    function: function of the next five arguments. Its results have the same
      shape as the first of the fields, except for the channels.
    grid: the horizontal grid.
    fields: list of [channel, level, lon, lat] arrays. The function gets a
      `lagrange_interpolation.SourceBuffer` instead of those that are split.
    queries: tuple of [level, lon, lat] arrays.
    constants: arrays that every device needs.
    lat_bounds: tuple of [lat] arrays, or None.
    level_bounds: tree of [level] arrays.
    max_lat_shift: limit of the displacements that `lat_bounds` ensures.
    max_vertical_shift: limit of the displacements that `level_bounds` ensures.
    vertical: whether there is vertical interpolation.
  """
  mesh = semi_lagrangian_matmul.spatial_mesh(grid)
  if mesh is None or queries[0].shape[1:] != grid.nodal_shape:
    return function(fields, queries, constants, lat_bounds, level_bounds)

  if max_lat_shift is None:
    max_lat_shift = grid.latitude_nodes
  num_levels = queries[0].shape[0]
  if max_vertical_shift is None:
    max_vertical_shift = num_levels
  z_shards = semi_lagrangian_matmul.mesh_z_shards(mesh) if num_levels > 1 else 1
  z_axis = 'z' if z_shards > 1 else None

  def pad(x, axis):
    size = semi_lagrangian_matmul._round_to_multiple(x.shape[axis], z_shards)
    return semi_lagrangian_matmul._edge_pad_levels(jnp.asarray(x), axis, size)

  def on_shard(fields, queries, *args):
    buffers = []
    for x, size in zip(fields, sizes):
      x, _, row = semi_lagrangian_matmul._gather_longitude_and_lat_halo(
          x, grid, max_lat_shift, mesh.shape['x']
      )
      level = None
      if vertical:
        x, _, level, _ = semi_lagrangian_matmul._gather_z_with_halo(
            x,
            z_shards=z_shards,
            n_src=size,
            n_src_padded=x.shape[1] * z_shards,
            n_query=num_levels,
            n_query_loc=queries[0].shape[0],
            max_vertical_shift=max_vertical_shift,
        )
        level = jnp.asarray(level)
      buffers.append(
          lagrange_interpolation.SourceBuffer(x, jnp.asarray(row), level)
      )
    return function(buffers, queries, *args)

  sizes = [x.shape[1] for x in fields]
  field_spec = P(None, z_axis, 'x', 'y')
  results = semi_lagrangian_matmul._shard_map(
      on_shard,
      mesh,
      in_specs=(
          field_spec,
          P(z_axis, 'x', 'y'),
          P(),
          P('y'),
          P(z_axis),
      ),
      out_specs=field_spec,
      # The interpolation has loops over arrays that start as zeros on every
      # device, which JAX would reject.
      check_vma=False,
  )(
      [pad(x, 1) for x in fields],
      tuple(pad(x, 0) for x in queries),
      jax.tree.map(jnp.asarray, constants),
      jax.tree.map(jnp.asarray, lat_bounds),
      jax.tree.map(lambda x: pad(x, 0), level_bounds),
  )
  return jax.tree.map(lambda x: x[:, :num_levels], results)


def _over_nodes(bounds):
  """Makes bounds of levels broadcastable to the queries."""
  return jax.tree.map(lambda x: x[:, jnp.newaxis, jnp.newaxis], bounds)


def interpolate_2d(
    fields: jax.Array,
    grid: spherical_harmonic.Grid,
    lon: jax.Array,
    sin_lat: jax.Array,
    *,
    order: str,
    limiter: str | None,
    max_lat_shift: int | None,
) -> jax.Array:
  """Interpolates [C, levels, nx, ny] `fields` at [levels, *points].

  Grid-aligned queries are clamped to the window of `max_lat_shift` (if not
  None), exactly as the 'matmul' method clamps them.
  """
  lat_bounds = None
  if max_lat_shift is not None and lon.shape[1:] == grid.nodal_shape:
    lat_bounds = lagrange_interpolation.lat_clamp_bounds(
        grid, max_lat_shift, order, sin_lat.dtype
    )

  def function(fields, queries, constants, lat_bounds, level_bounds):
    del constants, level_bounds  # not used
    (fields,) = fields

    def one_level(values, lon, sin_lat):
      source = values
      if isinstance(fields, lagrange_interpolation.SourceBuffer):
        source = fields._replace(values=values)
      return lagrange_interpolation.interpolate_2d_gather(
          source,
          grid,
          lon,
          sin_lat,
          order=order,
          limiter=limiter,
          lat_bounds=lat_bounds,
      )

    values = fields
    if isinstance(fields, lagrange_interpolation.SourceBuffer):
      values = fields.values
    return jax.vmap(one_level, in_axes=(1, 0, 0), out_axes=1)(values, *queries)

  return _run(
      function,
      grid,
      [fields],
      (lon, sin_lat),
      None,
      lat_bounds,
      None,
      max_lat_shift=max_lat_shift,
      max_vertical_shift=None,
      vertical=False,
  )


def interpolate_3d(
    fields: jax.Array,
    grid: spherical_harmonic.Grid,
    lon: jax.Array,
    sin_lat: jax.Array,
    sigma: jax.Array,
    sigma_nodes: Array,
    *,
    order: str,
    limiter_bound_reference: Array | None,
    max_lat_shift: int | None,
    max_vertical_shift: int | None,
    **kwargs,
) -> tuple[jax.Array, jax.Array | None]:
  """`lagrange_interpolation.interpolate_3d_gather` with clamped queries.

  Windowed queries are clamped exactly as the 'matmul' method clamps them.
  """
  lat_bounds = level_bounds = None
  if lagrange_interpolation.is_windowed_3d(
      lon, grid, max_lat_shift, max_vertical_shift
  ):
    lat_bounds = lagrange_interpolation.lat_clamp_bounds(
        grid, max_lat_shift, order, sin_lat.dtype
    )
    level_bounds = lagrange_interpolation.level_clamp_bounds(
        sigma_nodes, lon.shape[0], max_vertical_shift, sigma.dtype
    )
  else:
    max_lat_shift = max_vertical_shift = None

  def function(fields, queries, constants, lat_bounds, level_bounds):
    sigma_nodes, reference = constants
    return lagrange_interpolation.interpolate_3d_gather(
        *fields,
        grid,
        *queries,
        sigma_nodes,
        order=order,
        limiter_bound_reference=reference,
        lat_bounds=lat_bounds,
        sigma_bounds=_over_nodes(level_bounds),
        **kwargs,
    )

  return _run(
      function,
      grid,
      [fields],
      (lon, sin_lat, sigma),
      (sigma_nodes, limiter_bound_reference),
      lat_bounds,
      level_bounds,
      max_lat_shift=max_lat_shift,
      max_vertical_shift=max_vertical_shift,
  )


def interpolate_3d_wind_and_sigma_dot(
    wind: jax.Array,
    sigma_dot: jax.Array,
    grid: spherical_harmonic.Grid,
    lon: jax.Array,
    sin_lat: jax.Array,
    sigma: jax.Array,
    centers: Array,
    boundaries: Array,
    *,
    max_lat_shift: int | None,
    max_vertical_shift: int | None,
) -> tuple[jax.Array, jax.Array]:
  """Trilinear interpolation of [C, levels, ...] and [levels + 1, ...] fields.

  With both shifts given, the queries are clamped to the same windows as in
  `semi_lagrangian_matmul.interpolate_3d_wind_and_sigma_dot`.
  """
  lat_bounds, level_bounds = None, (None, None)
  if lagrange_interpolation.is_windowed_3d(
      lon, grid, max_lat_shift, max_vertical_shift
  ):
    lat_bounds, *level_bounds = (
        lagrange_interpolation.wind_sigma_dot_clamp_bounds(
            grid,
            lon,
            sin_lat,
            sigma,
            centers,
            boundaries,
            max_lat_shift,
            max_vertical_shift,
        )
    )
  else:
    max_lat_shift = max_vertical_shift = None

  def function(fields, queries, constants, lat_bounds, level_bounds):
    centers_bounds, boundaries_bounds = _over_nodes(level_bounds)
    wind, sigma_dot = (
        lagrange_interpolation.interpolate_3d_wind_and_sigma_dot_gather(
            *fields,
            grid,
            *queries,
            *constants,
            lat_bounds=lat_bounds,
            centers_bounds=centers_bounds,
            boundaries_bounds=boundaries_bounds,
        )
    )
    return wind, sigma_dot[jnp.newaxis]

  wind, sigma_dot = _run(
      function,
      grid,
      [wind, sigma_dot[jnp.newaxis]],
      (lon, sin_lat, sigma),
      (centers, boundaries),
      lat_bounds,
      tuple(level_bounds),
      max_lat_shift=max_lat_shift,
      max_vertical_shift=max_vertical_shift,
  )
  return wind, sigma_dot[0]
