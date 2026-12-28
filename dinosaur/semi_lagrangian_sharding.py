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

"""Sharded grids for semi-Lagrangian interpolation: meshes and halo exchanges.

If a grid is split over the devices of a mesh with axes 'z', 'x' and 'y', each
of them interpolates at its own arrival points, in a `shard_map`. It gets the
values within the windows of these points from the other devices, with the
functions `gather_longitude_and_lat_halo` and `gather_level_halo`.
"""

from __future__ import annotations

from dinosaur import lagrange_interpolation
from dinosaur import spherical_harmonic
import jax
from jax import lax
import jax.numpy as jnp


def spatial_mesh(
    grid: spherical_harmonic.Grid,
) -> jax.sharding.Mesh | None:
  """Returns the grid's mesh if it shards a spatial axis, else None.

  A mesh with every spatial axis of size 1 (e.g. one that only has a 'batch'
  or 'ensemble' axis to spread members over devices) does not shard the
  interpolation, which then runs as on a single device.
  """
  mesh = grid.spmd_mesh
  return mesh if spherical_harmonic.has_spatial_sharding(mesh) else None


def level_shards(mesh: jax.sharding.Mesh | None) -> int:
  """Number of shards along the mesh's vertical axis 'z' (1 if it has none)."""
  return mesh.shape['z'] if mesh is not None and 'z' in mesh.axis_names else 1


def shard_map(f, mesh: jax.sharding.Mesh, in_specs, out_specs, **kwargs):
  """`jax.shard_map` of `f`, manual over the spatial axes of `mesh` only.

  Any other axis of the mesh (e.g. 'batch') is left to automatic sharding,
  so `f` sees it as an ordinary array axis.
  """
  return jax.shard_map(
      f,
      mesh=mesh,
      in_specs=in_specs,
      out_specs=out_specs,
      axis_names=frozenset('zxy') & frozenset(mesh.axis_names),
      **kwargs,
  )


def pad_levels(x: jax.Array, axis: int, z_shards: int) -> jax.Array:
  """Repeats the last level until the levels are divisible by `z_shards`."""
  padding = -x.shape[axis] % z_shards
  if not padding:
    return x
  pad_width = [(0, 0)] * x.ndim
  pad_width[axis] = (0, padding)
  return jnp.pad(x, pad_width, mode='edge')


def gather_longitude_and_lat_halo(
    x: jax.Array,
    grid: spherical_harmonic.Grid,
    max_lat_shift: int,
) -> tuple[jax.Array, int | jax.Array]:
  """All longitudes, and the latitudes that a device's queries can reach.

  Must be called inside a `shard_map` whose mesh has axes 'x' and 'y'. Longitude
  is not limited, so every device gets all longitudes, without nodal padding.
  Between devices along 'y', `max_lat_shift + HALO_WIDTH` rows are exchanged. If
  these don't fit in a shard, or the latitudes are padded, every device gets all
  latitudes instead.

  Args:
    x: the device's block [..., longitude, latitude].
    grid: the (global) horizontal grid.
    max_lat_shift: limit on displacements, in latitude cells.

  Returns:
    The values [..., longitude_nodes, rows], and the row of the latitude axis
    with halos beyond the poles that is the first of these.
  """
  mesh = grid.spmd_mesh
  if mesh.shape['x'] > 1:
    x = lax.all_gather(x, 'x', axis=x.ndim - 2, tiled=True)
  f_x = x[..., : grid.longitude_nodes, :]
  n_lon = grid.longitude_nodes
  if n_lon % 2:
    raise ValueError(
        'cross-pole halos require an even number of longitude nodes; '
        f'got {n_lon}. Note that `Grid.with_wavenumbers` may produce odd '
        'longitude counts; the `Grid.T*` and `Grid.TL*` constructors do not.'
    )
  half_turn = n_lon // 2
  y_shards = mesh.shape['y']
  if y_shards == 1:
    return lagrange_interpolation.extend_with_pole_halo(f_x, grid), 0

  iy = lax.axis_index('y')
  ny_loc = f_x.shape[-1]
  pad_y = grid.nodal_padding[1]
  # The windows use `effective_window_shift`, so the halo must too.
  h_lat = (
      lagrange_interpolation.effective_window_shift(max_lat_shift)
      + lagrange_interpolation.HALO_WIDTH
  )
  if pad_y == 0 and ny_loc >= h_lat:
    perm_to_north = [(s, (s + 1) % y_shards) for s in range(y_shards)]
    perm_to_south = [(s, (s - 1) % y_shards) for s in range(y_shards)]
    recv_left = lax.ppermute(f_x[..., -h_lat:], 'y', perm=perm_to_north)
    recv_right = lax.ppermute(f_x[..., :h_lat], 'y', perm=perm_to_south)

    south_pole = jnp.roll(
        jnp.flip(f_x[..., : lagrange_interpolation.HALO_WIDTH], axis=-1),
        shift=half_turn,
        axis=-2,
    )
    north_pole = jnp.roll(
        jnp.flip(f_x[..., -lagrange_interpolation.HALO_WIDTH :], axis=-1),
        shift=half_turn,
        axis=-2,
    )
    zeros_pad = jnp.zeros(
        f_x.shape[:-1] + (h_lat - lagrange_interpolation.HALO_WIDTH,),
        dtype=f_x.dtype,
    )
    pole_left = jnp.concatenate([zeros_pad, south_pole], axis=-1)
    pole_right = jnp.concatenate([north_pole, zeros_pad], axis=-1)

    left_halo = jnp.where(iy == 0, pole_left, recv_left)
    right_halo = jnp.where(iy == y_shards - 1, pole_right, recv_right)
    f_xy_buf = jnp.concatenate([left_halo, f_x, right_halo], axis=-1)
    buf_lat_origin = lagrange_interpolation.HALO_WIDTH + iy * ny_loc - h_lat
    return f_xy_buf, buf_lat_origin

  f_all_y = lax.all_gather(f_x, 'y', axis=-1, tiled=True)
  return lagrange_interpolation.extend_with_pole_halo(f_all_y, grid), 0


def gather_level_halo(
    f_xy_buf: jax.Array,
    *,
    z_shards: int,
    n_src: int,
    n_src_padded: int,
    n_query: int,
    max_vertical_shift: int,
) -> tuple[jax.Array, int | jax.Array]:
  """The levels that a device's queries can reach.

  Must be called inside a `shard_map` whose mesh has axis 'z' if there are
  several `z_shards`. If every query is at the arrival level of a source level,
  neighbouring devices exchange `max(1, max_vertical_shift) + 2` levels. The
  exchange is cyclic, so the first and the last device also get levels from the
  opposite end, which no query reaches. If the halo doesn't fit in a shard, or
  the source levels are padded or not those of the queries, every device gets
  all levels instead.

  Args:
    f_xy_buf: the device's block [channel, level, ...].
    z_shards: number of shards along 'z'.
    n_src: number of source levels.
    n_src_padded: number of source levels including padding.
    n_query: number of query levels.
    max_vertical_shift: limit on displacements, in levels.

  Returns:
    The values, and the source level that is the first of these.
  """
  if z_shards == 1:
    return f_xy_buf[:, :n_src], 0
  iz = lax.axis_index('z')
  l_src_loc = f_xy_buf.shape[1]
  h_z = lagrange_interpolation.effective_window_shift(max_vertical_shift) + 2
  if n_src == n_query and n_src == n_src_padded and l_src_loc >= h_z:
    perm_down = [(s, (s + 1) % z_shards) for s in range(z_shards)]
    perm_up = [(s, (s - 1) % z_shards) for s in range(z_shards)]
    top_halo = lax.ppermute(f_xy_buf[:, -h_z:, :, :], 'z', perm=perm_down)
    bot_halo = lax.ppermute(f_xy_buf[:, :h_z, :, :], 'z', perm=perm_up)
    f_xyz_buf = jnp.concatenate([top_halo, f_xy_buf, bot_halo], axis=1)
    return f_xyz_buf, iz * l_src_loc - h_z
  f_xyz_buf = lax.all_gather(f_xy_buf, 'z', axis=1, tiled=True)[:, :n_src, :, :]
  return f_xyz_buf, 0
