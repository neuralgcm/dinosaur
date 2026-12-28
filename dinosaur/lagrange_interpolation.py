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

"""Lagrange interpolation stencils and gather kernels on the Gaussian grid.

The parts of `semi_lagrangian`'s interpolation that do not depend on how the
stencil values are read: the cross-pole halo extension of the latitude axis,
the horizontal and vertical Lagrange stencils (indices and weights) of a set
of query points, the clamp that limits grid-aligned queries to a window
around their arrival point, and the cell bounds of the quasi-monotone
limiter. It also holds the 'gather' kernels, which read the stencil values
with indexed gathers: the fast path on CPUs and GPUs.

`semi_lagrangian_matmul` implements the same interpolation with matrix
products, for TPUs. Both are the implementation of the
public API in `semi_lagrangian` and may change without notice.
"""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import functools
import math
from typing import Literal, NamedTuple

from dinosaur import jax_numpy_utils
from dinosaur import spherical_harmonic
from dinosaur import typing
import jax
from jax import lax
import jax.numpy as jnp
import numpy as np

Array = typing.Array

# All `einsum`s should be done at highest available precision.
einsum = functools.partial(jnp.einsum, precision=jax.lax.Precision.HIGHEST)

# Largest 1-D node/table axis whose lookup is done with a one-hot MXU dot (or a
# broadcast compare) instead of a scalar gather or `searchsorted`. The one-hot
# has one column per node, so this bounds its size.
ONE_HOT_LOOKUP_MAX_NODES = 512


def effective_window_shift(max_shift: int) -> int:
  """Window half-width actually used: a `max_shift` of 0 is treated as 1."""
  return max(1, max_shift)


# Clamping departures to the stencil windows.
#
# The 'matmul' interpolation builds each grid-aligned query's stencil inside a
# window around its arrival point; a stencil point outside that window would
# silently get no weight. Instead, whenever windows are in use (both backends,
# whenever the caller gives the shifts), the interpolation query is clamped
# into the window before its stencil is built: latitude and σ are limited so
# that the bracketing cell is at most `max(1, shift)` cells from the arrival
# cell, the displacement limit a CFL condition would impose. Every window of
# the 'matmul' paths (main, limiter bracketing cell, trilinear, level-blocked)
# contains the cells this allows, so with the clamp 'matmul' and 'gather'
# interpolate the same query and agree to rounding.
#
# The upper bound is one ulp (of the query dtype) below the first node beyond
# the window, which keeps the bracketing cell inside the window under every
# cell search (`searchsorted` and the TPU threshold one-hot alike) while the
# interpolated value is the window-edge value to rounding. The lower bound is
# the lowest node of the lowest allowed cell, whose cell search returns that
# cell. The clamp acts on latitude (after the arctan2 of sin_lat) and on σ
# inside the stencil builders, so every gather, matmul and fused path clamps
# the same query, and the bounds are static per arrival row/level (no table
# lookups or gathers in the per-query work).


def _next_below(x: np.ndarray, dtype: jnp.dtype) -> np.ndarray | jax.Array:
  """The largest `dtype` value strictly below each `x` (rounded to `dtype`)."""
  dtype = np.dtype(dtype)
  if dtype in (np.float16, np.float32, np.float64):
    return np.nextafter(x.astype(dtype), np.asarray(-np.inf, dtype))
  return jnp.nextafter(jnp.asarray(x, dtype), jnp.asarray(-jnp.inf, dtype))


def lat_clamp_bounds(
    grid: spherical_harmonic.Grid,
    max_lat_shift: int,
    order: str,
    dtype: jnp.dtype,
) -> tuple[np.ndarray | jax.Array, np.ndarray | jax.Array]:
  """Latitude (radians) clamp of grid-aligned queries, per arrival row.

  A query in nodal latitude column `j` arrives at Gaussian row
  `min(j, latitude_nodes - 1)` (padding columns map to the last physical row,
  as in `_arrival_lat_rows`), i.e. at row `a = j + HALO_WIDTH` of the
  halo-extended axis `φ_ext`. Its bracketing cell is limited to
  `[a - S, a + S]` (S = `max(1, max_lat_shift)`), intersected with the cells
  a stencil of `order` can use; so φ is clamped to
  `[φ_ext[lo_c], φ_ext[hi_c + 1])`. Physical latitudes never reach the halo
  cells beyond the poles, so near the poles only the equatorward bound acts.

  The limit is deliberately on the bracketing cell, not on the distance: the
  `2S + 1` allowed cells are `a - S ... a + S`, which is what lets every
  stencil window be a fixed set of rows around `a`. Cell `a` starts at the
  arrival node, so when the clamp acts the query may lie up to `S` cells from
  the arrival point towards lower latitudes but up to `S + 1` cells towards
  higher ones.

  Args:
    grid: the horizontal grid.
    max_lat_shift: window half-width in latitude rows (0 is treated as 1).
    order: horizontal interpolation order.
    dtype: dtype of the query latitudes.

  Returns:
    `(lo, hi)`, each of shape [grid.nodal_shape[1]] and dtype `dtype`.
  """
  phi_extended = latitude_halo_axis(grid)
  offsets = _stencil_offsets(order)
  c_min = -int(offsets[0])
  c_max = phi_extended.size - 1 - int(offsets[-1])
  shift = effective_window_shift(max_lat_shift)
  arrival = (
      np.minimum(np.arange(grid.nodal_shape[1]), grid.latitude_nodes - 1)
      + HALO_WIDTH
  )
  lo_cell = np.clip(arrival - shift, c_min, c_max)
  hi_cell = np.clip(arrival + shift, c_min, c_max)
  lo = phi_extended[lo_cell].astype(np.dtype(dtype))
  hi = _next_below(phi_extended[hi_cell + 1], dtype)
  return lo, hi


def _static_take(values: jax.Array, indices: np.ndarray) -> jax.Array:
  """`values[indices]` for static non-decreasing `indices`, without a gather.

  Built from static slices (runs of consecutive indices) and broadcasts (runs
  of a repeated index), so it lowers to slices and a concatenate on every
  backend.
  """
  pieces = []
  start = 0
  n = len(indices)
  while start < n:
    end = start + 1
    if end < n and indices[end] == indices[start]:
      while end < n and indices[end] == indices[start]:
        end += 1
      i0 = int(indices[start])
      pieces.append(jnp.broadcast_to(values[i0 : i0 + 1], (end - start,)))
    else:
      while end < n and indices[end] == indices[end - 1] + 1:
        end += 1
      i0 = int(indices[start])
      pieces.append(values[i0 : i0 + end - start])
    start = end
  return pieces[0] if len(pieces) == 1 else jnp.concatenate(pieces)


def level_clamp_bounds(
    nodes: Array,
    num_query_levels: int,
    max_vertical_shift: int,
    dtype: jnp.dtype,
) -> tuple[jax.Array, jax.Array]:
  """Vertical clamp of grid-aligned queries, per arrival level.

  Query level `q` arrives at node level `k = min(q, len(nodes) - 1)` (as in
  the 'matmul' windows). Its bracketing cell is limited to `[k - S, k + S]`
  (S = `max(1, max_vertical_shift)`), intersected with the `len(nodes) - 1`
  cells; so σ is clamped to `[nodes[lo_k], nodes[hi_k + 1])`, closed at the
  top when `hi_k + 1` is the last node (where σ is clipped anyway). The node
  values are those of `nodes` cast to `dtype`, as in the stencil builder.

  As in `lat_clamp_bounds` the limit is on the bracketing cell, which keeps
  the vertical windows a fixed set of levels around `k`: cell `k` starts at
  the arrival level, so a clamped query may lie up to `S` cells from it
  towards smaller σ but up to `S + 1` cells towards larger σ.

  Args:
    nodes: increasing vertical nodes, possibly traced.
    num_query_levels: number of query levels.
    max_vertical_shift: window half-width in levels (0 is treated as 1).
    dtype: dtype of the query σ.

  Returns:
    `(lo, hi)`, each of shape [num_query_levels].
  """
  nodes = lax.stop_gradient(jnp.asarray(nodes, dtype=dtype))
  n = nodes.shape[0]
  shift = effective_window_shift(max_vertical_shift)
  k = np.minimum(np.arange(num_query_levels), n - 1)
  lo_index = np.maximum(k - shift, 0)
  hi_index = np.minimum(k + shift + 1, n - 1)
  lo = _static_take(nodes, lo_index)
  hi = _static_take(nodes, hi_index)
  open_top = hi_index < n - 1
  if open_top.any():
    hi = jnp.where(open_top, jnp.nextafter(hi, jnp.full_like(hi, -jnp.inf)), hi)
  return lo, hi


def is_windowed_3d(
    lon: jax.Array,
    grid: spherical_harmonic.Grid,
    max_lat_shift: int | None,
    max_vertical_shift: int | None,
) -> bool:
  """Whether 3-D queries are grid-aligned with both windows given."""
  return (
      lon.ndim == 3
      and lon.shape[1:] == grid.nodal_shape
      and max_lat_shift is not None
      and max_vertical_shift is not None
  )


def target_platform(grid: spherical_harmonic.Grid) -> str:
  """Platform ('cpu', 'gpu' or 'tpu') the interpolation is compiled for.

  The method auto-selection and the TPU-specific layouts and memory budgets
  are chosen at trace time. The devices of the grid's mesh decide, when it
  has one: the program may be traced where the default backend is another
  platform (ahead-of-time lowering or export, a CPU host coordinating a TPU
  mesh). Without a mesh only the default backend is known at trace time
  (the arrays are tracers).
  """
  mesh = grid.spmd_mesh
  if isinstance(mesh, jax.sharding.Mesh):
    platforms = {device.platform for device in mesh.devices.flat}
    if len(platforms) == 1:
      return platforms.pop()
  return jax.default_backend()


def targets_tpu(grid: spherical_harmonic.Grid) -> bool:
  return target_platform(grid) == 'tpu'


#  =============================================================================
#  Stencils.
#  =============================================================================


def _lagrange_weights_tuple(
    x: Array, nodes: tuple[Array, ...]
) -> tuple[jnp.ndarray, ...]:
  """Computes Lagrange weights as a tuple, avoiding [..., S, S] tensors."""
  s = len(nodes)
  return tuple(
      math.prod(
          (x - nodes[j]) / (nodes[i] - nodes[j]) for j in range(s) if j != i
      )
      for i in range(s)
  )


def uniform_lagrange_weights(
    alpha: jax.Array, order: str
) -> tuple[jax.Array, ...]:
  """Closed-form Lagrange weights on unit-spaced nodes, `alpha` in [0, 1)."""
  if order == 'linear':
    return (1.0 - alpha, alpha)
  if order == 'cubic':
    am1 = alpha - 1.0
    am2 = alpha - 2.0
    ap1 = alpha + 1.0
    return (
        (-1.0 / 6.0) * alpha * am1 * am2,
        0.5 * ap1 * am1 * am2,
        -0.5 * ap1 * alpha * am2,
        (1.0 / 6.0) * ap1 * alpha * am1,
    )
  raise ValueError(f'unknown interpolation {order=}')


def _contract_stencil(
    values: Array, *weights: Array, platform: str
) -> jnp.ndarray:
  """Contracts gathered stencil values with per-dimension weights.

  Used by the 2-D gather interpolation, where `values` has one trailing axis
  per weight vector (the tensor-product stencil) and each `weights[k]` has
  shape [..., stencil_size_k]. The contraction is an einsum on CPU, whose
  dot_general operands are materialized: that is the fastest form on CPU
  (0.55✕ the fused form) but measurably slower on GPU, where a
  broadcast-multiply + reduce fuses with the producing gather and skips the
  materialization (1.15–1.20✕ isolated on A100 at T170/L32, and
  considerably more in a full model step, where the skipped
  materializations compound: 32.0 → 26.3 ms/step with linear vertical and
  58.4 → 33.3 ms/step with cubic on the 2-day ERA5 benchmark). The platform
  (`target_platform`) is known at trace time, so the form is picked per
  platform. The 3-D
  gather interpolation accumulates the vertical, longitude and latitude
  stencils level by level itself and does not use this function.
  """
  if platform == 'cpu':
    n = len(weights)
    letters = 'ijkl'[:n]
    operands = ','.join(f'...{c}' for c in letters)
    return einsum(f'{operands},...{letters}->...', *weights, values)
  return _contract_stencil_fused(values, *weights)


def _contract_stencil_fused(values: Array, *weights: Array) -> jnp.ndarray:
  """The gather-fusable form of `_contract_stencil` (any backend)."""
  n = len(weights)
  result = values
  for axis, w in enumerate(weights):
    # place the weight's stencil axis at the matching values axis, with
    # explicit size-1 axes on both sides so batch dimensions stay aligned.
    shape = w.shape[:-1] + (1,) * axis + (w.shape[-1],) + (1,) * (n - 1 - axis)
    result = result * w.reshape(shape)
  return result.sum(axis=tuple(range(-n, 0)))


HALO_WIDTH = 2  # supports stencils up to 4 points wide in latitude.


def latitude_halo_axis(grid: spherical_harmonic.Grid) -> np.ndarray:
  """Returns latitudes (radians) extended with `HALO_WIDTH` rows per pole.

  A point beyond the pole at "latitude" φ > π/2 corresponds to the physical
  location (π - φ, λ + π), so halo rows take coordinates mirrored about the
  pole. The extended axis is strictly increasing, which makes latitude (not
  its sine, which folds at the poles) the coordinate used for interpolation.
  """
  phi = grid.latitudes[: grid.latitude_nodes]
  if not np.all(np.diff(phi) > 0):
    raise ValueError('expected latitudes in increasing order')
  south = -np.pi - phi[HALO_WIDTH - 1 :: -1]
  north = np.pi - phi[: -HALO_WIDTH - 1 : -1]
  extended = np.concatenate([south, phi, north])
  if not np.all(np.diff(extended) > 0):
    # e.g. 'equiangular_with_poles' grids, whose mirrored halo coordinates
    # duplicate the pole nodes and would produce 0/0 Lagrange weights.
    raise ValueError(
        'halo-extended latitudes are not strictly increasing; grids with '
        'nodes at the poles are not supported'
    )
  return extended


def extend_with_pole_halo(field: Array, grid: spherical_harmonic.Grid) -> Array:
  """Appends `HALO_WIDTH` cross-pole halo rows on both latitude ends.

  Halo values are taken from the antipodal longitude (a roll by half the
  longitude nodes), which is exact for even numbers of longitude nodes. Only
  scalar fields (including Cartesian components of tangent vectors) may be
  extended this way; (u, v) wind components would need sign flips. Any nodal
  padding beyond `(longitude_nodes, latitude_nodes)` is stripped first.

  Args:
    field: array of shape [..., *grid.nodal_shape].
    grid: the horizontal grid.

  Returns:
    Array of shape [..., longitude_nodes, latitude_nodes + 2 * HALO_WIDTH].
  """
  num_lon = grid.longitude_nodes
  num_lat = grid.latitude_nodes
  if num_lon % 2:
    raise ValueError(
        'cross-pole halos require an even number of longitude nodes; '
        f'got {num_lon}. Note that `Grid.with_wavenumbers` may produce odd '
        'longitude counts; the `Grid.T*` and `Grid.TL*` constructors do not.'
    )
  phys = field[..., :num_lon, :num_lat]
  rolled = jnp.roll(phys, num_lon // 2, axis=-2)
  south = jnp.flip(rolled[..., :HALO_WIDTH], axis=-1)
  north = jnp.flip(rolled[..., -HALO_WIDTH:], axis=-1)
  return jnp.concatenate([south, phys, north], axis=-1)


class SourceBuffer(NamedTuple):
  """The part of the fields, with halos, that some queries need.

  Attributes:
    values: [channel, (level,) longitude, latitude] fields, with all longitudes,
      but maybe only some of the levels and of the latitudes of
      `extend_with_pole_halo`.
    row: first latitude of `extend_with_pole_halo` in the buffer, or None if it
      has all.
    level: first level in the buffer, or None if it has all.
  """

  values: jax.Array
  row: jax.Array | None = None
  level: jax.Array | None = None


def _source_buffer(
    fields: Array | SourceBuffer, grid: spherical_harmonic.Grid
) -> SourceBuffer:
  if isinstance(fields, SourceBuffer):
    return fields
  return SourceBuffer(extend_with_pole_halo(fields, grid))


def _relative_to(indices, first: jax.Array | None):
  """Indices into a buffer that starts at index `first`."""
  if first is None:
    return indices
  return tuple(i - first.astype(i.dtype) for i in indices)


def _stencil_offsets(order: str) -> np.ndarray:
  """Returns stencil offsets relative to the lower bracketing node."""
  if order == 'linear':
    return np.arange(2)
  elif order == 'cubic':
    return np.arange(-1, 3)
  else:
    raise ValueError(f'unknown interpolation {order=}')


def _searchsorted_right_minus_one(
    nodes_1d: jax.Array, x: jax.Array, is_tpu: bool
) -> jax.Array:
  """`searchsorted(nodes_1d, x, side='right') - 1` without `[..., 1]` tiles."""
  num_nodes = nodes_1d.shape[0]
  if num_nodes <= ONE_HOT_LOOKUP_MAX_NODES and (x.ndim <= 2 or is_tpu):
    return (x[..., jnp.newaxis] >= nodes_1d).sum(axis=-1, dtype=jnp.int32) - 1
  # Unrolled binary search, like `searchsorted(..., method='scan_unrolled')`, but
  # the first index is a scalar here: JAX looks up the same node for all queries,
  # which XLA spends seconds on constant folding.
  last = jnp.int32(num_nodes - 1)
  index = jnp.int32(0)
  for bit in reversed(range((num_nodes - 1).bit_length())):
    candidate = index + jnp.int32(2**bit)
    node = nodes_1d[jnp.minimum(candidate, last)]
    index = jnp.where((candidate <= last) & (x >= node), candidate, index)
  return jnp.where(x >= nodes_1d[0], index, -1)


def _tpu_step_diff_one_hot(
    x: jax.Array, thresholds_1d: jax.Array, dtype: jnp.dtype
) -> jax.Array:
  """Builds the exact 1-D cell one-hot from boolean threshold step diffs."""
  num_thresh = thresholds_1d.shape[0]
  if num_thresh == 0:
    return jnp.ones((*x.shape, 1), dtype=dtype)
  ge = x[..., jnp.newaxis] >= thresholds_1d
  if num_thresh == 1:
    oh_bool = jnp.concatenate([~ge, ge], axis=-1)
  else:
    oh_bool = jnp.concatenate(
        [~ge[..., :1], ge[..., :-1] & ~ge[..., 1:], ge[..., -1:]], axis=-1
    )
  return oh_bool.astype(dtype)


def latitude_cell_table(
    phi_extended: np.ndarray,
    order: str,
    include_linear_fractions: bool,
    dtype: jnp.dtype,
) -> np.ndarray:
  """Constants of the latitude stencil, one row per usable bracketing cell.

  The columns are (node, 1 / cell width, cell index) for 'linear' and (four
  nodes, four reciprocal Lagrange denominators, cell index[, 1 / cell width])
  for 'cubic' order.
  """
  offsets = _stencil_offsets(order)
  c_min = -int(offsets[0])
  c_max = phi_extended.size - 1 - int(offsets[-1])
  n_starts = c_max - c_min + 1
  # Round nodes to `dtype` before computing denominators so the precomputed
  # reciprocals match `phi - node` (partition of unity).
  nodes = phi_extended.astype(dtype).astype(np.float64)
  cell = np.arange(c_min, c_max + 1, dtype=np.float64)
  if order == 'linear':
    columns = [nodes[:-1], 1.0 / np.diff(nodes), cell]
  else:
    stencil = [nodes[a : a + n_starts] for a in range(4)]
    inv_den = [
        1.0 / math.prod(stencil[i] - stencil[j] for j in range(4) if j != i)
        for i in range(4)
    ]
    columns = [*stencil, *inv_den, cell]
    if include_linear_fractions:
      columns.append(1.0 / (stencil[2] - stencil[1]))
  return np.stack(columns, axis=-1)


def _tpu_lookup(x: jax.Array, thresholds: jax.Array, table: Array) -> jax.Array:
  """[column, ...] row of `table` for the interval that each `x` lies in."""
  one_hot = _tpu_step_diff_one_hot(x, thresholds, x.dtype)
  table = jnp.asarray(table, dtype=x.dtype)
  precision = jax_numpy_utils.resolve_dot_precision(
      None, one_hot, table, lhs_exact_in_bf16=True
  )
  return jnp.moveaxis(jnp.dot(one_hot, table, precision=precision), -1, 0)


class HorizontalStencil(NamedTuple):
  """Horizontal interpolation stencil, with one array per stencil point.

  The per-point tuples have 2 entries for 'linear' and 4 for 'cubic' order;
  every array has the shape of the queries. Keeping the stencil points in
  tuples (rather than a trailing stencil axis) avoids `[..., 4]` arrays.

  Attributes:
    lon_indices: per stencil point, longitude node indices (wrapped).
    lon_weights: per stencil point, interpolation weights along longitude.
    lat_indices: per stencil point, row indices on the halo-extended
      latitude axis.
    lat_weights: per stencil point, interpolation weights along latitude.
    lon_cell: longitude node (wrapped) at which the bracketing cell starts.
    lat_cell: row of the halo-extended latitude axis at which the bracketing
      cell starts.
    extended_latitude_size: size of the halo-extended latitude axis.
    linear_fractions: `(alpha_lon, alpha_lat)`, the fractional position of
      the query in its bracketing cell, or None unless requested.
  """

  lon_indices: tuple[jax.Array, ...]
  lon_weights: tuple[jax.Array, ...]
  lat_indices: tuple[jax.Array, ...]
  lat_weights: tuple[jax.Array, ...]
  lon_cell: jax.Array
  lat_cell: jax.Array
  extended_latitude_size: int
  linear_fractions: tuple[jax.Array, jax.Array] | None


def latitude_from_sin(sin_lat: jax.Array) -> jax.Array:
  """Latitude of points given by the sine of their latitude."""
  # Latitude via arctan2 rather than arcsin: for |sin_lat| within float
  # rounding of 1 (a trajectory point on a pole), arcsin has an infinite
  # derivative and its reverse-mode gradient becomes NaN. The epsilon keeps
  # the gradient finite while perturbing the pole latitude by less than
  # 1e-6 radians.
  sin_lat = jnp.clip(sin_lat, -1, 1)
  cos_lat = jnp.sqrt(jnp.maximum(1 - jnp.square(sin_lat), 1e-12))
  return jnp.arctan2(sin_lat, cos_lat)


def latitude_stencil_from_constants(
    phi: jax.Array,
    packed: Sequence[jax.Array],
    order: str,
    include_linear_fractions: bool,
) -> tuple[jax.Array, tuple[jax.Array, ...], jax.Array | None]:
  """Latitude part of `horizontal_stencil`, from `latitude_cell_table` rows.

  Returns:
    `(lat_cell, lat_weights, alpha_lat)`, the last one None unless requested.
  """
  if order == 'linear':
    frac = (phi - packed[0]) * packed[1]
    lat_cell = jnp.rint(packed[2]).astype(jnp.int32)
    alpha_lat = frac if include_linear_fractions else None
    return lat_cell, (1.0 - frac, frac), alpha_lat
  d0 = phi - packed[0]
  d1 = phi - packed[1]
  d2 = phi - packed[2]
  d3 = phi - packed[3]
  lat_weights = (
      d1 * d2 * d3 * packed[4],
      d0 * d2 * d3 * packed[5],
      d0 * d1 * d3 * packed[6],
      d0 * d1 * d2 * packed[7],
  )
  lat_cell = jnp.rint(packed[8]).astype(jnp.int32)
  alpha_lat = d1 * packed[9] if include_linear_fractions else None
  return lat_cell, lat_weights, alpha_lat


def horizontal_stencil(
    grid: spherical_harmonic.Grid,
    lon: Array,
    sin_lat: Array,
    order: str,
    *,
    include_linear_fractions: bool = False,
    lat_bounds: tuple[Array, Array] | None = None,
) -> HorizontalStencil:
  """Computes the horizontal stencil of the queries `(lon, sin_lat)`.

  `lat_bounds`, if given, is the `(lo, hi)` latitude clamp of the queries
  (from `lat_clamp_bounds`, broadcastable against `lon`): the query
  latitude is clipped to it before the stencil is located, so every result
  (indices, weights, cells, fractions) belongs to the clamped query.
  """
  offsets = _stencil_offsets(order)
  lon = jnp.asarray(lon)
  phi = latitude_from_sin(jnp.asarray(sin_lat))
  if lat_bounds is not None:
    # Clamped on φ itself (not on sin_lat before the arctan2, whose rounding
    # could move a point on a window edge into the next cell).
    phi = jnp.clip(phi, lat_bounds[0], lat_bounds[1])

  # Longitude nodes are uniform, so the bracketing index is a floor divide.
  # Weights are computed in closed form from the fractional cell coordinate;
  # only gather indices are wrapped.
  n_lon = grid.longitude_nodes
  lon0 = float(grid.nodal_axes[0][0])
  inv_lon_spacing = n_lon / (2 * np.pi)
  u_lon = (lon - lon0) * inv_lon_spacing
  lon_cell = jnp.floor(u_lon).astype(jnp.int32)
  alpha_lon = u_lon - lon_cell.astype(u_lon.dtype)
  lon_weights = uniform_lagrange_weights(alpha_lon, order)
  lon_indices = tuple((lon_cell + int(off)) % n_lon for off in offsets)

  # Latitude nodes are non-uniform; locate the bracketing ring on the
  # halo-extended axis and compute Lagrange weights on actual node latitudes.
  phi_extended = latitude_halo_axis(grid)
  c_min = -int(offsets[0])
  c_max = phi_extended.size - 1 - int(offsets[-1])
  alpha_lat = None
  is_tpu = targets_tpu(grid)
  if is_tpu and phi_extended.size <= ONE_HOT_LOOKUP_MAX_NODES:
    thresholds = jnp.asarray(
        phi_extended[c_min + 1 : c_max + 1], dtype=phi.dtype
    )
    table = latitude_cell_table(
        phi_extended, order, include_linear_fractions, phi.dtype
    )
    lat_cell, lat_weights, alpha_lat = latitude_stencil_from_constants(
        phi,
        _tpu_lookup(phi, thresholds, table),
        order,
        include_linear_fractions,
    )
    lat_indices = tuple(lat_cell + int(off) for off in offsets)
  else:
    phi_ext_jax = jnp.asarray(phi_extended, dtype=phi.dtype)
    lat_cell = _searchsorted_right_minus_one(phi_ext_jax, phi, is_tpu)
    # Physical points always satisfy |φ| <= π/2, which keeps cubic stencils
    # within the extended axis; clip for numerical safety only.
    lat_cell = jnp.clip(lat_cell, c_min, c_max)
    lat_indices = tuple(lat_cell + int(off) for off in offsets)
    lat_nodes = tuple(phi_ext_jax[idx] for idx in lat_indices)
    lat_weights = _lagrange_weights_tuple(phi, lat_nodes)
    if include_linear_fractions:
      c0_pos = c_min
      alpha_lat = (phi - lat_nodes[c0_pos]) / (
          lat_nodes[c0_pos + 1] - lat_nodes[c0_pos]
      )

  return HorizontalStencil(
      lon_indices=lon_indices,
      lon_weights=lon_weights,
      lat_indices=lat_indices,
      lat_weights=lat_weights,
      lon_cell=lon_cell % n_lon,
      lat_cell=lat_cell,
      extended_latitude_size=phi_extended.size,
      linear_fractions=(
          (alpha_lon, alpha_lat) if include_linear_fractions else None
      ),
  )


@dataclasses.dataclass
class _StackedHorizontalStencil:
  """Horizontal stencil with the stencil points stacked on a trailing axis.

  The layout of the 2-D gather interpolation, which gathers the whole
  tensor-product stencil at once.

  Attributes:
    lon_index: [..., stencil] longitude gather indices (wrapped).
    lat_index: [..., stencil] latitude gather indices into the halo-extended
      latitude axis.
    lon_weights: [..., stencil] interpolation weights along longitude.
    lat_weights: [..., stencil] interpolation weights along latitude.
    extended_latitude_size: size of the halo-extended latitude axis.
  """

  lon_index: Array
  lat_index: Array
  lon_weights: Array
  lat_weights: Array
  extended_latitude_size: int


def _stacked_horizontal_stencil(
    grid: spherical_harmonic.Grid,
    lon: Array,
    sin_lat: Array,
    order: str,
    lat_bounds: tuple[Array, Array] | None = None,
) -> _StackedHorizontalStencil:
  """Computes gather indices and weights for points (lon, sin_lat)."""
  stencil = horizontal_stencil(grid, lon, sin_lat, order, lat_bounds=lat_bounds)
  return _StackedHorizontalStencil(
      lon_index=jnp.stack(stencil.lon_indices, axis=-1),
      lat_index=jnp.stack(stencil.lat_indices, axis=-1),
      lon_weights=jnp.stack(stencil.lon_weights, axis=-1),
      lat_weights=jnp.stack(stencil.lat_weights, axis=-1),
      extended_latitude_size=stencil.extended_latitude_size,
  )


#  =============================================================================
#  Limiter and gather kernels.
#  =============================================================================

_LIMITERS = ('quasi_monotone',)


def validate_limiter(limiter: str | None) -> None:
  if limiter is not None and limiter not in _LIMITERS:
    raise ValueError(
        f'unknown interpolation {limiter=}; valid values are None (no '
        f'limiting) or one of {_LIMITERS}'
    )


def _linear_cell_slice(order: str) -> slice:
  """Slice selecting the 2-point bracketing cell within a stencil."""
  start = -int(_stencil_offsets(order)[0])
  return slice(start, start + 2)


def cell_bounds_2d(f_buf: jax.Array) -> tuple[jax.Array, jax.Array]:
  """Precomputes 2✕2 bracketing-cell (min, max) on [..., N_lon, N_lat_buf]."""
  f_next_lon = jnp.roll(f_buf, shift=-1, axis=-2)
  lo = jnp.minimum(f_buf, f_next_lon)
  hi = jnp.maximum(f_buf, f_next_lon)
  lo = jnp.minimum(lo[..., :-1], lo[..., 1:])
  hi = jnp.maximum(hi[..., :-1], hi[..., 1:])
  return lo, hi


def cell_bounds_3d(f_buf: jax.Array) -> tuple[jax.Array, jax.Array]:
  """Bracketing-cell (min, max) of 2✕2✕2 on [C, L_buf, N_lon, N_lat_buf]."""
  lo, hi = cell_bounds_2d(f_buf)
  lo = jnp.minimum(lo[:, :-1, :, :], lo[:, 1:, :, :])
  hi = jnp.maximum(hi[:, :-1, :, :], hi[:, 1:, :, :])
  return lo, hi


def _gather_2d_flat_index(stencil: _StackedHorizontalStencil) -> jax.Array:
  return (
      stencil.lon_index[..., :, jnp.newaxis] * stencil.extended_latitude_size
      + stencil.lat_index[..., jnp.newaxis, :]
  )


def _interpolate_horizontal_from_flat_index(
    field_extended: Array,
    flat_index: Array,
    stencil: _StackedHorizontalStencil,
    order: str,
    limiter: str | None,
    platform: str,
) -> jnp.ndarray:
  """Interpolates one [lon, lat_ext] field given precomputed flat indices."""
  values = jnp.take(field_extended.ravel(), flat_index, mode='clip')
  result = _contract_stencil(
      values, stencil.lon_weights, stencil.lat_weights, platform=platform
  )
  if limiter is not None:
    if limiter != 'quasi_monotone':
      raise ValueError(f'unimplemented interpolation {limiter=}')
    cell = _linear_cell_slice(order)
    corners = values[..., cell, cell]
    result = jnp.clip(
        result,
        corners.min(axis=(-2, -1)),
        corners.max(axis=(-2, -1)),
    )
  return result


def interpolate_2d_gather(
    fields: jax.Array | SourceBuffer,
    grid: spherical_harmonic.Grid,
    lon: jax.Array,
    sin_lat: jax.Array,
    *,
    order: str,
    limiter: str | None,
    lat_bounds: tuple[Array, Array] | None = None,
) -> jnp.ndarray:
  """Gather-based 2-D interpolation of [C, nx, ny] at shared [*points].

  `lat_bounds` optionally clamps the queries (see `lat_clamp_bounds`).
  """
  extended, first_row, _ = _source_buffer(fields, grid)
  stencil = _stacked_horizontal_stencil(
      grid, lon, sin_lat, order, lat_bounds=lat_bounds
  )
  (lat_index,) = _relative_to((stencil.lat_index,), first_row)
  stencil = dataclasses.replace(
      stencil, lat_index=lat_index, extended_latitude_size=extended.shape[-1]
  )
  flat_index = _gather_2d_flat_index(stencil)
  platform = target_platform(grid)
  return jax.vmap(
      lambda ext: _interpolate_horizontal_from_flat_index(
          ext, flat_index, stencil, order, limiter, platform
      )
  )(extended)


class VerticalStencil(NamedTuple):
  """Vertical interpolation stencil, with one array per stencil point.

  The per-point tuples have 2 entries for 'linear' and 4 for 'cubic' order;
  every array has the shape of the queries.

  Attributes:
    indices: per stencil point, level indices.
    weights: per stencil point, interpolation weights.
    bracket_offset: position within the stencil of the level at which the
      bracketing cell starts.
    cell: level at which the bracketing cell starts.
    linear_fraction: fractional position of the query in its bracketing
      cell, or None unless requested.
  """

  indices: tuple[jax.Array, ...]
  weights: tuple[jax.Array, ...]
  bracket_offset: jax.Array
  cell: jax.Array
  linear_fraction: jax.Array | None


def vertical_cell_table(
    sigma_nodes: jax.Array, vertical_order: Literal['linear', 'cubic']
) -> jax.Array:
  """Constants of the vertical stencil, one row per cell.

  The columns are (lower node, 1 / cell width, cell index) for 'linear' and
  (four nodes, four reciprocal Lagrange denominators, cell index, lower node,
  1 / cell width) for 'cubic' order, whose stencil is shifted to stay on the
  axis in the first and last cell.
  """
  num_levels = sigma_nodes.shape[0]
  cell_f = jnp.arange(num_levels - 1, dtype=sigma_nodes.dtype)
  inv_w = 1.0 / (sigma_nodes[1:] - sigma_nodes[:-1])
  if vertical_order == 'linear':
    return jnp.stack([sigma_nodes[:-1], inv_w, cell_f], axis=-1)
  nodes_cols = [
      jnp.concatenate(
          [
              sigma_nodes[a : a + 1],
              sigma_nodes[a : num_levels - 3 + a],
              sigma_nodes[num_levels - 4 + a : num_levels - 3 + a],
          ],
          axis=0,
      )
      for a in range(4)
  ]
  inv_denoms = [
      1.0 / math.prod(nodes_cols[i] - nodes_cols[j] for j in range(4) if j != i)
      for i in range(4)
  ]
  return jnp.stack(
      [*nodes_cols, *inv_denoms, cell_f, sigma_nodes[:-1], inv_w], axis=-1
  )


def vertical_stencil_from_constants(
    sigma: jax.Array,
    packed: Sequence[jax.Array],
    num_levels: int,
    vertical_order: Literal['linear', 'cubic'],
    include_linear_fractions: bool,
) -> VerticalStencil:
  """`vertical_stencil` from the `vertical_cell_table` rows of the queries."""
  if vertical_order == 'linear':
    fraction = (sigma - packed[0]) * packed[1]
    level_cell = jnp.rint(packed[2]).astype(jnp.int32)
    return VerticalStencil(
        indices=(level_cell, level_cell + 1),
        weights=(1.0 - fraction, fraction),
        bracket_offset=jnp.zeros_like(level_cell),
        cell=level_cell,
        linear_fraction=fraction if include_linear_fractions else None,
    )
  d0 = sigma - packed[0]
  d1 = sigma - packed[1]
  d2 = sigma - packed[2]
  d3 = sigma - packed[3]
  cubic_weights = (
      d1 * d2 * d3 * packed[4],
      d0 * d2 * d3 * packed[5],
      d0 * d1 * d3 * packed[6],
      d0 * d1 * d2 * packed[7],
  )
  level_cell = jnp.rint(packed[8]).astype(jnp.int32)
  start = jnp.clip(level_cell - 1, 0, num_levels - 4)
  level_indices = tuple(start + a for a in range(4))
  fraction = (sigma - packed[9]) * packed[10]
  bracket_offset = level_cell - start
  boundary_cell = (level_cell == 0) | (level_cell == num_levels - 2)
  level_weights = tuple(
      jnp.where(
          boundary_cell,
          jnp.where(bracket_offset == a, 1.0 - fraction, 0.0)
          + jnp.where(bracket_offset + 1 == a, fraction, 0.0),
          cubic_weights[a],
      )
      for a in range(4)
  )
  return VerticalStencil(
      indices=level_indices,
      weights=level_weights,
      bracket_offset=bracket_offset,
      cell=level_cell,
      linear_fraction=fraction if include_linear_fractions else None,
  )


def vertical_stencil(
    sigma: Array,
    sigma_nodes: Array,
    vertical_order: Literal['linear', 'cubic'],
    *,
    is_tpu: bool,
    include_linear_fractions: bool = False,
    sigma_bounds: tuple[Array, Array] | None = None,
) -> VerticalStencil:
  """Computes the vertical stencil of the queries `sigma`.

  σ is clipped to the node range (constant extrapolation). `sigma_bounds`, if
  given, is the `(lo, hi)` σ clamp of the queries (from
  `level_clamp_bounds`, broadcastable against `sigma`, in `sigma.dtype`);
  it lies within the node range and is applied in place of that clip.
  `is_tpu` selects the one-hot table lookup used on TPU (`targets_tpu`).
  """
  if vertical_order not in ('linear', 'cubic'):
    raise ValueError(f'unknown {vertical_order=}')
  sigma = jnp.asarray(sigma)
  sigma_nodes = jnp.asarray(sigma_nodes, dtype=sigma.dtype)
  num_levels = sigma_nodes.shape[0]
  if sigma_bounds is None:
    sigma = jnp.clip(sigma, sigma_nodes[0], sigma_nodes[-1])
  else:
    # The window bounds lie within [sigma_nodes[0], sigma_nodes[-1]].
    sigma = jnp.clip(sigma, sigma_bounds[0], sigma_bounds[1])
  if (
      is_tpu
      and (vertical_order == 'linear' or num_levels >= 4)
      and num_levels <= ONE_HOT_LOOKUP_MAX_NODES
  ):
    table = vertical_cell_table(sigma_nodes, vertical_order)
    return vertical_stencil_from_constants(
        sigma,
        _tpu_lookup(sigma, sigma_nodes[1:-1], table),
        num_levels,
        vertical_order,
        include_linear_fractions,
    )

  level_cell = _searchsorted_right_minus_one(sigma_nodes, sigma, is_tpu)
  level_cell = jnp.clip(level_cell, 0, num_levels - 2)
  below = sigma_nodes[level_cell]
  above = sigma_nodes[level_cell + 1]
  fraction = (sigma - below) / (above - below)
  if vertical_order == 'linear':
    return VerticalStencil(
        indices=(level_cell, level_cell + 1),
        weights=(1 - fraction, fraction),
        bracket_offset=jnp.zeros_like(level_cell),
        cell=level_cell,
        linear_fraction=fraction if include_linear_fractions else None,
    )
  start = jnp.clip(level_cell - 1, 0, num_levels - 4)
  level_indices = tuple(start + a for a in range(4))
  level_nodes = tuple(sigma_nodes[idx] for idx in level_indices)
  cubic_weights = _lagrange_weights_tuple(sigma, level_nodes)
  bracket_offset = level_cell - start
  boundary_cell = (level_cell == 0) | (level_cell == num_levels - 2)
  level_weights = tuple(
      jnp.where(
          boundary_cell,
          jnp.where(bracket_offset == a, 1 - fraction, 0.0)
          + jnp.where(bracket_offset + 1 == a, fraction, 0.0),
          cubic_weights[a],
      )
      for a in range(4)
  )
  return VerticalStencil(
      indices=level_indices,
      weights=level_weights,
      bracket_offset=bracket_offset,
      cell=level_cell,
      linear_fraction=fraction if include_linear_fractions else None,
  )


class _BoxWeights(NamedTuple):
  """Interpolation weights of the queries, one array per stencil point.

  The linear weights, of the two points of the bracketing cell, are None unless
  the trilinear values are requested. `level_linear` has one entry per level of
  the stencil, zero outside the bracketing cell.
  """

  level: tuple[jax.Array, ...]
  lon: tuple[jax.Array, ...]
  lat: tuple[jax.Array, ...]
  level_linear: tuple[jax.Array, ...] | None
  lon_linear: tuple[jax.Array, ...] | None
  lat_linear: tuple[jax.Array, ...] | None


class _Box(NamedTuple):
  """Position in the flat source array of the stencil points of the queries.

  The index of a point is `(level + a) * stride + lon[b] + lat[c]`. `lon[b]` is
  `((column + b) % num_lon) * rows`, and `lat[c]` is `lat[0] + c`. All points
  are inside of the array, unless it has fewer levels than the stencil.
  """

  level: jax.Array
  lon: tuple[jax.Array, ...]
  lat: tuple[jax.Array, ...]
  bracket_offset: jax.Array


@dataclasses.dataclass(frozen=True)
class _GatherSpec:
  """Static description of a gather interpolation.

  Attributes:
    num_channels: number of channels C.
    stride: number of points of a level in the flat source array.
    rows: number of latitudes in the source array, including the halo.
    limited_start: first limited channel, or C.
    trilinear_start: first channel with a trilinear companion, or C.
    cell_start: offset of the bracketing cell in the horizontal stencil.
  """

  num_channels: int
  stride: int
  rows: int
  limited_start: int
  trilinear_start: int
  cell_start: int


def _box_loop(spec, values, box, weights, d_weights, reference):
  """Reads the stencil points level by level and accumulates everything needed.

  Args:
    spec: static description.
    values: [points, C] source values.
    box: position of the stencils.
    weights: interpolation weights.
    d_weights: derivatives of the weights with respect to the longitude,
      sin(latitude) and level coordinate of the queries (each weight depends on
      one of the three), or None if no derivatives are needed.
    reference: [levels] shift of the limiter bounds, or None.

  Returns:
    Dictionary with 'raw' [*queries, C] and, where applicable, 'tri' (trilinear
    values), 'lo' and 'hi' (limiter bounds), 'd_raw' and 'd_tri' (derivatives
    with respect to the three coordinates), 'i_lo' and 'i_hi' (index in `values`
    of the point at which the bound is attained).
  """
  has_lim = spec.limited_start < spec.num_channels
  has_tri = spec.trilinear_start < spec.num_channels
  with_grad = d_weights is not None
  expand = lambda ws: [w[..., jnp.newaxis] for w in ws]
  w_lon, w_lat = expand(weights.lon), expand(weights.lat)
  if with_grad:
    d_lon, d_lat = expand(d_weights.lon), expand(d_weights.lat)
  cell = (spec.cell_start, spec.cell_start + 1)

  def contract(rows, w_lon, w_lat, d_lon, d_lat):
    """Horizontal sums of `rows[b][c]`: value and derivatives, if any."""
    value = d_x = d_y = 0.0
    for b, row in enumerate(rows):
      in_lat = sum(v * w for v, w in zip(row, w_lat))
      value = value + in_lat * w_lon[b]
      if with_grad:
        d_x = d_x + in_lat * d_lon[b]
        d_y = d_y + sum(v * w for v, w in zip(row, d_lat)) * w_lon[b]
    return value, d_x, d_y

  def add_level(carry, inputs):
    a, w_level, d_level, w_linear, d_linear = inputs
    level = box.level + a
    out = dict(carry)
    rows, indices = [], []
    for column in box.lon:
      indices.append([level * spec.stride + column + row for row in box.lat])
      rows.append(
          [jnp.take(values, i, axis=0, mode='clip') for i in indices[-1]]
      )

    def add(name, rows, w_level, d_level, *horizontal):
      value, d_x, d_y = contract(rows, *horizontal)
      w_level = w_level[..., jnp.newaxis]
      out[name] = carry[name] + value * w_level
      if with_grad:
        d_x0, d_y0, d_z0 = carry['d_' + name]
        out['d_' + name] = (
            d_x0 + d_x * w_level,
            d_y0 + d_y * w_level,
            d_z0 + value * d_level[..., jnp.newaxis],
        )

    derivatives = (d_lon, d_lat) if with_grad else (None, None)
    add('raw', rows, w_level, d_level, w_lon, w_lat, *derivatives)
    corners = [rows[b][c] for b in cell for c in cell]
    if has_tri:
      tri = [v[..., spec.trilinear_start :] for v in corners]
      derivatives = (
          (expand(d_weights.lon_linear), expand(d_weights.lat_linear))
          if with_grad
          else (None, None)
      )
      add(
          'tri',
          [tri[:2], tri[2:]],
          w_linear,
          d_linear,
          expand(weights.lon_linear),
          expand(weights.lat_linear),
          *derivatives,
      )
    if has_lim:
      corners = [v[..., spec.limited_start :] for v in corners]
      in_cell = (a == box.bracket_offset) | (a == box.bracket_offset + 1)
      in_cell = in_cell[..., jnp.newaxis]
      shift = 0.0
      if reference is not None:
        shift = reference[level][..., jnp.newaxis]
      if not with_grad:
        lo = functools.reduce(jnp.minimum, corners) + shift
        hi = functools.reduce(jnp.maximum, corners) + shift
        old_lo, old_hi = carry['lo'], carry['hi']
        out['lo'] = jnp.where(in_cell, jnp.minimum(old_lo, lo), old_lo)
        out['hi'] = jnp.where(in_cell, jnp.maximum(old_hi, hi), old_hi)
      else:
        points = [indices[b][c][..., jnp.newaxis] for b in cell for c in cell]
        for name, better in (('lo', jnp.less), ('hi', jnp.greater)):
          best, at = carry[name], carry['i_' + name]
          for v, i in zip(corners, points):
            replace = in_cell & better(v + shift, best)
            best = jnp.where(replace, v + shift, best)
            at = jnp.where(replace, i, at)
          out[name], out['i_' + name] = best, at
    return out, None

  shape = box.level.shape
  c = spec.num_channels
  num_levels = len(weights.level)
  dtype = jnp.result_type(values, *weights.level, *weights.lon, *weights.lat)
  init = {'raw': jnp.zeros((*shape, c), dtype)}
  if has_tri:
    init['tri'] = jnp.zeros((*shape, c - spec.trilinear_start), dtype)
  if with_grad:
    init.update({'d_' + k: (jnp.zeros_like(v),) * 3 for k, v in init.items()})
  if has_lim:
    bound_shape = (*shape, c - spec.limited_start)
    bound_dtype = values.dtype
    if reference is not None:
      bound_dtype = jnp.result_type(values, reference)
    init['lo'] = jnp.full(bound_shape, jnp.inf, bound_dtype)
    init['hi'] = jnp.full(bound_shape, -jnp.inf, bound_dtype)
    if with_grad:
      init['i_lo'] = init['i_hi'] = jnp.zeros(bound_shape, jnp.int32)
  stack = lambda ws: None if ws is None else jnp.stack(ws)
  inputs = (
      jnp.arange(num_levels, dtype=jnp.int32),
      stack(weights.level),
      stack(d_weights.level) if with_grad else None,
      stack(weights.level_linear),
      stack(d_weights.level_linear) if with_grad else None,
  )
  return lax.scan(add_level, init, inputs)[0]


def _direct_sums(spec, values, box, weights):
  """The weighted sums over the stencil, as a linear function of `values`.

  All points of a level are read by one gather, whose transpose is one scatter,
  also with trilinear values. The checkpoint makes the transpose recompute the
  indices of each level, which would take more memory than anything else.

  Returns:
    'raw' and, where applicable, 'tri' values as in `_box_loop`.
  """
  has_tri = spec.trilinear_start < spec.num_channels
  cell = slice(spec.cell_start, spec.cell_start + 2)

  def outer(op, xs, ys):
    return jnp.stack([jnp.stack([op(x, y) for y in ys]) for x in xs])

  # Computing these once is faster than in the scatter, for every channel.
  index = outer(jnp.add, box.lon, box.lat)
  weight = outer(jnp.multiply, weights.lon, weights.lat)
  if has_tri:
    weight_linear = outer(jnp.multiply, weights.lon_linear, weights.lat_linear)

  def weighted_sum(taken, weight, w_level):
    total = (taken * weight[..., jnp.newaxis]).sum(axis=(0, 1))
    return total * w_level[..., jnp.newaxis]

  @functools.partial(jax.checkpoint, prevent_cse=False)
  def add_level(total, inputs):
    a, w_level, w_linear = inputs
    points = (box.level + a) * spec.stride + index
    taken = jnp.take(values, points, axis=0, mode='clip')
    out = {'raw': total['raw'] + weighted_sum(taken, weight, w_level)}
    if has_tri:
      corners = taken[cell, cell, ..., spec.trilinear_start :]
      out['tri'] = total['tri'] + weighted_sum(corners, weight_linear, w_linear)
    return out, None

  dtype = jnp.result_type(values, *weights.level, *weights.lon, *weights.lat)
  shape = box.level.shape
  init = {'raw': jnp.zeros((*shape, spec.num_channels), dtype)}
  w_linear = None
  if has_tri:
    num_trilinear = spec.num_channels - spec.trilinear_start
    init['tri'] = jnp.zeros((*shape, num_trilinear), dtype)
    w_linear = jnp.stack(weights.level_linear)
  steps = jnp.arange(len(weights.level), dtype=jnp.int32)
  inputs = (steps, jnp.stack(weights.level), w_linear)
  return lax.scan(add_level, init, inputs)[0]


# Parts of the queries, each scattered or skipped as a whole. With more parts,
# fewer places are unused, but each scatter also has a fixed cost.
_NUM_SCATTER_PARTS = 4


@jax.custom_batching.custom_vmap
def _batch_max(x):
  """Identity, or the maximum over the batch with `vmap`."""
  return x


@_batch_max.def_vmap
def _batch_max_vmap(axis_size, in_batched, x):
  del axis_size, in_batched
  return _batch_max(jnp.max(x, axis=0)), False


def _transpose_sums(spec, num_points, box, weights, sums):
  """The transpose of `_direct_sums`, with few scatters.

  On GPU, adding to all points of each stencil with scatters is several times
  slower than reading them. So each point is owned by one of the queries whose
  stencil starts there, if any. For these queries (about 80% of them in a
  30-minute step from ERA5 at T126), each point reads what is added to it from
  the owners of the points at fixed offsets. The remaining queries are packed
  into `_NUM_SCATTER_PARTS` parts, and those that are not empty use scatters.

  Args:
    spec: static description.
    num_points: size of the source array.
    box: position of the stencils.
    weights: interpolation weights.
    sums: 'raw' and, where applicable, 'tri' values.

  Returns:
    [points, C] values.
  """
  num_queries = box.level.size
  direct = lambda x, *args: _direct_sums(spec, x, *args)
  values = jnp.zeros((num_points, spec.num_channels), sums['raw'].dtype)
  if (
      2 * num_queries < num_points  # too few for reading at all points to pay
      or num_points < len(weights.level) * spec.stride  # stencils do not fit
  ):
    transpose = jax.linear_transpose(lambda x: direct(x, box, weights), values)
    return transpose(sums)[0]

  first = box.level * spec.stride + box.lon[0] + box.lat[0]
  query = jnp.arange(num_queries, dtype=first.dtype)
  owner = jnp.full(num_points, num_queries, first.dtype).at[first].min(query)
  is_owner = owner[first] == query

  by_point = lambda x: jnp.take(x, owner, axis=0, mode='fill', fill_value=0)
  owned_sums, w = jax.tree.map(by_point, (sums, weights))
  point = jnp.arange(num_points, dtype=first.dtype)
  level, in_level = jnp.divmod(point, spec.stride)
  column, row = jnp.divmod(in_level, spec.rows)

  def level_sum(name, a, w_level, w_lon, w_lat, start):
    """Sum over the stencils of which each point is part."""
    total = 0.0
    for b, x in enumerate(w_lon, start):
      for c, y in enumerate(w_lat, start):
        # Longitudes are periodic.
        at = point - a * spec.stride - b * spec.rows - c
        at = jnp.where(column < b, at + spec.stride, at)
        weight = jnp.where((level >= a) & (row >= c), (x * y * w_level)[at], 0)
        total = total + owned_sums[name][at] * weight[:, jnp.newaxis]
    return total

  def add_level(values, inputs):
    a, w_level, w_linear = inputs
    values = values + level_sum('raw', a, w_level, w.lon, w.lat, 0)
    if 'tri' in sums:
      tri = level_sum(
          'tri', a, w_linear, w.lon_linear, w.lat_linear, spec.cell_start
      )
      values = values.at[:, spec.trilinear_start :].add(tri)
    return values, None

  steps = jnp.arange(len(w.level), dtype=first.dtype)
  w_linear = jnp.stack(w.level_linear) if 'tri' in sums else None
  values, _ = lax.scan(add_level, values, (steps, jnp.stack(w.level), w_linear))

  part_size = -(-num_queries // _NUM_SCATTER_PARTS)
  end = _NUM_SCATTER_PARTS * part_size
  position = jnp.where(is_owner, end, jnp.cumsum(~is_owner) - 1)
  others = jnp.full(end, num_queries, first.dtype)
  others = others.at[position].set(query, mode='drop')
  # With a predicate that depends on the batch, all parts would be computed.
  num_others = _batch_max(num_queries - jnp.sum(is_owner))

  def add_part(values, inputs):
    start, part = inputs

    def add(values):
      # Unused places add zeros. They get the stencils of different queries,
      # because GPUs are very slow at adding to the same point many times.
      place = start + jnp.arange(part_size, dtype=part.dtype)
      index = jnp.where(part < num_queries, part, place)
      part_box, part_weights = jax.tree.map(
          lambda x: jnp.take(x, index, axis=0, mode='clip'), (box, weights)
      )
      part_sums = jax.tree.map(
          lambda x: jnp.take(x, part, axis=0, mode='fill', fill_value=0), sums
      )
      transpose = jax.linear_transpose(
          lambda x: direct(x, part_box, part_weights), values
      )
      return values + transpose(part_sums)[0]

    return lax.cond(start < num_others, add, lambda x: x, values), None

  starts = jnp.arange(0, end, part_size, dtype=first.dtype)
  parts = others.reshape(_NUM_SCATTER_PARTS, part_size)
  return lax.scan(add_part, values, (starts, parts))[0]


def _linear_call(fun, fun_transpose, x):
  """`fun(x)` for a linear `fun`, with `fun_transpose` as its transpose.

  Like `jax.custom_derivatives.linear_call`, which supports neither `vmap` nor
  derivatives with respect to other arrays that the functions depend on. Here,
  both functions can close over such arrays.

  The only transformation of JAX that sets the transpose of a linear map and
  supports both is `custom_linear_solve`, so this solves the trivial equations
  `x = b, y - fun(x) = 0`. Both unknowns are in one array, because JAX before
  0.12.1 fails if only one of them has a tangent.

  Args:
    fun: linear function of an array.
    fun_transpose: its transpose.
    x: the argument, with the dtype of the result.

  Returns:
    The array `fun(x)`.
  """
  y_shape = jax.eval_shape(fun, x).shape

  def join(x, y):
    return jnp.concatenate([x.ravel(), y.ravel()])

  def split(xy):
    return xy[: x.size].reshape(x.shape), xy[x.size :].reshape(y_shape)

  def equations(xy):
    x, y = split(xy)
    return join(x, y - fun(x))

  def solve(_, b):
    x, y = split(b)
    return join(x, y + fun(x))

  def transpose_solve(_, b):
    x, y = split(b)
    return join(x + fun_transpose(y), y)

  b = jnp.pad(x.ravel(), (0, math.prod(y_shape)))
  xy = lax.custom_linear_solve(equations, b, solve, transpose_solve)
  return split(xy)[1]


def _box_sums(spec, values, box, weights):
  """`_direct_sums`, with `_transpose_sums` as its transpose."""
  num_channels = spec.num_channels

  def direct(values):
    sums = _direct_sums(spec, values, box, weights)
    names = ('raw', 'tri')[: len(sums)]
    return jnp.concatenate([sums[name] for name in names], axis=1)

  def as_dict(sums):
    result = {'raw': sums[:, :num_channels]}
    if sums.shape[1] > num_channels:
      result['tri'] = sums[:, num_channels:]
    return result

  def transpose(sums):
    return _transpose_sums(
        spec, values.shape[0], box, weights, as_dict(sums)
    )

  values = values.astype(jax.eval_shape(direct, values).dtype)
  return as_dict(_linear_call(direct, transpose, values))


def _interpolate_box(spec, stencil, values, coordinates, axes, reference):
  """Interpolates flat `values`, with a derivative that is cheap to transpose.

  Args:
    spec: static description.
    stencil: function from `(coordinates, axes)` to `(box, weights)`. It must
      not close over traced values.
    values: [points, C] source values.
    coordinates: [queries] longitude, sin(latitude) and level coordinate.
    axes: other arrays the stencil depends on. They can be differentiated too,
      but at the full cost of differentiating the gathers.
    reference: [levels] shift of the limiter bounds, or None.

  Returns:
    [queries, C] interpolated (and limited) values, and the trilinear values
    of the channels from `spec.trilinear_start` on (None if there are none).
  """
  limited = slice(spec.limited_start, None)
  has_lim = spec.limited_start < spec.num_channels

  def shift_at_query(weights, box, reference):
    return sum(
        w * reference[box.level + a] for a, w in enumerate(weights.level)
    )[..., jnp.newaxis]

  def limit(sums, shift):
    """Applies the limiter; also returns which bounds are active."""
    raw = sums['raw']
    if not has_lim:
      return raw, None, None
    shifted = raw[..., limited] + shift
    clipped = jnp.clip(shifted, sums['lo'], sums['hi']) - shift
    out = (
        clipped
        if spec.limited_start == 0
        else jnp.concatenate([raw[..., : spec.limited_start], clipped], axis=-1)
    )
    return out, shifted < sums['lo'], shifted > sums['hi']

  def interpolate(values, coordinates, axes, reference):
    box, weights = stencil(coordinates, axes)
    sums = _box_loop(spec, values, box, weights, None, reference)
    shift = 0.0
    if has_lim and reference is not None:
      shift = shift_at_query(weights, box, reference)
    return limit(sums, shift)[0], sums.get('tri')

  def interpolate_jvp(primals, tangents):
    values, coordinates, axes, reference = primals
    is_zero = lambda t: isinstance(t, jax.custom_derivatives.SymbolicZero)
    tree_map = functools.partial(jax.tree_util.tree_map, is_leaf=is_zero)
    axes_are_constant = all(
        map(is_zero, jax.tree_util.tree_leaves(tangents[2], is_leaf=is_zero))
    )
    zeros = lambda t: (np if t.dtype == jax.dtypes.float0 else jnp).zeros(
        t.shape, t.dtype
    )
    d_values, d_coordinates, d_axes, d_reference = tree_map(
        lambda t: zeros(t) if is_zero(t) else t, tangents
    )
    # Each weight depends on one coordinate only.
    (box, weights), (_, d_weights) = jax.jvp(
        lambda coordinates: stencil(coordinates, axes),
        (coordinates,),
        (tuple(map(jnp.ones_like, coordinates)),),
    )
    sums = _box_loop(spec, values, box, weights, d_weights, reference)
    shift = 0.0
    if has_lim and reference is not None:
      shift = shift_at_query(weights, box, reference)
    out, below, above = limit(sums, shift)
    d_coordinates = [d[:, jnp.newaxis] for d in d_coordinates]
    d_sums = _box_sums(spec, d_values, box, weights)
    for name in d_sums:
      d_sums[name] = d_sums[name] + sum(
          d * s for d, s in zip(d_coordinates, sums['d_' + name])
      )
    d_out = d_sums['raw']
    if has_lim:
      # Where a bound is active, the result follows the value it is taken from.
      active = below | above
      at = jnp.where(below, sums['i_lo'], sums['i_hi'])
      channel = jnp.arange(at.shape[-1], dtype=at.dtype)
      d_bound = d_values[:, limited][at, channel]
      if reference is not None:
        d_shift = d_coordinates[2] * shift_at_query(d_weights, box, reference)
        d_shift = d_shift + shift_at_query(weights, box, d_reference)
        d_bound = d_bound + d_reference[at // spec.stride] - d_shift
      d_limited = jnp.where(active, d_bound, d_out[..., limited])
      d_out = jnp.concatenate(
          [d_out[..., : spec.limited_start], d_limited], axis=-1
      )
    primal_out = out, sums.get('tri')
    tangent_out = d_out, d_sums.get('tri')
    if not axes_are_constant:
      _, from_axes = jax.jvp(
          lambda axes: interpolate(values, coordinates, axes, reference),
          (axes,),
          (d_axes,),
      )
      tangent_out = tree_map(jnp.add, tangent_out, from_axes)
    return primal_out, tree_map(
        lambda t, p: t.astype(p.dtype), tangent_out, primal_out
    )

  function = jax.custom_jvp(interpolate)
  function.defjvp(interpolate_jvp, symbolic_zeros=True)
  return function(values, coordinates, axes, reference)


def _flatten_queries(tree, shape: tuple[int, ...]):
  """Broadcasts the arrays of `tree` to `shape` and flattens them.

  The stencils are computed from flat queries because XLA:GPU otherwise
  transposes each of their indices and weights. In JAX 0.12 it also transposes
  everything that a loop over the stencil reads, which makes the interpolation
  several times slower.
  """
  return jax.tree.map(lambda x: jnp.broadcast_to(x, shape).ravel(), tree)


def interpolate_3d_gather(
    fields_4d: jax.Array | SourceBuffer,
    grid: spherical_harmonic.Grid,
    lon: jax.Array,
    sin_lat: jax.Array,
    sigma: jax.Array,
    sigma_nodes: Array,
    *,
    order: str,
    limiter: str | None,
    vertical_order: Literal['linear', 'cubic'],
    limiter_bound_reference: Array | None,
    limited_channel_start: int = 0,
    trilinear_channel_start: int | None = None,
    lat_bounds: tuple[Array, Array] | None = None,
    sigma_bounds: tuple[Array, Array] | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray | None]:
  """Gather-based 3-D interpolation on channel-minor layout sharing one stencil.

  Packs channels into the contiguous minor axis (`[N_grid, C]`) so all channels
  at each stencil corner share a single cache line, contracts the 3-D Lagrange
  weights in a cascaded reduction without materializing `[..., 4, 4, 4]` index
  or value tensors, and extracts both quasi-monotone cell bounds and optional
  trilinear values (`trilinear_channel_start`) from the already-gathered
  interior `2x2x2` corners with zero extra gathers. `lat_bounds` and
  `sigma_bounds` optionally clamp the queries (see `lat_clamp_bounds` and
  `level_clamp_bounds`);
  all outputs then belong to the clamped queries.

  Derivatives do not keep the values read: a custom JVP computes the derivatives
  with respect to the queries in the same pass, and reverse mode
  mostly avoids scatters (see `_transpose_sums`). Where
  the limiter is active, the derivative is that of the bound; if several points
  attain it, that of the first.

  Returns `(values, trilinear)`: the interpolated channels, [C, *queries], and
  the trilinear values of the channels from `trilinear_channel_start` on
  (None if `trilinear_channel_start` is None).
  """
  extended, first_row, first_level = _source_buffer(fields_4d, grid)
  c_total, num_levels, _, rows = extended.shape
  has_lim = limiter is not None and max(0, limited_channel_start) < c_total
  if has_lim and limiter != 'quasi_monotone':
    raise ValueError(f'unimplemented interpolation {limiter=}')
  need_tri = trilinear_channel_start is not None
  is_linear = order == 'linear' and vertical_order == 'linear'
  tri_start = (
      min(c_total, max(0, trilinear_channel_start)) if need_tri else c_total
  )
  has_tri = tri_start < c_total and not (is_linear and not has_lim)
  is_tpu = targets_tpu(grid)

  def stencil(coordinates, axes):
    lon, sin_lat, sigma = coordinates
    nodes, lat_bounds, sigma_bounds, first_row, first_level = axes
    horizontal = horizontal_stencil(
        grid,
        lon,
        sin_lat,
        order,
        include_linear_fractions=has_tri,
        lat_bounds=lat_bounds,
    )
    vertical = vertical_stencil(
        sigma,
        nodes,
        vertical_order,
        is_tpu=is_tpu,
        include_linear_fractions=has_tri,
        sigma_bounds=sigma_bounds,
    )
    box = _Box(
        level=_relative_to(vertical.indices[:1], first_level)[0],
        lon=tuple(i * rows for i in horizontal.lon_indices),
        lat=_relative_to(horizontal.lat_indices, first_row),
        bracket_offset=vertical.bracket_offset,
    )
    linear = (None, None, None)
    if has_tri:
      pair = lambda fraction: (1.0 - fraction, fraction)
      lower, upper = pair(vertical.linear_fraction)
      offset = vertical.bracket_offset
      linear = (
          tuple(
              jnp.where(offset == a, lower, 0.0)
              + jnp.where(offset + 1 == a, upper, 0.0)
              for a in range(len(vertical.indices))
          ),
          *map(pair, horizontal.linear_fractions),
      )
    weights = _BoxWeights(
        vertical.weights,
        horizontal.lon_weights,
        horizontal.lat_weights,
        *linear,
    )
    return box, weights

  spec = _GatherSpec(
      num_channels=c_total,
      stride=extended.shape[-2] * rows,
      rows=rows,
      limited_start=max(0, limited_channel_start) if has_lim else c_total,
      trilinear_start=tri_start if has_tri else c_total,
      cell_start=0 if order == 'linear' else 1,
  )
  reference = None
  if has_lim and limiter_bound_reference is not None:
    reference = jnp.asarray(limiter_bound_reference, dtype=extended.dtype)
    reference = reference - jnp.mean(reference)
    if first_level is not None:
      levels = first_level + jnp.arange(num_levels)
      reference = jnp.take(reference, levels, mode='clip')
  shape = jnp.broadcast_shapes(lon.shape, sin_lat.shape, sigma.shape)
  lat_bounds, sigma_bounds = _flatten_queries((lat_bounds, sigma_bounds), shape)
  result, tri = _interpolate_box(
      spec,
      stencil,
      jnp.moveaxis(extended, 0, -1).reshape(-1, c_total),
      _flatten_queries((lon, sin_lat, sigma), shape),
      (jnp.asarray(sigma_nodes), lat_bounds, sigma_bounds)
      + (first_row, first_level),
      reference,
  )
  unflatten = lambda x: jnp.moveaxis(x.reshape(*shape, -1), -1, 0)
  result = unflatten(result)
  if not need_tri:
    return result, None
  if has_tri:
    return result, unflatten(tri)
  return result, result[tri_start:]


def wind_sigma_dot_clamp_bounds(
    grid: spherical_harmonic.Grid,
    lon: jax.Array,
    sin_lat: jax.Array,
    sigma: jax.Array,
    centers: Array,
    boundaries: Array,
    max_lat_shift: int,
    max_vertical_shift: int,
) -> tuple[tuple[Array, Array], tuple[Array, Array], tuple[Array, Array]]:
  """Clamps of the fused (bilinear) `wind` + `sigma_dot` midpoint queries.

  Returns the latitude bounds ([nodal_shape[1]] each) and the σ bounds
  ([layers] each) on the `centers` and on the `boundaries` nodes; the two σ
  windows have the same half-width in cells of their own nodes.
  """
  num_levels = lon.shape[0]
  return (
      lat_clamp_bounds(grid, max_lat_shift, 'linear', sin_lat.dtype),
      level_clamp_bounds(centers, num_levels, max_vertical_shift, sigma.dtype),
      level_clamp_bounds(
          boundaries, num_levels, max_vertical_shift, sigma.dtype
      ),
  )


def interpolate_3d_wind_and_sigma_dot_gather(
    wind: jax.Array | SourceBuffer,
    sigma_dot: jax.Array | SourceBuffer,
    grid: spherical_harmonic.Grid,
    lon: jax.Array,
    sin_lat: jax.Array,
    sigma: jax.Array,
    centers: Array,
    boundaries: Array,
    *,
    lat_bounds: tuple[Array, Array] | None = None,
    centers_bounds: tuple[Array, Array] | None = None,
    boundaries_bounds: tuple[Array, Array] | None = None,
) -> tuple[jax.Array, jax.Array]:
  """Fused trilinear gather of `wind` and `sigma_dot` sharing one stencil.

  `wind` has shape [C, levels, nx, ny], and `sigma_dot` [1, levels + 1, nx, ny].
  The bounds optionally clamp the queries (see `wind_sigma_dot_clamp_bounds`).
  """
  shape = jnp.broadcast_shapes(lon.shape, sin_lat.shape, sigma.shape)
  lon, sin_lat, sigma, lat_bounds, centers_bounds, boundaries_bounds = (
      _flatten_queries(
          (lon, sin_lat, sigma, lat_bounds, centers_bounds, boundaries_bounds),
          shape,
      )
  )
  h_stencil = horizontal_stencil(
      grid, lon, sin_lat, 'linear', lat_bounds=lat_bounds
  )
  lon_idx, lon_w = h_stencil.lon_indices, h_stencil.lon_weights
  lat_w = h_stencil.lat_weights
  wind_ext, first_row, first_center = _source_buffer(wind, grid)
  sd_ext, _, first_boundary = _source_buffer(sigma_dot, grid)
  lat_idx = _relative_to(h_stencil.lat_indices, first_row)
  ext_size = wind_ext.shape[-1]
  is_tpu = targets_tpu(grid)
  lvl_c_idx, lvl_c_w, _, _, _ = vertical_stencil(
      sigma,
      jnp.asarray(centers),
      'linear',
      is_tpu=is_tpu,
      sigma_bounds=centers_bounds,
  )
  lvl_b_idx, lvl_b_w, _, _, _ = vertical_stencil(
      sigma,
      jnp.asarray(boundaries),
      'linear',
      is_tpu=is_tpu,
      sigma_bounds=boundaries_bounds,
  )
  lvl_c_idx = _relative_to(lvl_c_idx, first_center)
  lvl_b_idx = _relative_to(lvl_b_idx, first_boundary)
  wind_c = jnp.moveaxis(wind_ext, 0, -1).reshape(-1, wind_ext.shape[0])
  sd_flat = sd_ext.reshape(-1)
  stride_z = grid.longitude_nodes * ext_size
  x_base = [xi * ext_size for xi in lon_idx]
  lat_w_exp = [w[..., jnp.newaxis] for w in lat_w]
  lon_w_exp = [w[..., jnp.newaxis] for w in lon_w]

  acc_w = 0.0
  acc_sd = 0.0
  for a in range(2):
    zc_a = lvl_c_idx[a] * stride_z
    zb_a = lvl_b_idx[a] * stride_z
    wx = 0.0
    sx = 0.0
    for b in range(2):
      zxcb = zc_a + x_base[b]
      zxbb = zb_a + x_base[b]
      wy = 0.0
      sy = 0.0
      for c in range(2):
        wy = (
            wy
            + jnp.take(wind_c, zxcb + lat_idx[c], axis=0, mode='clip')
            * lat_w_exp[c]
        )
        sy = (
            sy
            + jnp.take(sd_flat, zxbb + lat_idx[c], axis=0, mode='clip')
            * lat_w[c]
        )
      wx = wx + wy * lon_w_exp[b]
      sx = sx + sy * lon_w[b]
    acc_w = acc_w + wx * lvl_c_w[a][..., jnp.newaxis]
    acc_sd = acc_sd + sx * lvl_b_w[a]
  wind = jnp.moveaxis(acc_w.reshape(*shape, -1), -1, 0)
  return wind, acc_sd.reshape(shape)
