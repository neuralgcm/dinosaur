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

"""Pallas (TPU) implementation of semi-Lagrangian interpolation.

This is `method='pallas'` of the public API in `semi_lagrangian`: the same
interpolants and the same window clamps as `method='matmul'`, evaluated by a
custom kernel of elementwise multiply-adds instead of matrix products.

Layout. A TPU vector register holds 8 sublanes by 128 lanes. The kernel spreads
two axes over it in strides ("lifted" axes):

    longitude i = p + P * lane      (P = longitude_nodes / lanes in use)
    level     k = m + M * sublane   (M = levels / 8)

so that the register holding the queries `(m, p)` of an arrival row finds
their sources shifted by any number of levels, rows or longitudes in another
whole register, `(m + dk, p + di)`. Shifting never moves data between lanes,
except when a shifted `p` or `m` leaves its range and the register wraps
around by one lane or sublane. The lane wraps are slow, so they are done once
per source row, into columns `p` that extend a few cells to either side; the
sublane wraps are cheap and done on the fly. Registers that reach further do the
lane wraps on the fly, too.

Stencils. The kernel gets the queries and computes their stencils itself, with
the functions 'matmul' uses, from tables of the constants of the cells in each
row's and level's window.

Adaptive windows. A register's queries depart from nearby cells. The kernel only
loops over the cells between the first and last one they reach along each axis,
so its cost follows the displacements that occur and not the size of the window,
which merely limits them.

Polar rows. The displacement in longitude cells is unbounded towards the poles,
so queries may be displaced by any number of them. Few registers reach more than
a dozen columns. These loop over the columns in groups, `_WIDE_COLUMNS` at a
time, so that the size of the grid doesn't add to the size of the program.

Derivatives. There are three kernels: one interpolates, one gives the tangent of
the outputs for tangents of fields and queries, and the last is the adjoint of
the second. Because sources and queries line up by whole registers, the adjoint
needs no scatter: every register of cotangents is multiplied by weights and
added to registers of a second ring, from which each source row is written when
it leaves the window. Higher derivatives are sums of calls of the same kernels
with derivatives of the weights. The rest (halos, clamping) is differentiated by
JAX. The vertical nodes and the bound reference of the limiter are taken as
constant.

Batching. `jax.vmap` adds an axis to the grid of kernel calls, as if every batch
element had its own departure points. Stack fields that share them as channels
instead, so that they share the stencils.

Two-dimensional interpolation. Fields of a single level use the same kernel,
with bands of latitudes in place of levels (`_interpolate_bands`), so that they
fill the sublanes too. Several levels are a batch.

Scratch memory. The kernel is planned from an estimate of the memory it needs.
Channels that don't fit are interpolated in turn, and so are slabs of levels of
deep grids. If a single channel of a thin slab doesn't fit, the kernel raises an
error. Batches don't change the plan, since calls run in turn and reuse the
memory.
"""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import functools
import math
from typing import Literal, NamedTuple

from dinosaur import lagrange_interpolation
from dinosaur import semi_lagrangian_matmul
from dinosaur import spherical_harmonic
from dinosaur import typing
import jax
from jax import lax
from jax.experimental import layout as jax_layout
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.extend import core
from jax.interpreters import ad
from jax.interpreters import batching
from jax.interpreters import mlir
import jax.numpy as jnp
import numpy as np

Array = typing.Array
P = jax.sharding.PartitionSpec

_LANES = 128
_SUBLANES = 8
_REGISTER = (_SUBLANES, _LANES)

# Whether to run the kernel in the Pallas interpreter on other platforms than
# TPU, instead of raising an error. This is very slow: for tests only.
_INTERPRET = False

# On-chip memory (VMEM) of one kernel call, as a part of what a core of the TPU
# has. Channels that do not fit are interpolated in turn, each call computing
# the stencils again, so more memory is faster, but on v5e not beyond 80%.
_VMEM_FRACTION = 0.8

# The compiler's default limit, for TPUs that JAX does not know or that have no
# more than this.
_DEFAULT_SCRATCH_BYTES = 2**24

# Overrides the above if not None: for tests.
_SCRATCH_BYTES = None

# Part of this memory that kernels are planned to use.
_SCRATCH_FRACTION = 0.9

# Largest numbers of steps and of rows in the ring for `ring_row`.
_MAX_STEPS = 4096
_MAX_RING_ROWS = 250

# Largest number of levels to interpolate in one kernel call, including halos,
# if not None: for tests.
_MAX_SLAB_LEVELS = None

# Largest number of registers of queries for which stencils are computed at a
# time, unless a level needs more.
_BATCH = 16

# Assumed costs of a step, and of preparing and reading a register of a source,
# relative to multiplying a register by a weight.
_STEP_COST = 100
_SOURCE_COST = 30

# Registers to store a stencil: first position, cell and up to 4 weights. The
# adjoint kernel also stores up to 4 derivatives.
_STENCIL_REGISTERS = 6
_ADJOINT_STENCIL_REGISTERS = 10

# The numbers of longitude columns the innermost loop is unrolled for.
_COLUMN_COUNTS = (4, 5, 6, 8, 12)

# Registers whose queries reach more columns, or columns that are further away
# than those in the ring, loop over all of them, this many at a time.
_WIDE_COLUMNS = 8

# Displacements in longitude cells for which the ring may have all columns, from
# fast to small.
_RING_SHIFTS = (8, 3, 1)

# Number of rows next to each pole that shards along latitude interpolate
# together. 0 turns this off.
_SHARED_POLAR_ROWS = 2


@dataclasses.dataclass(frozen=True, eq=False)
class _Source:
  """Channels on one set of vertical nodes.

  Attributes:
    values: [channel, level, longitude, latitude] fields.
    nodes: [level] vertical nodes.
    order: vertical interpolation order, or 'none' to stay on the level.
    limited_start: first channel the quasi-monotone limiter applies to.
    reference: [level] bound reference of the limiter, or None.
  """

  values: jax.Array
  nodes: jax.Array
  order: Literal['none', 'linear', 'cubic']
  limited_start: int
  reference: jax.Array | None = None

  @property
  def num_channels(self) -> int:
    return self.values.shape[0]


@dataclasses.dataclass(frozen=True, eq=False)
class _Block:
  """The arrival rows and levels to interpolate: all of them, or a shard's.

  Attributes:
    rows: [row] global latitude rows of the arrival rows.
    levels: [level] global levels of the arrival levels.
    row_origin: latitude row of the first row of the sources, relative to the
      first arrival row.
  """

  rows: Array
  levels: Array
  row_origin: int


class _Queries(NamedTuple):
  """Departure points, arrays of shape [level, row, lon].

  Attributes:
    lon: displacement from the arrival longitude, in grid cells.
    lat: latitude.
    sigma: vertical position.
  """

  lon: jax.Array
  lat: jax.Array
  sigma: jax.Array


def _scratch_bytes() -> int:
  """On-chip memory that one kernel call may use."""
  if _SCRATCH_BYTES is not None:
    return _SCRATCH_BYTES
  try:
    capacity = pltpu.get_tpu_info().vmem_capacity_bytes
  except (AttributeError, ValueError):  # An older JAX, or another device.
    return _DEFAULT_SCRATCH_BYTES
  return max(int(_VMEM_FRACTION * capacity), _DEFAULT_SCRATCH_BYTES)


def _stencil_size(order: str) -> int:
  return {'none': 1, 'linear': 2, 'cubic': 4}[order]


def _below(order: str) -> int:
  """Number of stencil nodes below the bracketing cell."""
  return 1 if order == 'cubic' else 0


def _round_up(x: int, multiple: int) -> int:
  return -(-x // multiple) * multiple


def _pin_layout(x: jax.Array, contiguous_axis: int = -1) -> jax.Array:
  """Asks XLA to store `x`, and its cotangent, with one axis contiguous.

  Left to itself, XLA often picks layouts that make the next transpose several
  times slower.
  """
  axes = list(range(1, x.ndim + 1))
  axes.append(axes.pop(contiguous_axis))
  layout = jax_layout.Layout((0, *axes))
  # Arrays that a jitted function returns right after `with_layout_constraint`
  # are read incorrectly by the next one (at least in JAX 0.11.2 and 0.12.2). The
  # extra axis, which costs nothing, makes sure that neither the result nor its
  # cotangent is such an array.
  x = lax.expand_dims(x, [0])
  return lax.squeeze(jax_layout.with_layout_constraint(x, layout), [0])


def _pin_nodal_layout(x: jax.Array) -> jax.Array:
  """Pins an array [..., longitude, latitude], with longitudes contiguous.

  The layouts inside the kernel's wrapper spread to the code around it if they
  are not stopped. With levels contiguous, which TPUs pad to multiples of 128,
  arrays leave the on-chip memory and a time step takes 1.7 times as long. So
  both the inputs and the results of the kernel are pinned.
  """
  return _pin_layout(x, contiguous_axis=-2)


def _pad_edge(x: jax.Array, axis: int, count: int) -> jax.Array:
  """Repeats the last element of `axis`; unlike `jnp.pad`, free for no count."""
  if not count:
    return x
  last = lax.slice_in_dim(x, x.shape[axis] - 1, None, axis=axis)
  return jnp.concatenate([x, jnp.repeat(last, count, axis=axis)], axis=axis)


def _sum(xs):
  return functools.reduce(jnp.add, xs)


def _lon_displacement(
    grid: spherical_harmonic.Grid, lon: jax.Array
) -> jax.Array:
  """Displacement of `lon` [..., lon, row] in cells, the shortest way round."""
  n_lon = lon.shape[-2]
  first = float(grid.nodal_axes[0][0])
  arrival = np.arange(n_lon, dtype=lon.dtype)[:, np.newaxis]
  cells = (lon - first) * np.asarray(n_lon / (2 * np.pi), lon.dtype) - arrival
  return cells - n_lon * jnp.round(cells / n_lon)


def _latitude_table(
    grid: spherical_harmonic.Grid,
    order: str,
    rows: Array,
    shift: int,
    dtype: jnp.dtype,
) -> jax.Array:
  """[row, column] constants of the cells in the windows of arrival `rows`.

  The columns are the lower edges of all cells but the first, and then the
  constants of every cell (`_lookup_cells`). Cells are numbered relative to the
  one that starts at the arrival row.
  """
  nodes = lagrange_interpolation.latitude_halo_axis(grid)
  table = jnp.asarray(
      lagrange_interpolation.latitude_cell_table(nodes, order, False, dtype),
      dtype,
  )
  first = _below(order)  # The first cell with a complete stencil.
  last = first + table.shape[0] - 1
  rows = jnp.asarray(rows)[:, jnp.newaxis] + lagrange_interpolation.HALO_WIDTH
  cells = rows + np.arange(-shift, shift + 1)
  # Windows may extend beyond the usable cells, which no query lies in.
  edges = jnp.asarray(nodes, dtype)[jnp.clip(cells, 0, last)]
  edges = jnp.where(cells <= first, -jnp.inf, edges)
  edges = jnp.where(cells > last, jnp.inf, edges)
  constants = table[jnp.clip(cells, first, last) - first]
  constants = constants.at[..., _cell_column(order)].add(-rows.astype(dtype))
  return jnp.concatenate(
      [edges[:, 1:], constants.reshape(constants.shape[0], -1)], axis=1
  ).astype(dtype)


def _level_table(
    source: _Source, levels: Array, shift: int, dtype: jnp.dtype
) -> jax.Array:
  """[level, column] constants of the cells in the windows of arrival `levels`.

  The columns are the clamp bounds, those of `_latitude_table`, and the arrival
  level.
  """
  if source.order == 'none':
    return levels[:, jnp.newaxis].astype(dtype)
  nodes = source.nodes.astype(dtype)
  bounds = lagrange_interpolation.level_clamp_bounds(
      source.nodes, nodes.shape[0], shift, dtype
  )
  num_cells = min(2 * shift + 1, nodes.shape[0] - 1)
  first = jnp.clip(levels - shift, 0, nodes.shape[0] - 1 - num_cells)
  cells = first[:, jnp.newaxis] + np.arange(num_cells)
  table = lagrange_interpolation.vertical_cell_table(nodes, source.order)
  columns = [
      *(x[levels, jnp.newaxis] for x in bounds),
      nodes[cells[:, 1:]],
      table[cells].reshape(cells.shape[0], -1),
      levels[:, jnp.newaxis],
  ]
  return jnp.concatenate([x.astype(dtype) for x in columns], axis=1)


def _num_level_columns(source: _Source, shift: int) -> int:
  if source.order == 'none':
    return 1
  num_cells = min(2 * shift + 1, source.nodes.shape[0] - 1)
  width = _num_constants(source.order, vertical=True)
  return 2 + num_cells - 1 + num_cells * width + 1


def _cell_column(order: str) -> int:
  """Column of the cell number in the tables of `lagrange_interpolation`."""
  return 2 if order == 'linear' else 8


def _num_constants(order: str, *, vertical: bool = False) -> int:
  """Number of constants per cell in the tables of `lagrange_interpolation`."""
  return 3 if order == 'linear' else 9 + 2 * vertical


def _lookup_cells(
    x: jax.Array, columns: Sequence[jax.Array], num_constants: int
) -> Sequence[jax.Array]:
  """Constants of the cell that each `x` lies in, from the columns of a table.

  The windows have few cells, so comparing `x` with the edges of each is cheap.
  """
  num_cells = (len(columns) + 1) // (num_constants + 1)
  edges, constants = columns[: num_cells - 1], columns[num_cells - 1 :]
  values = constants[:num_constants]
  for n, edge in enumerate(edges, start=1):
    above = x >= edge
    cell = constants[n * num_constants : (n + 1) * num_constants]
    values = [jnp.where(above, c, v) for c, v in zip(cell, values)]
  return values


#  Stencils: functions from the position along an axis to the weights, the first
#  node relative to the arrival point, and the number of nodes below the cell.


def _longitude_stencil(lon: jax.Array, order: str, lon_shift: int):
  """Stencil of displacements, clamped to cells [-lon_shift, lon_shift - 1]."""
  limit = float(lon_shift)
  lon = jnp.where(jnp.abs(lon) > limit, jnp.sign(lon) * limit, lon)
  cell = jnp.minimum(jnp.floor(lon), limit - 1)
  weights = lagrange_interpolation.uniform_lagrange_weights(lon - cell, order)
  return weights, (cell - _below(order), _below(order))


def _latitude_stencil(lat: jax.Array, columns: Sequence[jax.Array], order: str):
  """Stencil of latitudes, from the columns of the `_latitude_table`."""
  constants = _lookup_cells(lat, columns, _num_constants(order))
  cell, weights, _ = lagrange_interpolation.latitude_stencil_from_constants(
      lat, constants, order, False
  )
  return weights, (cell - _below(order), _below(order))


def _vertical_stencil(
    sigma: jax.Array, columns: Sequence[jax.Array], order: str, num_nodes: int
):
  """Stencil of vertical positions, from the columns of the `_level_table`."""
  if order == 'none':
    return (jnp.ones_like(sigma),), (jnp.zeros_like(sigma),) * 2
  lower, upper, *columns, level = columns
  sigma = jnp.minimum(jnp.maximum(sigma, lower), upper)
  stencil = lagrange_interpolation.vertical_stencil_from_constants(
      sigma,
      _lookup_cells(sigma, columns, _num_constants(order, vertical=True)),
      num_nodes,
      order,
      False,
  )
  start = stencil.indices[0] - level.astype(jnp.int32)
  return stencil.weights, (start, stencil.bracket_offset)


#  =============================================================================
#  The kernel.
#  =============================================================================


@dataclasses.dataclass(frozen=True)
class _Lift:
  """Placement of the level and longitude axes in registers.

  Attributes:
    num_levels: number of levels L.
    num_lons: number of longitudes N.
    m: levels per sublane, `ceil(L / 8)`.
    p: longitudes per lane; the first `N / p` lanes are in use.
  """

  num_levels: int
  num_lons: int
  m: int
  p: int

  @classmethod
  def create(cls, num_levels: int, num_lons: int) -> _Lift:
    p = -(-num_lons // _LANES)
    while num_lons % p:
      p += 1
    return cls(num_levels, num_lons, -(-num_levels // _SUBLANES), p)

  @property
  def lanes(self) -> int:
    return self.num_lons // self.p

  @property
  def registers(self) -> int:
    return self.m * self.p

  @property
  def batch_levels(self) -> int:
    """How many `m` stencils are computed for at a time: a divisor of `m`."""
    limit = max(1, _BATCH // self.p)
    return max(n for n in range(1, limit + 1) if self.m % n == 0)

  @property
  def batch_registers(self) -> int:
    return self.batch_levels * self.p

  def level_order(self, num_levels: int) -> np.ndarray:
    """Which of `num_levels` levels is at every [sublane, m].

    The last level pads the others. One level more than there are sublanes in
    all registers takes sublane 0 of an additional register `m = M`, whose other
    sublanes repeat register `m = 0`.
    """
    order = np.arange(_SUBLANES * self.m).reshape(_SUBLANES, self.m)
    if num_levels > order.size:
      order = np.concatenate([order, order[:, :1]], axis=1)
      order[0, -1] = num_levels - 1
    return np.minimum(order, num_levels - 1)

  # Between fields and registers there are "columns" [row, lon, field * sublane
  # * m]. This makes two transposes of large contiguous blocks, which are faster
  # than a single one of small blocks.

  def to_columns(self, x: jax.Array) -> jax.Array:
    """[field, level, lon, row] -> [row, lon, column]."""
    order = self.level_order(x.shape[1]).ravel()
    if not np.array_equal(order, np.arange(x.shape[1])):
      x = x[:, order]
    x = x.transpose(3, 2, 0, 1)
    return _pin_layout(x.reshape(x.shape[:2] + (-1,)))

  def from_columns(self, x: jax.Array) -> jax.Array:
    """[row, lon, column] -> [field, level, lon, row]."""
    x = _pin_layout(x).transpose(2, 1, 0)
    x = x.reshape((-1, self.m * _SUBLANES) + x.shape[1:])
    return x[:, : self.num_levels]

  def to_registers(self, x: jax.Array, num_fields: int) -> jax.Array:
    """[row, lon, column] -> [row, field, m * p * 8, 128]."""
    x = _pin_layout(x)
    shape = (x.shape[0], self.lanes, self.p, num_fields, _SUBLANES, -1)
    x = x.reshape(shape).transpose(0, 3, 5, 2, 4, 1)
    x = _pad_edge(x, 5, _LANES - self.lanes)
    return x.reshape(x.shape[:2] + (-1, _LANES))

  def from_registers(self, x: jax.Array) -> jax.Array:
    """[row, field * m * p * 8, 128] -> [row, lon, column]."""
    shape = (x.shape[0], -1, self.m, self.p, _SUBLANES, self.lanes)
    x = x[..., : self.lanes].reshape(shape).transpose(0, 5, 3, 1, 4, 2)
    return _pin_layout(x.reshape(x.shape[0], self.num_lons, -1))

  def levels(self, x: jax.Array) -> jax.Array:
    """[level, column] -> [m * column * 8, 128], alike in all lanes."""
    x = x[self.level_order(x.shape[0])].transpose(1, 2, 0).reshape(-1, 1)
    return jnp.broadcast_to(x, x.shape[:-1] + (_LANES,))


@dataclasses.dataclass(frozen=True)
class _KernelSource:
  """Static description of a `_Source` in the kernel.

  Attributes:
    channels: number of channels.
    limited_start: first limited channel.
    has_reference: whether the limiter has a bound reference.
    extra_level: whether the source has one level more than the registers, see
      `_Lift.level_order`.
    num_nodes: number of vertical nodes.
    table_columns: number of columns of the `_level_table`.
    order: vertical order.
  """

  channels: int
  limited_start: int
  has_reference: bool
  extra_level: bool
  num_nodes: int
  table_columns: int
  order: str

  def slice_channels(self, start: int, stop: int) -> _KernelSource:
    limited_start = min(max(self.limited_start - start, 0), stop - start)
    return dataclasses.replace(
        self,
        channels=stop - start,
        limited_start=limited_start,
        has_reference=self.has_reference and limited_start < stop - start,
    )


@dataclasses.dataclass(frozen=True)
class _KernelLayout:
  """Static geometry of the kernel.

  Attributes:
    lift: register layout of the queries.
    sources: the sources.
    order: horizontal interpolation order.
    lat_shift: latitude window half-width.
    level_shift: vertical window half-width.
    num_rows: number of arrival rows.
    bands: whether levels are bands of latitudes, each with a `_latitude_table`.
    ring_shift: displacement in longitude cells up to which the ring has all
      columns.
    derivative: order of the derivative of the weights along each axis:
      longitude, latitude and vertical.
    output_mask: whether to output where the limiter is active, not values.
  """

  lift: _Lift
  sources: tuple[_KernelSource, ...]
  order: str
  lat_shift: int
  level_shift: int
  num_rows: int
  bands: bool = False
  ring_shift: int = _RING_SHIFTS[0]
  derivative: tuple[int, int, int] = (0, 0, 0)
  output_mask: bool = False

  @property
  def num_steps(self) -> int:
    return self.num_rows + self.window_rows - 1

  @property
  def lon_shift(self) -> int:
    """Largest displacement in longitude cells: half way round."""
    return self.lift.num_lons // 2

  @property
  def first_column(self) -> int:
    return -self.ring_shift - _below(self.order)

  @property
  def ring_window(self) -> int:
    """Columns that queries displaced by at most `ring_shift` can reach."""
    return 2 * self.ring_shift - 1 + _stencil_size(self.order)

  @property
  def num_columns(self) -> int:
    """Longitude columns of a source row in the ring."""
    return self.lift.p + self.ring_window - 1

  @property
  def window_columns(self) -> int:
    """Largest number of columns the queries of a register can reach."""
    columns = 2 * self.lon_shift - 1 + _stencil_size(self.order)
    return -(-columns // _WIDE_COLUMNS) * _WIDE_COLUMNS

  @property
  def window_rows(self) -> int:
    return 2 * self.lat_shift + _stencil_size(self.order)

  @property
  def ring_rows(self) -> int:
    """Source rows held in the ring."""
    return self.window_rows

  def ring_row(self, step: jax.Array) -> jax.Array:
    """`step % ring_rows` without a slow division, up to `_MAX_STEPS`."""
    n = self.ring_rows
    return step - n * ((step * (2**20 // n + 1)) >> 20)

  @property
  def lat_table_columns(self) -> int:
    num_cells = 2 * self.lat_shift + 1
    return num_cells - 1 + num_cells * _num_constants(self.order)

  @property
  def ring_levels(self) -> int:
    return self.lift.m + max(s.extra_level for s in self.sources)

  @property
  def column_counts(self) -> tuple[int, ...]:
    low, high = _stencil_size(self.order), self.ring_window
    return tuple(sorted({min(max(n, low), high) for n in _COLUMN_COUNTS}))

  @property
  def limited(self) -> bool:
    return any(s.limited_start < s.channels for s in self.sources)

  def ring_registers(self, channels: int) -> int:
    return self.ring_rows * channels * self.ring_levels * self.num_columns


class _Position(NamedTuple):
  """What the queries of a register reach.

  Attributes:
    row: first row, in the ring. Negative ones count from its end.
    num_lat: number of rows.
    level: first level, relative to the sublane's register `m = 0`.
    num_level: number of levels.
    column: first column.
    case: index in `column_counts` of the number of columns, or their number if
      the columns are not in the ring as they are.
    num_chunks: how many times `_WIDE_COLUMNS` columns to visit in that case.
    offset: first column to visit, relative to `column`.
    is_first: 1 for the first chunk of columns, 0 for others.
    wide: whether this is that case.
  """

  row: jax.Array
  num_lat: jax.Array
  level: jax.Array
  num_level: jax.Array
  column: jax.Array
  case: jax.Array
  num_chunks: jax.Array
  offset: jax.Array | int = 0
  is_first: jax.Array | float = 1.0
  wide: bool = False


def _load(ref, register):
  return ref[pl.ds(register * _SUBLANES, _SUBLANES), :]


def _store(ref, register, value):
  ref[pl.ds(register * _SUBLANES, _SUBLANES), :] = value


def _divide_column(column: jax.Array, num_p: int) -> jax.Array:
  """`column // num_p` for `0 <= column < 512 * num_p`.

  Dividing integers is slow on TPU: it took 10% of a time step on a grid with
  384 longitudes.
  """
  if num_p & (num_p - 1) == 0:
    return column >> int(math.log2(num_p))
  if num_p > 64:  # The product below may be inexact.
    return column // num_p
  return (column * -(-(2**21) // num_p)) >> 21


def _shift_lanes(y: jax.Array, shift: int, lanes: int) -> jax.Array:
  """`y[:, (lane + shift) % lanes]` for the first `lanes` lanes."""
  if shift == 0:
    return y
  rolled = pltpu.roll(y, -shift % _LANES, 1)
  if lanes == _LANES:
    return rolled
  wrap = -lanes if shift > 0 else lanes
  wrapped = pltpu.roll(y, -(shift + wrap) % _LANES, 1)
  lane = lax.broadcasted_iota(jnp.int32, _REGISTER, 1)
  inside = lane < lanes - shift if shift > 0 else lane >= -shift
  return jnp.where(inside, rolled, wrapped)


def _rotate_lanes(y: jax.Array, shift: jax.Array, lanes: int) -> jax.Array:
  """As `_shift_lanes`, for a traced shift from 0 to `lanes`."""
  rolled = pltpu.roll(y, (_LANES - shift) & (_LANES - 1), 1)
  if lanes == _LANES:
    return rolled
  wrapped = pltpu.roll(y, (lanes - shift) & (_LANES - 1), 1)
  lane = lax.broadcasted_iota(jnp.int32, _REGISTER, 1)
  return jnp.where(lane < lanes - shift, rolled, wrapped)


def _make_kernels(layout: _KernelLayout):
  """Returns the bodies of the kernel, of its derivative and of its adjoint.

  The grid is one axis of steps, each of which puts one source row into the
  ring. From step `window_rows - 1` on, a step then interpolates one arrival row,
  whose window is complete by then.

  The adjoint kernel does the same steps. It has a second ring, for the
  cotangents of the source rows, to which every arrival row adds its part. A row
  is complete, and written, when it leaves the window.

  The kernel of the derivative has a second ring for the tangents of the source
  rows.
  """
  lift, order = layout.lift, layout.order
  num_m, num_p = lift.m, lift.p
  size = _stencil_size(order)
  first_column, num_columns = layout.first_column, layout.num_columns
  first_window = -layout.ring_shift - _below(order)
  last_window = first_window + layout.ring_window
  counts = layout.column_counts
  sources = layout.sources
  offsets = [sum(s.channels for s in sources[:g]) for g in range(len(sources))]
  total = sum(s.channels for s in sources)

  def ring_register(row, channel, m, column):
    index = ((row * total + channel) * layout.ring_levels + m) * num_columns
    return index + (column - first_column)

  def ingest(fields, ring, step):
    row = layout.ring_row(step)
    for g, source in enumerate(sources):
      ms = num_m + source.extra_level
      for c in range(source.channels):
        for column in range(first_column, first_column + num_columns):
          p = column % num_p
          for m in range(ms):
            y = _load(fields[g], (c * ms + m) * num_p + p)
            y = _shift_lanes(y, (column - p) // num_p, lift.lanes)
            register = ring_register(row, offsets[g] + c, m, column)
            ring[pl.ds(register * _SUBLANES, _SUBLANES), :] = y

  def put_weights(ref, start, weights, count, cell=None, mask_ref=None):
    """Writes the weight, and cell membership, of each of `count` positions."""

    def body(t, _):
      at = pl.ds(t * _SUBLANES, _SUBLANES)
      ref[at, :] = _sum(
          [jnp.where(start + n == t, w, 0.0) for n, w in enumerate(weights)]
      )
      if mask_ref is not None:
        inside = (start + cell == t) | (start + cell + 1 == t)
        mask_ref[at, :] = jnp.where(inside, 1.0, 0.0)
      return _

    lax.fori_loop(0, count, body, 0)

  def update_bounds(old, new, inside):
    """Includes the bounds `new` where `inside`.

    Bounds are `(lower, upper)`, then optionally the numbers of points that
    attain each, and the sums of the tangents of these points.
    """

    def combine(old, new, choose):
      result = choose(old[0], new[0])
      pick = lambda x, y: jnp.where(x[0] == result, y, 0.0)
      rest = [pick(old, x) + pick(new, y) for x, y in zip(old[1:], new[1:])]
      return [result, *rest]

    lower = combine(old[0::2], new[0::2], jnp.minimum)
    upper = combine(old[1::2], new[1::2], jnp.maximum)
    combined = [x for pair in zip(lower, upper) for x in pair]
    return tuple(jnp.where(inside, x, y) for x, y in zip(combined, old))

  def is_clipped(value, lower, upper):
    return value < lower, value > upper

  def interpolate(g, refs, v, position, num_lon, channels, count_ties=False):
    """Interpolates a register of queries in some channels of a source.

    Returns:
      Per channel `(value,)`, or `(value, lower, upper)` if it is limited, with
      the number of points that attain either bound added if `count_ties`; then
      the bound reference at the departure level, and its derivative.
    """
    ring, reference, scratch = refs
    source = sources[g]
    limited = {c: c >= source.limited_start for c in channels}
    any_limited = any(limited.values())
    lon_w, lat_w, level_w, lon_c, lat_c, level_c = scratch[:6]
    zero = jnp.zeros(_REGISTER, jnp.float32)
    inf = jnp.full(_REGISTER, jnp.inf, jnp.float32)
    bounds = (inf, -inf) + ((zero, zero) if count_ties else ())
    initial = tuple(
        (zero,) + bounds if limited[c] else (zero,) for c in channels
    ) + ((zero, zero),)

    def level_body(position, iz, acc):
      slot, there, back = source_level(source, position, iz)
      w_lon = [there(_load(lon_w, position.offset + n)) for n in range(num_lon)]
      if any_limited:
        c_lon = [
            there(_load(lon_c, position.offset + n)) > 0 for n in range(num_lon)
        ]

      def row_body(ir, inner):
        w = there(_load(lat_w, ir))
        if any_limited:
          c_row = there(_load(lat_c, ir)) > 0
        result = []
        for i, c in enumerate(channels):
          base = source_register(g, position, ir, c, slot)
          ys = [load_column(ring, base, n, position) for n in range(num_lon)]
          value = inner[i][0] + w * _sum([a * y for a, y in zip(w_lon, ys)])
          extrema = inner[i][1:]
          if limited[c]:
            for inside, y in zip(c_lon, ys):
              new = (y, y) + ((1.0, 1.0) if count_ties else ())
              extrema = update_bounds(extrema, new, inside & c_row)
          result.append((value,) + extrema)
        return tuple(result) + inner[-1:]

      inner = lax.fori_loop(0, position.num_lat, row_body, initial)
      w = _load(level_w, iz)
      shift = zero
      if any_limited:
        c_level = _load(level_c, iz) > 0
        if source.has_reference:
          shift = back(_load(reference, slot))
      result = []
      for i, c in enumerate(channels):
        value = acc[i][0] + w * back(inner[i][0])
        extrema = acc[i][1:]
        if limited[c]:
          new = [back(x) for x in inner[i][1:]]
          new[:2] = [x + shift for x in new[:2]]
          extrema = update_bounds(extrema, new, c_level)
        result.append((value,) + extrema)
      departure_shift, derivative = acc[-1]
      if source.has_reference:
        shift = shift * position.is_first
        departure_shift = departure_shift + w * shift
        if count_ties:
          derivative = derivative + _load(scratch[8], iz) * shift
      return tuple(result) + ((departure_shift, derivative),)

    return loop_over_levels(position, level_body, initial)

  def loop_over_levels(position, level_body, initial):
    """Loops over the levels, for every chunk of columns."""

    def chunk_body(position, acc):
      body = functools.partial(level_body, position)
      return lax.fori_loop(0, position.num_level, body, acc)

    if not position.wide:
      return chunk_body(position, initial)
    return lax.fori_loop(
        0,
        position.num_chunks,
        lambda n, acc: chunk_body(
            position._replace(
                offset=n * _WIDE_COLUMNS,
                is_first=(n == 0).astype(jnp.float32),
            ),
            acc,
        ),
        initial,
    )

  def interpolate_source(g, refs, out, v, visited):
    channels = range(sources[g].channels)

    def nest(num_lon, wide):
      def run():
        position = visited._replace(wide=wide)
        *acc, (shift, _) = interpolate(g, refs, v, position, num_lon, channels)
        for c in channels:
          value, *bounds = acc[c]
          if layout.output_mask:
            value = jnp.zeros(_REGISTER, jnp.float32)
            if bounds:
              below, above = is_clipped(acc[c][0] + shift, *bounds)
              value = jnp.where(below | above, 1.0, 0.0)
          elif bounds:
            value = jnp.minimum(
                jnp.maximum(value + shift, bounds[0]), bounds[1]
            )
            value = value - shift
          _store(out, (offsets[g] + c) * lift.registers + v, value)

      return run

    switch_columns(visited.case, nest)

  def push_forward_source(g, refs, tangent_refs, out, v, visited):
    """Interpolates the tangents of a register of queries and their sources."""
    ring, reference, scratch = refs
    ring_tangent, query_tangents = tangent_refs
    source = sources[g]
    channels = range(source.channels)
    lon_w, lat_w, level_w, lon_c, lat_c, level_c, lon_d, lat_d, level_d = (
        scratch
    )
    any_limited = source.limited_start < source.channels
    zero = jnp.zeros(_REGISTER, jnp.float32)
    inf = jnp.full(_REGISTER, jnp.inf, jnp.float32)
    no_bounds = (inf, -inf, zero, zero, zero, zero)

    def initial(size):
      return tuple(
          ((zero,) * size, no_bounds if c >= source.limited_start else ())
          for c in channels
      )

    def nest(num_lon, wide):
      def run():
        position = visited._replace(wide=wide)
        d_lon, d_lat, d_sigma = [_load(x, v) for x in query_tangents]

        def level_body(position, iz, acc):
          slot, there, back = source_level(source, position, iz)
          w_lon = [
              there(_load(lon_w, position.offset + n)) for n in range(num_lon)
          ]
          dw_lon = [
              there(_load(lon_d, position.offset + n)) for n in range(num_lon)
          ]
          if any_limited:
            c_lon = [
                there(_load(lon_c, position.offset + n)) > 0
                for n in range(num_lon)
            ]

          def row_body(ir, inner):
            w = there(_load(lat_w, ir))
            dw = there(_load(lat_d, ir))
            if any_limited:
              c_row = there(_load(lat_c, ir)) > 0
            result = []
            for c in channels:
              base = source_register(g, position, ir, c, slot)
              ys, dys = [
                  [load_column(r, base, n, position) for n in range(num_lon)]
                  for r in (ring, ring_tangent)
              ]
              along = _sum([a * y for a, y in zip(w_lon, ys)])
              across = _sum([a * y for a, y in zip(dw_lon, ys)])
              tangent = _sum([a * y for a, y in zip(w_lon, dys)])
              terms = (w * along, w * across, dw * along, w * tangent)
              sums, bounds = inner[c]
              if bounds:
                for inside, y, dy in zip(c_lon, ys, dys):
                  new = (y, y, 1.0, 1.0, dy, dy)
                  bounds = update_bounds(bounds, new, inside & c_row)
              sums = tuple(a + b for a, b in zip(sums, terms))
              result.append((sums, bounds))
            return tuple(result)

          inner = lax.fori_loop(0, position.num_lat, row_body, initial(4))
          *acc, (shift, d_shift) = acc
          w, dw = _load(level_w, iz), _load(level_d, iz)
          level_shift = zero
          if source.has_reference:
            level_shift = back(_load(reference, slot))
          result = []
          for c in channels:
            sums, new_bounds = jax.tree.map(back, inner[c])
            value, by_lon, by_lat, tangent = sums
            (total, total_tangent), bounds = acc[c]
            tangent = tangent + by_lon * d_lon + by_lat * d_lat
            total_tangent = total_tangent + w * tangent + dw * value * d_sigma
            if bounds:
              total = total + w * value
              lower, upper, *rest = new_bounds
              new_bounds = (lower + level_shift, upper + level_shift, *rest)
              bounds = update_bounds(bounds, new_bounds, _load(level_c, iz) > 0)
            result.append(((total, total_tangent), bounds))
          level_shift = level_shift * position.is_first
          shifts = (shift + w * level_shift, d_shift + dw * level_shift)
          return tuple(result) + (shifts,)

        *acc, (shift, d_shift) = loop_over_levels(
            position, level_body, initial(2) + ((zero, zero),)
        )
        for c in channels:
          (value, tangent), bounds = acc[c]
          if bounds:
            lo, hi, num_lo, num_hi, d_lo, d_hi = bounds
            below, above = is_clipped(value + shift, lo, hi)
            bound = jnp.where(
                below,
                d_lo / jnp.maximum(num_lo, 1.0),
                d_hi / jnp.maximum(num_hi, 1.0),
            )
            tangent = jnp.where(
                below | above, bound - d_shift * d_sigma, tangent
            )
          _store(out, (offsets[g] + c) * lift.registers + v, tangent)

      return run

    switch_columns(visited.case, nest)

  def pull_back_source(g, refs, ring_ct, out_ct, query_cts, v, visited):
    """Adds the cotangents of a register of outputs to those of the inputs."""
    ring, _, scratch = refs
    source = sources[g]
    channels = range(source.channels)
    lon_w, lat_w, level_w, lon_c, lat_c, level_c = scratch[:6]
    lon_d, lat_d, level_d = scratch[6:]
    limited = range(source.limited_start, source.channels)
    zero = jnp.zeros(_REGISTER, jnp.float32)

    def nest(num_lon, wide):
      def run():
        position = visited._replace(wide=wide)
        cts = [
            _load(out_ct, (offsets[g] + c) * lift.registers + v)
            for c in channels
        ]
        d_level = zero
        bounds = {}
        if limited:
          # Clipped values are those of the points that attain the bound.
          *acc, (shift, d_shift) = interpolate(
              g, refs, v, position, num_lon, limited, count_ties=True
          )
          for i, c in enumerate(limited):
            value, lo, hi, num_lo, num_hi = acc[i]
            below, above = is_clipped(value + shift, lo, hi)
            bounds[c] = [
                (lo, jnp.where(below, cts[c] / jnp.maximum(num_lo, 1.0), 0.0)),
                (hi, jnp.where(above, cts[c] / jnp.maximum(num_hi, 1.0), 0.0)),
            ]
            d_level = d_level - jnp.where(below | above, cts[c] * d_shift, 0.0)
            cts[c] = jnp.where(below | above, 0.0, cts[c])

        def level_body(position, iz, acc):
          slot, there, back = source_level(source, position, iz)
          w_lon = [
              there(_load(lon_w, position.offset + n)) for n in range(num_lon)
          ]
          d_lon = [
              there(_load(lon_d, position.offset + n)) for n in range(num_lon)
          ]
          w_level = _load(level_w, iz)
          source_cts = [there(ct) for ct in cts]
          weighted_cts = [there(w_level * ct) for ct in cts]
          if limited:
            c_lon = [
                there(_load(lon_c, position.offset + n)) > 0
                for n in range(num_lon)
            ]
            c_level = _load(level_c, iz) > 0
            shift = 0.0
            if source.has_reference:
              shift = _load(refs[1], slot)
            source_bounds = {
                c: [
                    (there(x), there(jnp.where(c_level, ct, 0.0)))
                    for x, ct in bounds[c]
                ]
                for c in limited
            }

          def row_body(ir, inner):
            w = there(_load(lat_w, ir))
            d = there(_load(lat_d, ir))
            if limited:
              c_row = there(_load(lat_c, ir)) > 0
            products = [zero] * num_lon
            for c in channels:
              base = source_register(g, position, ir, c, slot)
              for n in range(num_lon):
                y = load_column(ring, base, n, position)
                products[n] = products[n] + source_cts[c] * y
                ct = w * w_lon[n] * weighted_cts[c]
                if c in limited:
                  inside = c_lon[n] & c_row
                  for x, bound_ct in source_bounds[c]:
                    ct = ct + jnp.where(
                        inside & (y + shift == x), bound_ct, 0.0
                    )
                add_to_column(ring_ct, base, n, position, ct)
            along = _sum([a * y for a, y in zip(w_lon, products)])
            across = _sum([a * y for a, y in zip(d_lon, products)])
            return (
                inner[0] + w * across,
                inner[1] + d * along,
                inner[2] + w * along,
            )

          inner = lax.fori_loop(
              0, position.num_lat, row_body, (zero, zero, zero)
          )
          by_lon, by_lat, total = [back(x) for x in inner]
          return (
              acc[0] + w_level * by_lon,
              acc[1] + w_level * by_lat,
              acc[2] + _load(level_d, iz) * total,
          )

        acc = loop_over_levels(position, level_body, (zero, zero, d_level))
        for ref, x in zip(query_cts, acc):
          _store(ref, v, x if g == 0 else _load(ref, v) + x)

      return run

    switch_columns(visited.case, nest)

  def switch_columns(case, nest):
    wide = nest(_WIDE_COLUMNS, True)
    lax.switch(case, [nest(n, False) for n in counts] + [wide])

  def source_register(g, position, ir, channel, slot):
    """Ring register of the first column of a row, channel and level."""
    row = position.row + ir
    row = jnp.where(row < 0, row + layout.ring_rows, row)
    column = 0 if position.wide else position.column
    return ring_register(row, offsets[g] + channel, slot, column)

  def locate_column(n, position):
    """Register and lane shift of column `n`, which may not be in the ring."""
    # This is not negative.
    column = position.column + position.offset + n + num_p * lift.lanes
    shift = _divide_column(column, num_p)
    p = column - shift * num_p
    return p, jnp.where(shift >= lift.lanes, shift - lift.lanes, shift)

  def load_column(ring, base, n, position):
    if not position.wide:
      return _load(ring, base + n)
    p, shift = locate_column(n, position)
    return _rotate_lanes(_load(ring, base + p), shift, lift.lanes)

  def add_to_column(ring_ct, base, n, position, ct):
    if position.wide:
      p, shift = locate_column(n, position)
      ct = _rotate_lanes(ct, lift.lanes - shift, lift.lanes)
      base, n = base + p, 0
    _store(ring_ct, base + n, _load(ring_ct, base + n) + ct)

  def source_level(source, position, iz):
    """Where to find the source level `iz` of the window of each sublane.

    Returns:
      The level in the ring, and functions that bring the sublanes of the
      queries into the order of the source, and back.
    """
    # Range of the sublane shifts `(m0 + level offset) // M`.
    reach = layout.level_shift + _stencil_size(source.order) + 1
    low, high = -((reach + num_m - 1) // num_m), (num_m - 1 + reach) // num_m
    m = position.level + iz
    wraps = low + _sum(
        [(m >= num_m * n).astype(jnp.int32) for n in range(low + 1, high + 1)]
    )
    slot = m - num_m * wraps
    if source.extra_level:
      slot = jnp.where((slot == 0) & (wraps > 0), num_m, slot)
    there = lambda x: pltpu.roll(x, wraps & 7, 0)
    back = lambda x: pltpu.roll(x, -wraps & 7, 0)
    return slot, there, back

  num_axes = 2 + len(sources)  # Longitude, latitude, and levels per source.

  def stencil_stride(stencils):
    num_stencils = lift.batch_registers * num_axes
    return stencils.shape[0] // (num_stencils * _SUBLANES)

  def store_stencil(refs, index, start, cell, weights, derivatives=()):
    """Stores a stencil and the range of its first position in the register."""
    stencils, ranges = refs
    values = [start, cell, *weights, *derivatives]
    for n, value in enumerate(values):
      value = jnp.broadcast_to(value, _REGISTER).astype(jnp.float32)
      _store(stencils, index * stencil_stride(stencils) + n, value)
    # Going through memory spares a wait for every number the vector unit gives.
    start = start.astype(jnp.float32)
    for n, value in enumerate([-start, start]):
      value = jnp.max(value, axis=0, keepdims=True)
      value = jnp.max(value, axis=1, keepdims=True)
      at = pl.ds(index * 2 + n, 1)
      ranges[at, :] = jnp.broadcast_to(value, (1, _LANES))

  def load_range(ranges, index, size):
    """First position of the stencils of a register, and number of positions."""
    first = -ranges[index * 2, 0].astype(jnp.int32)
    return first, ranges[index * 2 + 1, 0].astype(jnp.int32) - first + size

  def spread_stencil(refs, stencils, index, first, count, size, is_limited):
    """Writes the weights (and derivatives) of all positions in the range."""
    weights_ref, cells_ref, *derivatives_ref = refs
    index *= stencil_stride(stencils)
    start, cell = [_load(stencils, index + n) for n in range(2)]
    start = start - first.astype(jnp.float32)
    load = lambda k: [_load(stencils, index + k + n) for n in range(size)]
    cells_ref = cells_ref if is_limited else None
    put_weights(weights_ref, start, load(2), count, cell, cells_ref)
    for ref in derivatives_ref:
      put_weights(ref, start, load(2 + size), count)

  def compute_stencils(refs, v, m, index, with_derivatives):
    """Computes the stencils of the queries of register `v`."""
    queries, lat_table, vertical, _, *stencil_refs = refs
    lon, lat, sigma = [_load(x, v) for x in queries]

    def differentiate(function):
      def derivative(x):
        _, weights, aux = jax.jvp(
            function, (x,), (jnp.ones_like(x),), has_aux=True
        )
        return weights, aux

      return derivative

    def store(axis, function, x):
      for _ in range(layout.derivative[min(axis, 2)]):
        function = differentiate(function)
      if with_derivatives:
        weights, derivatives, (start, cell) = jax.jvp(
            function, (x,), (jnp.ones_like(x),), has_aux=True
        )
      else:
        weights, (start, cell) = function(x)
        derivatives = ()
      store_stencil(
          stencil_refs, index + axis, start, cell, weights, derivatives
      )

    store(
        0,
        lambda x: _longitude_stencil(x, order, layout.lon_shift),
        lon,
    )
    num_columns = layout.lat_table_columns
    if layout.bands:
      first = m * num_columns
      columns = [_load(lat_table, first + n) for n in range(num_columns)]
    else:
      columns = [lat_table[0, n] for n in range(num_columns)]
    store(1, lambda x: _latitude_stencil(x, columns, order), lat)
    for g, source in enumerate(sources):
      columns = [
          _load(vertical[g][0], m * source.table_columns + n)
          for n in range(source.table_columns)
      ]
      stencil = functools.partial(
          _vertical_stencil,
          columns=columns,
          order=source.order,
          num_nodes=source.num_nodes,
      )
      store(2 + g, stencil, sigma)

  def visit_register(step, refs, m, p, index, visit):
    """Calls `visit(g, refs, position)` for every source of a register."""
    _, _, vertical, (ring, scratch), stencils, ranges = refs
    lon_refs, lat_refs, level_refs = [scratch[n::3] for n in range(3)]
    any_limited = any(s.limited_start < s.channels for s in sources)
    lon0, num_lon = load_range(ranges, index, size)
    # Up to `counts[-1]` columns that are in the ring are taken together.
    above = [num_lon > n for n in counts]
    in_ring = (lon0 >= first_window) & (lon0 + num_lon <= last_window)
    wide = above[-1] | ~in_ring
    num_chunks = -(-num_lon // _WIDE_COLUMNS)
    case = _sum([a.astype(jnp.int32) for a in above[:-1]] + [jnp.int32(0)])
    count = counts[0] + _sum(
        [
            jnp.where(a, high - low, 0)
            for a, low, high in zip(above, counts, counts[1:])
        ]
        + [0]
    )
    lon0 = jnp.where(wide, lon0, jnp.minimum(lon0, last_window - count))
    case = jnp.where(wide, len(counts), case)
    count = jnp.where(wide, num_chunks * _WIDE_COLUMNS, count)
    spread_stencil(lon_refs, stencils, index, lon0, count, size, any_limited)
    lat0, num_lat = load_range(ranges, index + 1, size)
    spread_stencil(
        lat_refs, stencils, index + 1, lat0, num_lat, size, any_limited
    )
    # Ring row of stencil row 0 of the arrival row. A negative one counts from
    # the end of the ring.
    row = layout.ring_row(step) - (layout.window_rows - 1)
    row += layout.lat_shift + _below(order)

    for g, source in enumerate(sources):
      level_size = _stencil_size(source.order)
      level0, num_level = load_range(ranges, index + 2 + g, level_size)
      spread_stencil(
          level_refs,
          stencils,
          index + 2 + g,
          level0,
          num_level,
          level_size,
          source.limited_start < source.channels,
      )
      position = _Position(
          row=row + lat0,
          num_lat=num_lat,
          level=m + level0,
          num_level=num_level,
          column=p + lon0,
          case=case,
          num_chunks=num_chunks,
      )
      visit(g, (ring, vertical[g][1], scratch), position)

  def visit_registers(step, refs, visit, with_derivatives=False):
    """Calls `visit(v, g, refs, position)` for every register and source."""

    # Unrolling these loops makes a step 1% faster, but its gradient takes
    # almost three times as long to compile. Loops with a traced length would
    # double the size of the code.
    def loop(length, body):
      if length == 1:
        body(0)
      else:
        lax.fori_loop(0, length, lambda n, _: body(n), None)

    def visit_batch(batch):
      first = batch * lift.batch_levels

      def prepare(n):
        m = first + n
        for p in range(num_p):  # Unrolled, since the code is short.
          index = (n * num_p + p) * num_axes
          compute_stencils(refs, m * num_p + p, m, index, with_derivatives)

      def run(n):
        v = first * num_p + n
        m = _divide_column(v, num_p)
        visit_register(
            step,
            refs,
            m,
            v - m * num_p,
            n * num_axes,
            functools.partial(visit, v),
        )

      loop(lift.batch_levels, prepare)
      loop(lift.batch_registers, run)

    loop(lift.m // lift.batch_levels, visit_batch)

  def is_filling(step):
    """Whether the window of an arrival row is still incomplete."""
    return step < layout.window_rows - 1

  def parse(refs):
    """Splits the references that both kernels have."""
    refs = list(refs)
    take = lambda n: [refs.pop(0) for _ in range(n)]
    fields = take(len(sources))
    queries = take(3)
    (lat_table,) = take(1)
    vertical = []
    for source in sources:
      (level_table,) = take(1)
      (reference,) = take(1) if source.has_reference else (None,)
      vertical.append((level_table, reference))
    return fields, (queries, lat_table, vertical), refs

  def kernel(*refs):
    fields, inputs, (out, ring, stencils, ranges, *scratch) = parse(refs)
    step = pl.program_id(0)
    ingest(fields, ring, step)

    @pl.when(~is_filling(step))
    def _():
      visit_registers(
          step,
          (*inputs, (ring, scratch), stencils, ranges),
          lambda v, g, refs, position: interpolate_source(
              g, refs, out, v, position
          ),
      )

  def tangent_kernel(*refs):
    fields, inputs, refs = parse(refs)
    field_tangents, refs = refs[: len(sources)], refs[len(sources) :]
    query_tangents, refs = refs[:3], refs[3:]
    out, ring, stencils, ranges, *scratch = refs
    ring_tangent = scratch.pop()
    step = pl.program_id(0)
    ingest(fields, ring, step)
    ingest(field_tangents, ring_tangent, step)

    @pl.when(~is_filling(step))
    def _():
      visit_registers(
          step,
          (*inputs, (ring, scratch), stencils, ranges),
          lambda v, g, refs, position: push_forward_source(
              g, refs, (ring_tangent, query_tangents), out, v, position
          ),
          with_derivatives=True,
      )

  def start_row(ring_ct, step):
    row = layout.ring_row(step)
    zero = jnp.zeros(_REGISTER, jnp.float32)
    for n in range(layout.ring_registers(total) // layout.ring_rows):
      register = ring_register(row, 0, 0, first_column) + n
      _store(ring_ct, register, zero)

  def finish_row(ring_ct, field_cts, step):
    """The transpose of `ingest`, for the row that leaves the window."""
    row = layout.ring_row(step - (layout.window_rows - 1))
    lane = lax.broadcasted_iota(jnp.int32, _REGISTER, 1)
    for g, source in enumerate(sources):
      ms = num_m + source.extra_level
      for c in range(source.channels):
        for m in range(ms):
          for p in range(num_p):
            parts = []
            for column in range(first_column, first_column + num_columns):
              if column % num_p == p:
                y = _load(
                    ring_ct, ring_register(row, offsets[g] + c, m, column)
                )
                shift = (column - p) // num_p
                parts.append(_shift_lanes(y, -shift, lift.lanes))
            ct = _sum(parts)
            if lift.lanes < _LANES:
              ct = jnp.where(lane < lift.lanes, ct, 0.0)
            _store(field_cts[g], (c * ms + m) * num_p + p, ct)

  def adjoint_kernel(*refs):
    fields, inputs, refs = parse(refs)
    out_ct, *refs = refs
    field_cts, refs = refs[: len(sources)], refs[len(sources) :]
    query_cts, refs = refs[:3], refs[3:]
    ring, stencils, ranges, *scratch = refs
    ring_ct = scratch.pop()
    step = pl.program_id(0)
    ingest(fields, ring, step)
    start_row(ring_ct, step)

    @pl.when(~is_filling(step) & (step < layout.num_steps))
    def _():
      visit_registers(
          step,
          (*inputs, (ring, scratch), stencils, ranges),
          lambda v, g, refs, position: pull_back_source(
              g, refs, ring_ct, out_ct, query_cts, v, position
          ),
          with_derivatives=True,
      )

    @pl.when(step >= layout.window_rows - 1)
    def _():
      finish_row(ring_ct, field_cts, step)

  return kernel, tangent_kernel, adjoint_kernel


def _scattered_registers(layout: _KernelLayout) -> tuple[int, int, int]:
  """Registers for the weights of all columns, rows and levels in reach."""
  levels = 2 * layout.level_shift + 1 + 4 + 2
  return layout.window_columns, layout.window_rows, levels


def _stencil_registers(layout: _KernelLayout, adjoint: bool) -> int:
  """Registers to store the stencils of a batch of registers of queries."""
  num_stencils = layout.lift.batch_registers * (2 + len(layout.sources))
  return num_stencils * (
      _ADJOINT_STENCIL_REGISTERS if adjoint else _STENCIL_REGISTERS
  )


def _ring_channels(layout: _KernelLayout, adjoint: bool) -> int:
  """Number of channels for which the scratch memory suffices.

  This counts what `_call_kernel` allocates. Inputs and outputs that change from
  step to step have two buffers. The compiler also stores values that do not
  fit the vector registers: `spilled` is an upper bound of what it was found to
  need.
  """
  registers = layout.lift.registers
  scattered = sum(_scattered_registers(layout))
  tables = layout.lift.m * sum(s.table_columns + 1 for s in layout.sources)
  if layout.bands:
    tables += 2 * layout.lift.m * layout.lat_table_columns
  source = layout.ring_levels * layout.lift.p
  constant = _stencil_registers(layout, adjoint) + tables
  per_channel = 2 * (source + registers) + layout.ring_registers(1)
  if adjoint:
    constant += 3 * scattered + 12 * registers
    per_channel += 2 * source + layout.ring_registers(1)
    spilled = 2 * scattered
    spilled_per_channel = 4 * layout.window_rows
  else:
    constant += 3 * scattered + 6 * registers
    spilled = 0
    spilled_per_channel = 2 * layout.window_rows
  budget = _scratch_bytes()
  if budget > _DEFAULT_SCRATCH_BYTES:
    budget = int(_SCRATCH_FRACTION * budget)
  available = budget // (_SUBLANES * _LANES * 4) - constant - spilled
  return max(available // (per_channel + spilled_per_channel), 0)


def _ring_work(layout: _KernelLayout, adjoint: bool) -> float:
  """Work of all channels, as a number of calls with a wide ring."""
  if not _ring_channels(layout, adjoint):
    return np.inf
  # Rings with the fewest columns are much slower.
  cost = 3 if layout.ring_shift == _RING_SHIFTS[-1] else 1
  return cost * len(_channel_chunks(layout, adjoint))


def _fit_ring(layout: _KernelLayout, adjoint: bool) -> _KernelLayout:
  """`layout` with the ring that needs the least work, or else the widest."""
  layouts = [dataclasses.replace(layout, ring_shift=n) for n in _RING_SHIFTS]
  return min(layouts, key=lambda x: _ring_work(x, adjoint))


def _channel_chunks(
    layout: _KernelLayout, adjoint: bool
) -> list[list[tuple[int, int, int]]]:
  """Groups `(source, start, stop)` of channels whose scratch memory fits."""
  sources = layout.sources
  limit = max(_ring_channels(layout, adjoint), 1)
  if sum(s.channels for s in sources) <= limit:
    return [[(g, 0, s.channels) for g, s in enumerate(sources)]]
  return [
      [(g, c, min(c + limit, source.channels))]
      for g, source in enumerate(sources)
      for c in range(0, source.channels, limit)
  ]


def _call_kernel(
    inputs, layout: _KernelLayout, interpret: bool, out_ct=None, tangents=None
):
  """Calls the kernel, its adjoint for `out_ct`, or its derivative.

  The derivative is that along `tangents`, of the fields and of the queries.
  """
  fields, queries, lat_table, vertical = inputs
  lift, window_rows = layout.lift, layout.window_rows
  num_rows = queries[0].shape[0]
  channels = sum(s.channels for s in layout.sources)

  source_row = lambda step: jnp.minimum(step, layout.num_steps - 1)
  arrival_row = lambda step: jnp.clip(step - (window_rows - 1), 0, num_rows - 1)
  finished_row = lambda step: jnp.maximum(step - (window_rows - 1), 0)
  constant = lambda step: 0

  def spec(x, index):
    shape = (None,) + x.shape[1:]
    return pl.BlockSpec(shape, lambda step: (index(step), 0, 0))

  args = [(x, source_row) for x in fields]
  args += [(x, arrival_row) for x in (*queries, lat_table)]
  args += [(x, constant) for x in jax.tree.leaves(vertical)]

  with_derivatives = out_ct is not None or tangents is not None
  scratch = lambda n: pltpu.VMEM((n * _SUBLANES, _LANES), jnp.float32)
  ring = scratch(layout.ring_registers(channels))
  num_stencils = lift.batch_registers * (2 + len(layout.sources))
  scratch_shapes = [
      ring,
      scratch(_stencil_registers(layout, with_derivatives)),
      pltpu.VMEM((num_stencils * 2, _LANES), jnp.float32),
  ]
  stencil = [scratch(n) for n in _scattered_registers(layout)]

  as_struct = lambda x: jax.ShapeDtypeStruct(x.shape, jnp.float32)
  kernel, tangent_kernel, adjoint_kernel = _make_kernels(layout)
  if out_ct is None:
    shape = (num_rows, channels * lift.registers * _SUBLANES, _LANES)
    out = jax.ShapeDtypeStruct(shape, jnp.float32)
    out_specs = spec(out, arrival_row)
    num_steps = layout.num_steps
    if tangents is None:
      scratch_shapes += stencil * 2
    else:
      kernel = tangent_kernel
      args += [(x, source_row) for x in tangents[0]]
      args += [(x, arrival_row) for x in tangents[1]]
      scratch_shapes += stencil * 3 + [ring]
  else:
    kernel = adjoint_kernel
    args.append((out_ct, arrival_row))
    out = tuple(as_struct(x) for x in (*fields, *queries))
    indices = [finished_row] * len(fields) + [arrival_row] * len(queries)
    out_specs = tuple(spec(x, index) for x, index in zip(out, indices))
    num_steps = layout.num_steps + window_rows - 1
    scratch_shapes += stencil * 3 + [ring]
  return pl.pallas_call(
      kernel,
      grid=(num_steps,),
      in_specs=[spec(x, index) for x, index in args],
      out_specs=out_specs,
      out_shape=out,
      scratch_shapes=scratch_shapes,
      interpret=interpret,
      compiler_params=pltpu.CompilerParams(vmem_limit_bytes=_scratch_bytes()),
  )(*(x for x, _ in args))


def _channels(layout: _KernelLayout) -> int:
  return sum(s.channels for s in layout.sources)


def _field_shapes(layout: _KernelLayout) -> list[tuple[int, int, int]]:
  """Shapes of the lifted fields: [step, channel * registers * 8, 128]."""
  lift = layout.lift
  return [
      (
          layout.num_steps,
          s.channels * (lift.m + s.extra_level) * lift.p * _SUBLANES,
          _LANES,
      )
      for s in layout.sources
  ]


def _chunks(layout: _KernelLayout, tables, two_rings: bool):
  """Splits the channels into groups whose scratch memory fits.

  Yields for each group a function that takes these channels from fields, one
  that takes them from outputs, the tables, and the layout.
  """
  lat_table, vertical = tables
  layout = _fit_ring(layout, two_rings)
  ends = np.cumsum([0] + [s.channels for s in layout.sources])
  size = layout.lift.registers * _SUBLANES
  for chunk in _channel_chunks(layout, two_rings):
    statics = [
        layout.sources[g].slice_channels(start, stop)
        for g, start, stop in chunk
    ]

    def take_fields(fields, chunk=chunk):
      result = []
      for g, start, stop in chunk:
        n = fields[g].shape[1] // layout.sources[g].channels
        result.append(fields[g][:, start * n : stop * n])
      return result

    def take_outputs(out, chunk=chunk):
      first = ends[chunk[0][0]] + chunk[0][1]
      last = ends[chunk[-1][0]] + chunk[-1][2]
      return out[:, first * size : last * size]

    chunk_vertical = [
        (vertical[g][0], vertical[g][1] if s.has_reference else None)
        for (g, _, _), s in zip(chunk, statics)
    ]
    yield (
        chunk,
        take_fields,
        take_outputs,
        (lat_table, chunk_vertical),
        dataclasses.replace(layout, sources=tuple(statics)),
    )


#  Differentiation. The kernels are a JAX primitive, of which `name` is one of:
#
#    interpolate(fields, queries, tables)
#    push_forward(fields, queries, tables, field_tangents, query_tangents)
#    pull_back(fields, queries, tables, cotangent)
#    spread(queries, tables, cotangent)
#
#  `push_forward` is the derivative of `interpolate`. It is linear in the
#  tangents, and its transpose is `pull_back`, which returns cotangents of the
#  fields and queries. So each first derivative takes one kernel call.
#
#  Derivatives of these are sums of the same functions with derivatives of the
#  weights, `layout.derivative`. Without a limiter, `interpolate` is linear in
#  the fields, with the transpose `spread`. Where the limiter is active, the
#  output is linear in the fields too, for a given set of points that attain the
#  bound. `layout.output_mask` gives these outputs.
#
#  The tables are taken as constant.

_NUM_LINEAR = {'interpolate': 1, 'push_forward': 2, 'pull_back': 1, 'spread': 1}


def _evaluate(name: str, layout: _KernelLayout, interpret: bool, *args):
  """Calls the kernel, once per group of channels."""
  if name == 'spread':
    # The adjoint kernel, ignoring what it returns for the queries.
    fields = [jnp.zeros(s, jnp.float32) for s in _field_shapes(layout)]
    return _evaluate('pull_back', layout, interpret, fields, *args)[0]

  fields, queries, tables, *rest = args
  results = []
  chunks = _chunks(layout, tables, two_rings=name != 'interpolate')
  for chunk, take_fields, take_outputs, chunk_tables, chunk_layout in chunks:
    kwargs = {}
    if name == 'push_forward':
      kwargs['tangents'] = (take_fields(rest[0]), rest[1])
    elif name == 'pull_back':
      kwargs['out_ct'] = take_outputs(rest[0])
    inputs = (take_fields(fields), queries, *chunk_tables)
    result = _call_kernel(inputs, chunk_layout, interpret, **kwargs)
    results.append((chunk, result))
  if name != 'pull_back':
    return jnp.concatenate([x for _, x in results], axis=1)

  field_cts = [[] for _ in fields]
  for chunk, cts in results:
    for (g, _, _), ct in zip(chunk, cts):
      field_cts[g].append(ct)
  query_cts = zip(*(cts[len(chunk) :] for chunk, cts in results))
  return (
      [jnp.concatenate(x, axis=1) for x in field_cts],
      _Queries(*(_sum(x) for x in query_cts)),
  )


_kernel_p = core.Primitive('semi_lagrangian_pallas')
_kernel_p.multiple_results = True


def _bind(name: str, layout: _KernelLayout, interpret: bool, *args, batch=()):
  """Applies the primitive.

  Args:
    name: which function, see above.
    layout: static geometry of the kernel.
    interpret: whether to run the Pallas interpreter.
    *args: arguments of the function.
    batch: one item per batch axis: whether the tables have it too. The others
      always do. Batch axes come first; the last item is for the first axis.

  Returns:
    The results of the function.
  """
  leaves, structure = jax.tree.flatten(args)
  results = _kernel_p.bind(
      *leaves,
      name=name,
      layout=layout,
      interpret=interpret,
      structure=structure,
      batch=batch,
  )
  if name == 'pull_back':
    return list(results[:-3]), _Queries(*results[-3:])
  return list(results) if name == 'spread' else results[0]


def _batched(function, batch, tables_index: int, num_args: int):
  """Maps `function` over the batch axes."""
  for tables in batch:
    axes = [0] * num_args
    if not tables:
      axes[tables_index] = None
    function = jax.vmap(function, tuple(axes))
  return function


def _tables_index(name: str) -> int:
  return 1 if name == 'spread' else 2


def _kernel_impl(*leaves, name, layout, interpret, structure, batch):
  args = jax.tree.unflatten(structure, leaves)
  function = functools.partial(_evaluate, name, layout, interpret)
  function = _batched(function, batch, _tables_index(name), len(args))
  return jax.tree.leaves(function(*args))


def _kernel_abstract_eval(*leaves, name, layout, interpret, structure, batch):
  """Shapes of the results."""
  del interpret
  args = jax.tree.unflatten(structure, leaves)
  query = args[_tables_index(name) - 1][0]
  batch_shape, (num_rows, size, _) = query.shape[: len(batch)], query.shape[-3:]
  out = (num_rows, _channels(layout) * size, _LANES)
  shapes = {
      'interpolate': [out],
      'push_forward': [out],
      'pull_back': _field_shapes(layout) + [query.shape[-3:]] * 3,
      'spread': _field_shapes(layout),
  }[name]
  return [query.update(shape=batch_shape + shape) for shape in shapes]


def _kernel_batching(leaves, dims, *, name, structure, batch, **params):
  """Adds a batch axis to all arguments, except for tables without one."""
  size = next(x.shape[d] for x, d in zip(leaves, dims) if d is not None)

  def add_axis(x, d):
    if d is None:
      return jnp.broadcast_to(x, (size,) + x.shape)
    return jnp.moveaxis(x, d, 0)

  is_table = _is_argument(structure, _tables_index(name))
  batched_tables = any(d is not None for d, t in zip(dims, is_table) if t)
  leaves = [
      x if table and not batched_tables else add_axis(x, d)
      for x, d, table in zip(leaves, dims, is_table)
  ]
  results = _kernel_p.bind(
      *leaves,
      name=name,
      structure=structure,
      batch=batch + (batched_tables,),
      **params,
  )
  return results, [0] * len(results)


def _is_argument(structure, index: int) -> list[bool]:
  """Whether each leaf belongs to the argument `index`."""
  leaves = range(structure.num_leaves)
  selected = jax.tree.leaves(jax.tree.unflatten(structure, leaves)[index])
  return [n in selected for n in leaves]


def _kernel_jvp(
    leaves, leaf_tangents, *, name, layout, interpret, structure, batch
):
  """The value and derivative along `leaf_tangents`."""
  args = jax.tree.unflatten(structure, leaves)
  bind = functools.partial(_bind, batch=batch)
  value = bind(name, layout, interpret, *args)
  active = [not isinstance(t, ad.Zero) for t in leaf_tangents]
  linear = [False] * len(leaves)
  for n in range(len(args) - _NUM_LINEAR[name], len(args)):
    if name != 'interpolate':
      linear = [a or b for a, b in zip(linear, _is_argument(structure, n))]
  if name == 'interpolate' and not layout.limited:
    linear = _is_argument(structure, 0)
  tables = _is_argument(structure, _tables_index(name))
  active = [a and not t for a, t in zip(active, tables)]

  if not any(active):
    tangent = jax.tree.map(jnp.zeros_like, value)
  elif all(l for a, l in zip(active, linear) if a):
    new = [
        ad.instantiate_zeros(t) if l else x
        for x, t, l in zip(leaves, leaf_tangents, linear)
    ]
    new = jax.tree.unflatten(structure, new)
    tangent = bind(name, layout, interpret, *new)
  elif name == 'interpolate':
    new = [ad.instantiate_zeros(t) for t in leaf_tangents]
    d_fields, d_queries, _ = jax.tree.unflatten(structure, new)
    tangent = bind(
        'push_forward', layout, interpret, *args, d_fields, d_queries
    )
  else:
    function = functools.partial(_EXPANSIONS[name], layout, interpret)
    function = _batched(function, batch, _tables_index(name), len(args))

    def of_active(*xs):
      xs = iter(xs)
      new = [next(xs) if a else x for x, a in zip(leaves, active)]
      return function(*jax.tree.unflatten(structure, new))

    _, tangent = jax.jvp(
        of_active,
        [x for x, a in zip(leaves, active) if a],
        [t for t, a in zip(leaf_tangents, active) if a],
    )
  return jax.tree.leaves(value), jax.tree.leaves(tangent)


def _kernel_transpose(cts, *leaves, name, layout, interpret, structure, batch):
  """Cotangents of the arguments in which the function is linear."""
  cts = [ad.instantiate_zeros(ct) for ct in cts]
  args = jax.tree.unflatten(structure, leaves)
  bind = functools.partial(_bind, batch=batch)
  if name == 'interpolate':
    assert not layout.limited
    result = bind('spread', layout, interpret, *args[1:], *cts), None, None
  elif name == 'push_forward':
    result = bind('pull_back', layout, interpret, *args[:3], *cts)
    result = None, None, None, *result
  elif name == 'pull_back':
    ct = bind(
        'push_forward',
        layout,
        interpret,
        *args[:3],
        cts[:-3],
        _Queries(*cts[-3:]),
    )
    result = None, None, None, ct
  else:
    ct = bind('interpolate', layout, interpret, cts, *args[:2])
    result = None, None, ct
  flat = []
  for n, x in enumerate(result):
    size = sum(_is_argument(structure, n))
    flat += [None] * size if x is None else jax.tree.leaves(x)
  return [
      ct if isinstance(x, ad.UndefinedPrimal) else None
      for x, ct in zip(leaves, flat)
  ]


_kernel_p.def_impl(_kernel_impl)
_kernel_p.def_abstract_eval(_kernel_abstract_eval)
batching.primitive_batchers[_kernel_p] = _kernel_batching
ad.primitive_jvps[_kernel_p] = _kernel_jvp
ad.primitive_transposes[_kernel_p] = _kernel_transpose
mlir.register_lowering(
    _kernel_p, mlir.lower_fun(_kernel_impl, multiple_results=True)
)


#  Expansions of the functions above in terms of `interpolate` and `spread`.
#  They are equal in value, and only used to differentiate further.


def _derivatives(layout: _KernelLayout) -> list[_KernelLayout]:
  """The derivatives by longitude, latitude and level, without limiter."""
  sources = tuple(
      dataclasses.replace(s, limited_start=s.channels, has_reference=False)
      for s in layout.sources
  )
  return [
      dataclasses.replace(
          layout,
          sources=sources,
          derivative=tuple(
              n + (axis == k) for k, n in enumerate(layout.derivative)
          ),
      )
      for axis in range(3)
  ]


def _per_channel(x: jax.Array, layout: _KernelLayout) -> jax.Array:
  """Repeats an array like the queries for each channel."""
  return jnp.tile(x, (1, _channels(layout), 1))


def _over_channels(x: jax.Array, layout: _KernelLayout) -> jax.Array:
  """Sums an array like the output over the channels."""
  shape = (x.shape[0], _channels(layout), -1, _LANES)
  return x.reshape(shape).sum(axis=1)


def _limiter_terms(layout, interpret, fields, queries, tables):
  """Where the limiter is active, and the derivative of the bounds by level.

  The bounds shift by the reference at the level of the source, and the output
  by minus the reference at the level of the query.
  """
  frozen = lax.stop_gradient((fields, queries, tables))
  mask = _bind(
      'interpolate',
      dataclasses.replace(layout, output_mask=True),
      interpret,
      *frozen,
  )
  references = []
  for x, (_, reference), source in zip(fields, tables[1], layout.sources):
    shape = _field_shapes(layout)[len(references)]
    if reference is None or not source.has_reference:
      references.append(jnp.zeros(shape, x.dtype))
      continue
    slots = layout.lift.m + source.extra_level
    # [M * 8, 128] -> [step, channel, slot, p, 8, 128]
    y = reference.reshape(layout.lift.m, 1, _SUBLANES, _LANES)
    y = jnp.concatenate([y, y[:1]])[:slots]
    y = jnp.broadcast_to(
        y, (shape[0], source.channels, slots, layout.lift.p) + y.shape[-2:]
    )
    references.append(y.reshape(shape))
  by_level = _bind(
      'interpolate',
      _derivatives(layout)[2],
      interpret,
      references,
      queries,
      tables,
  )
  return mask, -by_level


def _expanded_push_forward(
    layout, interpret, fields, queries, tables, field_tangents, query_tangents
):
  """`push_forward` as a sum over derivatives of the weights."""
  derivatives = _derivatives(layout)
  plain = dataclasses.replace(derivatives[0], derivative=layout.derivative)
  tangent = _bind(
      'interpolate', plain, interpret, field_tangents, queries, tables
  )
  for derivative, dx in zip(derivatives, query_tangents):
    slope = _bind('interpolate', derivative, interpret, fields, queries, tables)
    tangent += slope * _per_channel(dx, layout)
  if layout.limited:
    mask, by_level = _limiter_terms(layout, interpret, fields, queries, tables)
    bound = _bind(
        'push_forward',
        layout,
        interpret,
        *lax.stop_gradient((fields, queries, tables)),
        field_tangents,
        jax.tree.map(jnp.zeros_like, query_tangents),
    )
    bound += by_level * _per_channel(query_tangents.sigma, layout)
    tangent = jnp.where(mask > 0, bound, tangent)
  return tangent


def _expanded_pull_back(layout, interpret, fields, queries, tables, out_ct):
  """`pull_back` as a sum over derivatives of the weights."""
  derivatives = _derivatives(layout)
  plain = dataclasses.replace(derivatives[0], derivative=layout.derivative)
  limited_ct = jnp.zeros_like(out_ct)
  if layout.limited:
    mask, by_level = _limiter_terms(layout, interpret, fields, queries, tables)
    limited_ct = jnp.where(mask > 0, out_ct, 0)
    out_ct = jnp.where(mask > 0, 0, out_ct)
  field_cts = _bind('spread', plain, interpret, queries, tables, out_ct)
  query_cts = []
  for derivative in derivatives:
    slope = _bind('interpolate', derivative, interpret, fields, queries, tables)
    query_cts.append(_over_channels(slope * out_ct, layout))
  if layout.limited:
    bound_cts, _ = _bind(
        'pull_back',
        layout,
        interpret,
        *lax.stop_gradient((fields, queries, tables)),
        limited_ct,
    )
    field_cts = [a + b for a, b in zip(field_cts, bound_cts)]
    query_cts[2] += _over_channels(by_level * limited_ct, layout)
  return field_cts, _Queries(*query_cts)


def _expanded_spread(layout, interpret, queries, tables, out_ct):
  """`spread`, with its derivative as a sum of calls of `spread`."""
  derivatives = _derivatives(layout)

  @jax.custom_jvp
  def function(queries, out_ct):
    return _bind('spread', layout, interpret, queries, tables, out_ct)

  @function.defjvp
  def function_jvp(primals, tangents):  # pylint: disable=unused-variable
    queries, out_ct = primals
    query_tangents, ct_tangent = tangents
    tangent = function(queries, ct_tangent)
    for derivative, dx in zip(derivatives, query_tangents):
      ct = out_ct * _per_channel(dx, layout)
      x = _bind('spread', derivative, interpret, queries, tables, ct)
      tangent = [a + b for a, b in zip(tangent, x)]
    return function(*primals), tangent

  return function(queries, out_ct)


_EXPANSIONS = {
    'push_forward': _expanded_push_forward,
    'pull_back': _expanded_pull_back,
    'spread': _expanded_spread,
}


def _run_kernel(
    sources: Sequence[_Source],
    queries: Sequence[jax.Array],
    lat_table: jax.Array,
    layout: _KernelLayout,
    block: _Block,
    interpret: bool,
) -> list[jax.Array]:
  """Interpolates all arrival rows, giving [channel, level, lon, row].

  Args:
    sources: the fields.
    queries: the lifted `_Queries`.
    lat_table: the `_latitude_table`.
    layout: static geometry of the kernel.
    block: the part of the grid to interpolate.
    interpret: whether to run the Pallas interpreter.
  """
  lift = layout.lift

  def lift_source(source: _Source) -> jax.Array:
    """[step, channel * M * P * 8, 128]."""
    x = lift.to_columns(source.values)
    x = _source_steps(x, layout, block.row_origin)
    x = lift.to_registers(x, source.values.shape[0])
    return x.reshape(layout.num_steps, -1, _LANES)

  vertical = []
  for source, static in zip(sources, layout.sources):
    table = _level_table(source, block.levels, layout.level_shift, jnp.float32)
    reference = None
    if static.has_reference:
      reference = source.reference[block.levels, jnp.newaxis]
      reference = lift.levels(reference)[jnp.newaxis]
    vertical.append((lift.levels(table)[jnp.newaxis], reference))
  tables = (lat_table[:, jnp.newaxis], vertical)
  result = _bind(
      'interpolate',
      layout,
      interpret,
      [lift_source(s) for s in sources],
      queries,
      jax.tree.map(lax.stop_gradient, tables),
  )
  result = lift.from_columns(lift.from_registers(result))
  ends = np.cumsum([s.channels for s in layout.sources])
  return [
      result[end - s.channels : end] for end, s in zip(ends, layout.sources)
  ]


def _source_steps(
    x: jax.Array, layout: _KernelLayout, row_origin: int
) -> jax.Array:
  """Source rows [row, lon, column] in the order the kernel reads them.

  Row 0 of `x` is `row_origin` rows from the first arrival row.
  """
  n_rows = x.shape[0]
  start = -row_origin - layout.lat_shift - _below(layout.order)
  stop = start + layout.num_steps
  x = x[max(start, 0) : min(stop, n_rows)]
  # Rows beyond the pole halo belong to windows but to no stencil.
  return jnp.pad(x, [(max(-start, 0), max(stop - n_rows, 0)), (0, 0), (0, 0)])


#  =============================================================================
#  Interpolation.
#  =============================================================================


def _kernel_layout(
    sources: Sequence[_Source],
    num_levels: int,
    grid: spherical_harmonic.Grid,
    order: str,
    lat_shift: int,
    level_shift: int,
    num_rows: int,
) -> _KernelLayout:
  """The layout for queries on `num_levels` levels and all longitudes."""
  lift = _Lift.create(num_levels, grid.longitude_nodes)
  return _KernelLayout(
      sources=tuple(
          _KernelSource(
              channels=s.num_channels,
              limited_start=s.limited_start,
              has_reference=(
                  s.reference is not None and s.limited_start < s.num_channels
              ),
              extra_level=s.values.shape[1] > lift.m * _SUBLANES,
              num_nodes=s.nodes.shape[0],
              table_columns=_num_level_columns(s, level_shift),
              order=s.order,
          )
          for s in sources
      ),
      lift=lift,
      order=order,
      lat_shift=lat_shift,
      level_shift=level_shift,
      num_rows=num_rows,
  )


def _slabs(
    sources: Sequence[_Source],
    num_levels: int,
    grid: spherical_harmonic.Grid,
    order: str,
    lat_shift: int,
    level_shift: int,
) -> list[_Slab] | None:
  """Splits the levels to minimize the work, or returns None if none fits.

  A kernel call takes a time that is about proportional to its levels, however
  many channels it has. So the work is estimated by the levels of all calls,
  including the halos, of the forward and the adjoint kernel.
  """
  halo = _level_halo(level_shift)
  best = None
  for num_slabs in range(1, num_levels // _SUBLANES + 1):
    edges = np.linspace(0, num_levels, num_slabs + 1).round().astype(int)
    slabs = [
        _Slab(start, stop, max(start - halo, 0), min(stop + halo, num_levels))
        for start, stop in zip(edges[:-1].tolist(), edges[1:].tolist())
    ]
    sizes = [s.last - s.first for s in slabs]
    if _MAX_SLAB_LEVELS is not None and max(sizes) > _MAX_SLAB_LEVELS:
      continue
    if best is not None and 2 * sum(sizes) >= best[0]:
      break  # More than the best, even with one call per slab and kernel.
    work = 0
    for levels in sizes:
      # The layout takes a source with more levels than a slab, which it has if
      # it is on the boundaries of the levels, to need the additional register.
      layout = _kernel_layout(
          sources, levels, grid, order, lat_shift, level_shift, num_rows=1
      )
      for adjoint in (False, True):
        work += levels * _ring_work(_fit_ring(layout, adjoint), adjoint)
    if work < (best[0] if best else np.inf):
      best = work, slabs
  return best and best[1]


class _Slab(NamedTuple):
  """Levels `start:stop`, interpolated together with their halos."""

  start: int
  stop: int
  first: int
  last: int


def _level_halo(level_shift: int) -> int:
  """Number of levels beyond its own that the queries of a slab reach."""
  return level_shift + 2


def _interpolate_slabs(
    sources: Sequence[_Source],
    grid: spherical_harmonic.Grid,
    lon: jax.Array,
    sin_lat: jax.Array,
    sigma: jax.Array,
    block: _Block,
    *,
    order: str,
    lat_shift: int,
    level_shift: int | None,
) -> list[jax.Array]:
  """`_interpolate_block`, for a limited number of levels at a time.

  The kernel's register layout needs sources and queries on the same levels, so
  the levels that a slab shares with its neighbors are interpolated twice.
  """
  if level_shift is None:
    (source,) = sources
    function = functools.partial(
        _interpolate_bands,
        limited_start=source.limited_start,
        grid=grid,
        block=block,
        order=order,
        lat_shift=lat_shift,
    )
    inputs = (source.values, lon, sin_lat)
    return [jax.vmap(function, in_axes=(1, 0, 0), out_axes=1)(*inputs)]
  queried_levels = lon.shape[0]
  if queried_levels < _SUBLANES:
    # Repeats the last level. No query needs the additional source levels.
    pad = functools.partial(_pad_edge, count=_SUBLANES - queried_levels)
    sources = [
        dataclasses.replace(s, values=pad(s.values, 1)) for s in sources
    ]
    lon, sin_lat, sigma = (pad(x, 0) for x in (lon, sin_lat, sigma))
    block = dataclasses.replace(block, levels=pad(block.levels, 0))
  num_levels = lon.shape[0]
  slabs = _slabs(sources, num_levels, grid, order, lat_shift, level_shift)
  results = []
  for start, stop, first, last in slabs:
    slab_sources = []
    for source in sources:
      extra = source.values.shape[1] - num_levels
      values = source.values[:, first : last + extra]
      slab_sources.append(dataclasses.replace(source, values=values))
    values = _interpolate_block(
        slab_sources,
        grid,
        lon[first:last],
        sin_lat[first:last],
        sigma[first:last],
        dataclasses.replace(block, levels=block.levels[first:last]),
        order=order,
        lat_shift=lat_shift,
        level_shift=level_shift,
    )
    results.append([x[:, start - first : stop - first] for x in values])
  return [
      jnp.concatenate(x, axis=1)[:, :queried_levels] for x in zip(*results)
  ]


def _kernel_queries(
    grid: spherical_harmonic.Grid,
    lon: jax.Array,
    sin_lat: jax.Array,
    sigma: jax.Array | None,
    block: _Block,
    order: str,
    lat_shift: int,
) -> _Queries:
  """The queries in the coordinates of the kernel, clamped in latitude."""
  lat_bounds = lagrange_interpolation.lat_clamp_bounds(
      grid, lat_shift, order, sin_lat.dtype
  )
  displacement = _lon_displacement(grid, lon)
  lat = jnp.clip(
      lagrange_interpolation.latitude_from_sin(sin_lat),
      *(jnp.asarray(x)[block.rows] for x in lat_bounds),
  )
  # The kernel visits a range of longitudes for many queries at once. One that
  # is not finite would spoil the others, but a latitude only gives NaN itself.
  finite = jnp.isfinite(displacement)
  return _Queries(
      lon=jnp.where(finite, displacement, 0),
      lat=jnp.where(finite, lat, jnp.nan),
      sigma=sigma,
  )


def _interpolate_block(
    sources: Sequence[_Source],
    grid: spherical_harmonic.Grid,
    lon: jax.Array,
    sin_lat: jax.Array,
    sigma: jax.Array,
    block: _Block,
    *,
    order: str,
    lat_shift: int,
    level_shift: int,
) -> list[jax.Array]:
  """Interpolates every source at queries [level, longitude, latitude].

  Args:
    sources: the fields, with the rows (including the pole halo) and levels that
      the windows of the block's queries reach.
    grid: the horizontal grid.
    lon: query longitudes, at all arrival longitudes.
    sin_lat: sine of the query latitudes.
    sigma: vertical positions of the queries.
    block: the arrival rows and levels.
    order: horizontal interpolation order.
    lat_shift: latitude window half-width.
    level_shift: vertical window half-width.

  Returns:
    Per source, [channel, level, longitude, latitude] values.
  """
  num_levels, _, num_rows = lon.shape
  queries = _kernel_queries(grid, lon, sin_lat, sigma, block, order, lat_shift)
  lat_table = _latitude_table(grid, order, block.rows, lat_shift, sin_lat.dtype)
  layout = _kernel_layout(
      sources, num_levels, grid, order, lat_shift, level_shift, num_rows
  )
  columns = layout.lift.to_columns(jnp.stack(queries))
  queries = layout.lift.to_registers(columns, len(queries))
  return _run_kernel(
      sources,
      _Queries(*(queries[:, n] for n in range(queries.shape[1]))),
      lat_table,
      layout,
      block,
      interpret=not lagrange_interpolation.targets_tpu(grid),
  )


#  Two-dimensional interpolation. For a single level the kernel would leave most
#  sublanes unused, so its "levels" are bands of latitudes instead. Each of them
#  has its own copy of the source rows it needs.


def _band_layout(
    channels: int,
    limited_start: int,
    grid: spherical_harmonic.Grid,
    order: str,
    lat_shift: int,
    num_rows: int,
) -> _KernelLayout | None:
  """The fastest layout for `num_rows` arrival rows, or None if none fits.

  Its bands, of `_KernelLayout.num_rows` rows each, cover the rows in order.
  """
  best = None
  for rows in range(1, num_rows + 1):
    source = _KernelSource(
        channels=channels,
        limited_start=limited_start,
        has_reference=False,
        extra_level=False,
        num_nodes=1,
        table_columns=1,
        order='none',
    )
    layout = _KernelLayout(
        sources=(source,),
        lift=_Lift.create(-(-num_rows // rows), grid.longitude_nodes),
        order=order,
        lat_shift=lat_shift,
        level_shift=0,
        num_rows=rows,
        bands=True,
    )
    if not all(
        _ring_channels(_fit_ring(layout, two_rings), two_rings)
        for two_rings in (False, True)
    ):
      continue
    registers = layout.lift.registers
    cost = (
        layout.num_steps * (_STEP_COST + _SOURCE_COST * registers)
        + rows * registers * _stencil_size(order) ** 2
    )
    if best is None or cost < best[0]:
      best = cost, layout
  return best and best[1]


def _interpolate_bands(
    values: jax.Array,
    lon: jax.Array,
    sin_lat: jax.Array,
    limited_start: int,
    grid: spherical_harmonic.Grid,
    block: _Block,
    *,
    order: str,
    lat_shift: int,
) -> jax.Array:
  """Interpolates [channel, longitude, latitude] fields.

  Args:
    values: the fields, with the rows (including the pole halo) that the windows
      of the block's queries reach.
    lon: query longitudes [longitude, latitude], at all arrival longitudes.
    sin_lat: sine of the query latitudes.
    limited_start: first limited channel.
    grid: the horizontal grid.
    block: the arrival rows.
    order: interpolation order.
    lat_shift: latitude window half-width.

  Returns:
    [channel, longitude, latitude] values.
  """
  channels = values.shape[0]
  n_lon, num_rows = lon.shape
  layout = _band_layout(
      channels, limited_start, grid, order, lat_shift, num_rows
  )
  lift = layout.lift

  # Indices [band, row]. The last band repeats the last row if it is short.
  starts = np.arange(0, num_rows, layout.num_rows)[:, np.newaxis]
  arrival_rows = np.minimum(starts + np.arange(layout.num_rows), num_rows - 1)
  first = -block.row_origin - lat_shift - _below(order)
  source_rows = starts + first + np.arange(layout.num_steps)
  # Rows beyond the pole halo belong to windows but to no stencil.
  source_rows = np.clip(source_rows, 0, values.shape[-1] - 1)

  fields = lift.to_columns(values[..., source_rows].transpose(0, 2, 1, 3))
  fields = lift.to_registers(fields, channels)

  queries = _kernel_queries(
      grid,
      lon[jnp.newaxis],
      sin_lat[jnp.newaxis],
      None,
      block,
      order,
      lat_shift,
  )
  queries = jnp.concatenate([queries.lon, queries.lat])  # [query, lon, row]
  queries = queries[..., arrival_rows].transpose(0, 2, 1, 3)
  queries = lift.to_columns(queries)
  queries = lift.to_registers(queries, 2)
  lat_table = _latitude_table(grid, order, block.rows, lat_shift, lon.dtype)
  tables = (
      jax.vmap(lift.levels, in_axes=1)(lat_table[arrival_rows]),
      [(jnp.zeros((1, lift.m * _SUBLANES, _LANES), lon.dtype), None)],
  )
  result = _bind(
      'interpolate',
      layout,
      not lagrange_interpolation.targets_tpu(grid),
      [fields.reshape(layout.num_steps, -1, _LANES)],
      _Queries(queries[:, 0], queries[:, 1], jnp.zeros_like(queries[:, 0])),
      jax.tree.map(lax.stop_gradient, tables),
  )
  # [channel, band, lon, row]
  result = lift.from_columns(lift.from_registers(result))
  result = result.transpose(1, 3, 2, 0).reshape(-1, n_lon, channels)
  return result[:num_rows].T


def _physical_nodes(grid: spherical_harmonic.Grid) -> list[np.ndarray]:
  """Longitudes and sines of the latitudes without padding."""
  sizes = (grid.longitude_nodes, grid.latitude_nodes)
  return [np.asarray(x)[:n] for x, n in zip(grid.nodal_axes, sizes)]


def _pad_nodes(x: jax.Array, lon: int, lat: int) -> jax.Array:
  """Adds zeros after the last longitudes and latitudes."""
  return jnp.pad(x, [(0, 0)] * (x.ndim - 2) + [(0, lon), (0, lat)])


def _slice_with_edges(
    x: jax.Array, axis: int, start: Array, size: int, pad: int
) -> jax.Array:
  """`x[start:start + size]` along `axis`, up to `pad` beyond either end."""
  width = [(0, 0)] * x.ndim
  width[axis] = (pad, pad)
  x = jnp.pad(x, width, mode='edge')
  return lax.dynamic_slice_in_dim(x, start + pad, size, axis)


def _add_level_halo(
    x: jax.Array, halo: int, num_levels: int, z_shards: int
) -> jax.Array:
  """Adds `halo` levels of other shards on both sides of a shard's levels.

  Beyond the first and last level, the halo has arbitrary finite values.

  Args:
    x: [channel, level, longitude, latitude] with the `num_levels` levels of the
      shard. If there is one more level, it is the last one of the whole field,
      which has one more level than the shards together.
    halo: number of levels.
    num_levels: see above.
    z_shards: number of shards.

  Returns:
    `num_levels + 2 * halo` levels, and one more if `x` has one more.
  """
  own, last = x[:, :num_levels], x[:, num_levels:]
  extra = last.shape[1]
  index = lax.axis_index('z')
  if num_levels < halo + extra:
    levels = lax.all_gather(own, 'z', axis=1, tiled=True)
    return _slice_with_edges(
        jnp.concatenate([levels, last], axis=1),
        1,
        index * num_levels - halo,
        num_levels + 2 * halo + extra,
        halo,
    )
  shards = np.arange(z_shards)
  up = list(zip(shards, np.roll(shards, -1)))
  below = lax.ppermute(own[:, num_levels - halo :], 'z', up)
  above = lax.ppermute(own[:, : halo + extra], 'z', [(b, a) for a, b in up])
  if extra:
    first = jnp.where(index == z_shards - 1, last, above[:, :1])
    above = above.at[:, :1].set(first)
  return jnp.concatenate([below, own, above], axis=1)


def _interpolate_sharing_poles(
    values: Sequence[jax.Array],
    queries: Sequence[jax.Array],
    make_sources,
    grid: spherical_harmonic.Grid,
    block: _Block,
    lat_halo: int,
    **kwargs,
) -> list[jax.Array]:
  """`_interpolate_slabs` for shards that are bands of latitude.

  Windows reach over many longitudes near the poles, so the rows there are slow,
  and all shards would wait for the first and the last. Hence every shard
  interpolates some of the points in the rows next to the poles.

  Args:
    values: per source, the shard's values with `lat_halo` more rows on each
      side.
    queries: the shard's `(lon, sin_lat, sigma)`.
    make_sources: function from `values` to a list of `_Source`.
    grid: the horizontal grid.
    block: the rows and levels of the shard.
    lat_halo: number of rows in a halo.
    **kwargs: further arguments of `_interpolate_slabs`.
  """
  count = _SHARED_POLAR_ROWS
  shards = grid.spmd_mesh.shape['y']
  index = lax.axis_index('y')
  num_levels, num_lons, num_rows = queries[0].shape
  lon_nodes, sin_lat_nodes = grid.nodal_axes
  lon_nodes = jnp.asarray(lon_nodes, queries[0].dtype)[:, jnp.newaxis]
  sin_lat_nodes = jnp.asarray(sin_lat_nodes, queries[1].dtype)

  def interpolate(values, queries, block, mask):
    """Interpolates where `mask` is True. Results elsewhere are undefined."""
    lon, sin_lat, sigma = queries
    # Points that don't move in the horizontal are fast.
    lon = jnp.where(mask, lon, lon_nodes)
    sin_lat = jnp.where(mask, sin_lat, sin_lat_nodes[block.rows])
    return _interpolate_slabs(
        make_sources(values), grid, lon, sin_lat, sigma, block, **kwargs
    )

  south = (index == 0, 0, 0)
  north = (index == shards - 1, num_rows - count, grid.latitude_nodes - count)
  is_shared = jnp.zeros(num_rows, bool)
  for is_owner, start, _ in (south, north):
    is_shared = is_shared.at[start : start + count].set(is_owner)
  results = interpolate(values, queries, block, ~is_shared)

  # Shards take whole registers: one is as slow as its slowest point.
  lift = _Lift.create(num_levels, num_lons)
  register = np.arange(num_levels)[:, np.newaxis] % lift.m * lift.p
  register = register + np.arange(num_lons) % lift.p
  is_mine = register[..., np.newaxis] % shards == index
  for is_owner, start, first_row in (south, north):
    inputs = (
        [x[..., start : start + count + 2 * lat_halo] for x in values],
        [q[..., start : start + count] for q in queries],
    )
    inputs = jax.tree.map(lambda x: jnp.where(is_owner, x, 0), inputs)  # pylint: disable=cell-var-from-loop
    cap = _Block(
        first_row + np.arange(count, dtype=np.int32),
        block.levels,
        row_origin=block.row_origin,
    )
    outputs = interpolate(*lax.psum(inputs, 'y'), cap, is_mine)
    outputs = lax.psum([jnp.where(is_mine, y, 0) for y in outputs], 'y')
    results = [
        x.at[..., start : start + count].set(
            jnp.where(is_owner, y, x[..., start : start + count])
        )
        for x, y in zip(results, outputs)
    ]
  return results


def _interpolate_shard(
    values: Sequence[jax.Array],
    queries: Sequence[jax.Array],
    make_sources,
    grid: spherical_harmonic.Grid,
    *,
    order: str,
    lat_shift: int,
    level_shift: int | None,
) -> list[jax.Array]:
  """`_interpolate` of one shard, called inside a `shard_map`.

  Args:
    values: per source, the shard's [channel, level, lon, lat] block. If the
      source has one more level than the queries, its last one comes last.
    queries: the shard's `(lon, sin_lat, sigma)`.
    make_sources: function from `values` with halos to a list of `_Source`.
    grid: the horizontal grid.
    order: horizontal interpolation order.
    lat_shift: latitude window half-width.
    level_shift: vertical window half-width, or None if there is no vertical
      interpolation. Then every shard has the levels it needs.
  """
  mesh = grid.spmd_mesh
  x_shards = mesh.shape['x']
  z_shards = 1
  if level_shift is not None:
    z_shards = semi_lagrangian_matmul.mesh_z_shards(mesh)
  num_levels, num_lons, num_rows = queries[0].shape
  if x_shards > 1:
    # The kernel relies on longitude being periodic, so every shard along 'x'
    # interpolates all longitudes.
    queries = [lax.all_gather(q, 'x', axis=1, tiled=True) for q in queries]
  queries = [q[:, : grid.longitude_nodes] for q in queries]

  # Latitude rows `first_row - lat_halo` to `first_row + num_rows + lat_halo`.
  lat_halo = lat_shift + lagrange_interpolation.HALO_WIDTH
  # Levels `first_level - level_halo` to
  # `first_level + num_levels + level_halo`.
  level_halo = _level_halo(level_shift) if z_shards > 1 else 0
  first_row = lax.axis_index('y') * num_rows
  first_level = lax.axis_index('z') * num_levels if z_shards > 1 else 0
  pad_lon, pad_lat = grid.nodal_padding
  extended = []
  for x in values:
    x, _, origin = (
        semi_lagrangian_matmul._gather_longitude_and_lat_halo(  # pylint: disable=protected-access
            x, grid, lat_shift, x_shards
        )
    )
    if isinstance(origin, int):
      # All rows: the halo doesn't fit in a shard, or there is padding.
      x = _slice_with_edges(
          x,
          3,
          first_row - lat_shift,
          num_rows + 2 * lat_halo,
          lat_shift + pad_lat,
      )
    if z_shards > 1:
      x = _add_level_halo(x, level_halo, num_levels, z_shards)
    extended.append(x)

  rows = first_row + jnp.arange(num_rows, dtype=jnp.int32)
  if pad_lat:
    # Rows of padding have no meaningful queries. Points that don't move are
    # fast.
    lon, sin_lat, sigma = queries
    is_padding = rows >= grid.latitude_nodes
    rows = jnp.minimum(rows, grid.latitude_nodes - 1)
    lon_nodes, sin_lat_nodes = (
        jnp.asarray(x, lon.dtype) for x in _physical_nodes(grid)
    )
    lon = jnp.where(is_padding, lon_nodes[:, jnp.newaxis], lon)
    sin_lat = jnp.where(is_padding, sin_lat_nodes[rows], sin_lat)
    queries = lon, sin_lat, sigma

  # The halo levels take part in the kernel's register layout, so they are
  # interpolated too, at the departure points of the nearest level.
  pad = [(level_halo, level_halo), (0, 0), (0, 0)]
  queries = [jnp.pad(q, pad, mode='edge') for q in queries]
  all_levels = num_levels * z_shards
  levels = first_level - level_halo + jnp.arange(queries[0].shape[0])
  levels = jnp.clip(levels, 0, all_levels - 1).astype(jnp.int32)

  block = _Block(rows, levels, row_origin=-lat_halo)
  kwargs = dict(order=order, lat_shift=lat_shift, level_shift=level_shift)
  sources = make_sources(extended)
  if (
      mesh.shape['y'] > 2  # With two shards, each has a pole.
      and x_shards == z_shards == 1
      and level_shift is not None
      and num_rows >= _SHARED_POLAR_ROWS > 0
      and not pad_lat
      # Slabs would have other registers than the ones that shards take.
      and len(
          _slabs(sources, num_levels, grid, order, lat_shift, level_shift)
      )
      == 1
  ):
    return _interpolate_sharing_poles(
        extended, queries, make_sources, grid, block, lat_halo, **kwargs
    )
  results = _interpolate_slabs(sources, grid, *queries, block, **kwargs)
  results = [r[:, level_halo : level_halo + num_levels] for r in results]
  if pad_lon:
    results = [_pad_nodes(r, pad_lon, 0) for r in results]
  if x_shards > 1:
    start = lax.axis_index('x') * num_lons
    results = [
        lax.dynamic_slice_in_dim(r, start, num_lons, axis=2) for r in results
    ]
  return results


def _interpolate(
    sources: Sequence[_Source],
    grid: spherical_harmonic.Grid,
    lon: jax.Array,
    sin_lat: jax.Array,
    sigma: jax.Array,
    order: str,
    max_lat_shift: int,
    max_vertical_shift: int | None,
) -> list[jax.Array]:
  """Interpolates every source at queries [level, longitude, latitude].

  If `max_vertical_shift` is None, there is one source, which is interpolated at
  its levels.

  Returns, per source, [channel, level, longitude, latitude] values.
  """
  effective_shift = lagrange_interpolation.effective_window_shift
  kwargs = dict(
      order=order,
      lat_shift=effective_shift(max_lat_shift),
      level_shift=(
          None
          if max_vertical_shift is None
          else effective_shift(max_vertical_shift)
      ),
  )
  queries = [lon, sin_lat, sigma]
  mesh = semi_lagrangian_matmul.spatial_mesh(grid)
  if mesh is None:
    queries = [
        _pin_nodal_layout(q[..., : grid.longitude_nodes, : grid.latitude_nodes])
        for q in queries
    ]
    block = _Block(
        rows=np.arange(grid.latitude_nodes, dtype=np.int32),
        levels=np.arange(lon.shape[0], dtype=np.int32),
        row_origin=-lagrange_interpolation.HALO_WIDTH,
    )
    sources = [
        dataclasses.replace(
            s,
            values=lagrange_interpolation.extend_with_pole_halo(
                _pin_nodal_layout(s.values), grid
            ),
        )
        for s in sources
    ]
    results = _interpolate_slabs(sources, grid, *queries, block, **kwargs)
    return [
        _pad_nodes(_pin_nodal_layout(x), *grid.nodal_padding) for x in results
    ]

  z_axis = 'z' if semi_lagrangian_matmul.mesh_z_shards(mesh) > 1 else None
  if max_vertical_shift is None and lon.shape[0] == 1:
    z_axis = None
  query_spec = P(z_axis, 'x', 'y')
  value_spec = P(None, z_axis, 'x', 'y')
  constants = [(s.nodes, s.reference) for s in sources]
  # Fields on the boundaries of the levels have one more level than can be split.
  # Every shard gets it.
  num_levels = lon.shape[0]
  if z_axis is None:
    values = [(s.values,) for s in sources]
  else:
    values = [
        (s.values[:, :num_levels], s.values[:, num_levels:]) for s in sources
    ]

  def function(values, queries, constants):
    values = [jnp.concatenate(x, axis=1) for x in values]

    def make_sources(values):
      return [
          dataclasses.replace(s, values=x, nodes=nodes, reference=reference)
          for s, x, (nodes, reference) in zip(sources, values, constants)
      ]

    values = [_pin_nodal_layout(x) for x in values]
    queries = [_pin_nodal_layout(q) for q in queries]
    results = _interpolate_shard(values, queries, make_sources, grid, **kwargs)
    return [_pin_nodal_layout(x) for x in results]

  return jax.shard_map(
      function,
      mesh=mesh,
      in_specs=(
          [(value_spec, P(None, None, 'x', 'y'))[: len(x)] for x in values],
          [query_spec] * 3,
          jax.tree.map(lambda _: P(), constants),
      ),
      out_specs=[value_spec] * len(sources),
      axis_names=frozenset('zxy') & frozenset(mesh.axis_names),
      # The scratch memory of the Pallas interpreter has no axis types. Without
      # them, JAX still transposes this function correctly since its outputs
      # are sharded along all axes of the mesh, and so are its inputs except
      # for the constants, which are not differentiated.
      check_vma=False,
  )(values, queries, constants)


class UnsupportedError(ValueError):
  """The kernel doesn't support the inputs."""


def _check_supported(
    sources: Sequence[_Source],
    grid: spherical_harmonic.Grid,
    queries: Sequence[jax.Array],
    order: str,
    max_lat_shift: int,
    max_vertical_shift: int | None,
) -> None:
  """Raises `UnsupportedError` if the kernel doesn't apply."""
  mesh = semi_lagrangian_matmul.spatial_mesh(grid)
  z_shards = semi_lagrangian_matmul.mesh_z_shards(mesh)
  lat_shift = lagrange_interpolation.effective_window_shift(max_lat_shift)
  num_levels = queries[0].shape[0]
  vertical = max_vertical_shift is not None
  if not vertical and num_levels == 1:
    z_shards = 1
  arrays = [*queries, *(s.values for s in sources)]

  def fits() -> bool:
    levels = num_levels // z_shards
    if not vertical:
      (source,) = sources
      layout = _band_layout(
          source.num_channels,
          source.limited_start,
          grid,
          order,
          lat_shift,
          grid.nodal_shape[1] // (mesh.shape['y'] if mesh else 1),
      )
      return layout is not None
    level_shift = lagrange_interpolation.effective_window_shift(
        max_vertical_shift
    )
    if z_shards > 1:
      levels += 2 * _level_halo(level_shift)
    levels = max(levels, _SUBLANES)
    slabs = _slabs(sources, levels, grid, order, lat_shift, level_shift)
    return slabs is not None

  if not (_INTERPRET or lagrange_interpolation.targets_tpu(grid)):
    reason = 'the platform is not a TPU'
  elif any(x.dtype != jnp.float32 for x in arrays):
    reason = 'not all inputs are float32'
  elif num_levels % z_shards:
    reason = f'{num_levels} levels are not divisible by {z_shards} shards'
  elif grid.longitude_nodes < 32 or grid.latitude_nodes < max(
      16, 2 * lat_shift + 4
  ):
    reason = f'the grid is too small for a window of {lat_shift} cells'
  elif (
      2 * lat_shift + 4 > _MAX_RING_ROWS
      or grid.nodal_shape[1] + 4 * (2 * lat_shift + 4) > _MAX_STEPS
  ):
    reason = 'the grid has too many latitudes'
  elif not fits():
    reason = 'the windows are too large for the scratch memory of a TPU'
  else:
    return
  raise UnsupportedError(f"method='pallas' is not supported: {reason}")


def interpolate_3d_grid(
    fields_4d: jax.Array,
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
    max_lat_shift: int,
    max_vertical_shift: int,
    limited_channel_start: int = 0,
    trilinear_channel_start: int | None = None,
) -> tuple[jax.Array, jax.Array | None]:
  """As `semi_lagrangian_matmul.interpolate_3d_grid`, with the Pallas kernel.

  Raises `UnsupportedError` on platforms other than TPU, for dtypes other than
  float32, and for windows that are too large for the grid or the kernel's
  scratch memory. Values in the padding of the nodal grid
  are arbitrary.
  """
  num_channels = fields_4d.shape[0]
  limited_start = num_channels if limiter is None else limited_channel_start
  if limited_start >= num_channels:
    limiter_bound_reference = None

  nodes = jnp.asarray(sigma_nodes, jnp.float32)
  reference = limiter_bound_reference
  if reference is not None:
    reference = jnp.asarray(reference, jnp.float32)
    reference = reference - reference.mean()
  source = _Source(fields_4d, nodes, vertical_order, limited_start, reference)
  queries = (lon, sin_lat, sigma)
  shifts = (max_lat_shift, max_vertical_shift)
  if lon.shape[0] != fields_4d.shape[1]:
    raise UnsupportedError(
        "method='pallas' needs queries at every level of the fields"
    )
  _check_supported([source], grid, queries, order, *shifts)

  (values,) = _interpolate([source], grid, *queries, order, *shifts)
  if trilinear_channel_start is None:
    return values, None
  if (
      order == 'linear'
      and vertical_order == 'linear'
      and limited_start >= num_channels
  ):
    return values, values[trilinear_channel_start:]
  if trilinear_channel_start >= num_channels:
    return values, values[:0]
  fields = fields_4d[trilinear_channel_start:]
  source = _Source(fields, nodes, 'linear', fields.shape[0])
  (trilinear,) = _interpolate([source], grid, *queries, 'linear', *shifts)
  return values, trilinear


def interpolate_2d_grid_levels(
    fields: jax.Array,
    grid: spherical_harmonic.Grid,
    lon: jax.Array,
    sin_lat: jax.Array,
    *,
    order: str,
    limiter: str | None,
    max_lat_shift: int,
) -> jax.Array:
  """As the function of this name in `semi_lagrangian_matmul`.

  Raises `UnsupportedError` like `interpolate_3d_grid`, except that any number of
  levels is supported.
  """
  num_channels = fields.shape[0]
  limited_start = num_channels if limiter is None else 0
  # There is no vertical interpolation and so no vertical nodes.
  source = _Source(fields, jnp.zeros(1, jnp.float32), 'none', limited_start)
  _check_supported(
      [source], grid, (lon, sin_lat), order, max_lat_shift, None
  )
  sigma = jnp.zeros_like(lon)
  (values,) = _interpolate(
      [source], grid, lon, sin_lat, sigma, order, max_lat_shift, None
  )
  return values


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
    max_lat_shift: int,
    max_vertical_shift: int,
) -> tuple[jax.Array, jax.Array]:
  """As the function of this name in `semi_lagrangian_matmul`."""
  sources = [
      _Source(x, jnp.asarray(nodes, jnp.float32), 'linear', x.shape[0])
      for x, nodes in ((wind, centers), (sigma_dot[jnp.newaxis], boundaries))
  ]
  queries = (lon, sin_lat, sigma)
  shifts = (max_lat_shift, max_vertical_shift)
  _check_supported(sources, grid, queries, 'linear', *shifts)
  wind_out, sigma_dot_out = _interpolate(
      sources, grid, *queries, 'linear', *shifts
  )
  return wind_out, sigma_dot_out[0]
