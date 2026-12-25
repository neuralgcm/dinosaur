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
per source row, into columns `p` that extend `_max_lon_shift` cells to either
side; the sublane wraps are cheap and done on the fly. If these columns don't
fit in the scratch memory (large windows), the lane wraps are done on the fly.

Stencils. The kernel gets the queries and computes their stencils itself, with
the functions 'matmul' uses, from tables of the constants of the cells in each
row's and level's window.

Adaptive windows. A register's queries depart from nearby cells. The kernel only
loops over the cells between the first and last one they reach along each axis,
so its cost follows the displacements that occur and not the size of the window,
which merely limits them.

Polar rows. The displacement in longitude cells is unbounded towards the poles,
so arrival rows near a pole are interpolated from thinned fields, of which only
every q-th longitude is kept (as in a reduced Gaussian grid; the arrival points
are not thinned). The spacing of the kept nodes stays below that at the equator
(`_segments`). A thinned row is repeated q times and its queries are ordered
such that the kernel, which is periodic in longitude, needs no special cases.
Zonal displacements are clamped to `_max_lon_shift` (kept) nodes, which the
other methods don't do; this is at least the distance to which they clamp
meridional displacements.

Derivatives. The kernel has a hand-written adjoint. Because sources and queries
line up by whole registers, it needs no scatter: every register of cotangents is
multiplied by weights and added to registers of a second ring, from which each
source row is written when it leaves the window. The rest (thinning, halos,
clamping) is differentiated by JAX. The vertical nodes and the bound reference
of the limiter are taken as constant. Forward-mode differentiation is not
supported.

Scratch memory. The kernel is planned from an estimate of the memory it needs.
Channels that don't fit are interpolated in turn, and so are slabs of levels of
deep grids. If a single channel of a thin slab doesn't fit, 'matmul' is used.
"""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import functools
import math
from typing import Literal, NamedTuple
import warnings

from dinosaur import lagrange_interpolation
from dinosaur import semi_lagrangian_matmul
from dinosaur import spherical_harmonic
from dinosaur import typing
import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np

Array = typing.Array
P = jax.sharding.PartitionSpec

_LANES = 128
_SUBLANES = 8
_REGISTER = (_SUBLANES, _LANES)

# Minimum number of longitudes kept in a thinned row, relative to a row with the
# spacing of the equator.
_THINNED_RESOLUTION = 1.5

# Whether to run the kernel in the Pallas interpreter on other platforms than
# TPU, instead of falling back to 'matmul'. This is very slow: for tests only.
_INTERPRET = False

# On-chip memory of one kernel call: the default limit on TPU v5e. Channels that
# do not fit are interpolated in turn.
_SCRATCH_BYTES = 2**24

# Number of levels to interpolate in one kernel call, including halos: the first
# of these for which the scratch memory suffices.
_SLAB_LEVELS = (56, 40, 32, 24, 16)

# Number of registers of queries for which stencils are computed at a time.
_BATCH = 16

# Registers to store a stencil: first position, cell and up to 4 weights. The
# adjoint kernel also stores up to 4 derivatives.
_STENCIL_REGISTERS = 6
_ADJOINT_STENCIL_REGISTERS = 10

# The numbers of longitude columns the innermost loop is unrolled for.
_COLUMN_COUNTS = (4, 5, 6, 8, 12)


@dataclasses.dataclass(frozen=True, eq=False)
class _Source:
  """Channels on one set of vertical nodes.

  Attributes:
    values: [channel, level, longitude, latitude] fields.
    nodes: [level] vertical nodes.
    order: vertical interpolation order.
    limited_start: first channel the quasi-monotone limiter applies to.
    reference: [level] bound reference of the limiter, or None.
  """

  values: jax.Array
  nodes: jax.Array
  order: Literal['linear', 'cubic']
  limited_start: int
  reference: jax.Array | None = None

  @property
  def num_channels(self) -> int:
    return self.values.shape[0]


@dataclasses.dataclass(frozen=True, eq=False)
class _Block:
  """The arrival rows and levels to interpolate: all of them, or a shard's.

  Attributes:
    segments: the arrival rows, numbered from the first one of the block.
    rows: [row] global latitude rows of the arrival rows.
    levels: [level] global levels of the arrival levels.
    row_origin: latitude row of the first row of the sources, relative to the
      first arrival row.
  """

  segments: tuple[_Segment, ...]
  rows: Array
  levels: Array
  row_origin: int


class _Queries(NamedTuple):
  """Departure points, arrays of shape [level, row, lon].

  Attributes:
    lon: displacement from the arrival longitude in kept longitudes, or rather
      from the last kept longitude before it.
    lat: latitude.
    sigma: vertical position.
  """

  lon: jax.Array
  lat: jax.Array
  sigma: jax.Array


def _stencil_size(order: str) -> int:
  return 2 if order == 'linear' else 4


def _below(order: str) -> int:
  """Number of stencil nodes below the bracketing cell."""
  return 0 if order == 'linear' else 1


def _round_up(x: int, multiple: int) -> int:
  return -(-x // multiple) * multiple


def _sum(xs):
  return functools.reduce(jnp.add, xs)


def _lon_displacement(
    grid: spherical_harmonic.Grid,
    lon: jax.Array,
    kept_lons: np.ndarray,
    arrival: np.ndarray,
) -> jax.Array:
  """Displacement of `lon`, the shortest way round, in kept longitudes.

  Args:
    grid: the horizontal grid.
    lon: query longitudes.
    kept_lons: number of longitudes kept in the sources of each query's row.
    arrival: last kept longitude before each query's arrival longitude.
  """
  first = float(grid.nodal_axes[0][0])
  per_radian = np.asarray(kept_lons / (2 * np.pi), lon.dtype)
  kept_lons = np.asarray(kept_lons, lon.dtype)
  cells = (lon - first) * per_radian - np.asarray(arrival, lon.dtype)
  return cells - kept_lons * jnp.round(cells / kept_lons)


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

  def __call__(self, x: jax.Array) -> jax.Array:
    """[level, ..., lon] -> [..., m * p * 8, 128], padded with edge values."""
    middle = x.shape[1:-1]
    n = len(middle)
    pad = self.m * _SUBLANES - x.shape[0]
    x = jnp.pad(x, [(0, pad)] + [(0, 0)] * (n + 1), mode='edge')
    x = x.reshape((_SUBLANES, self.m) + middle + (self.lanes, self.p))
    x = x.transpose(*range(2, n + 2), 1, n + 3, 0, n + 2)
    x = jnp.pad(x, [(0, 0)] * (n + 3) + [(0, _LANES - self.lanes)], mode='edge')
    return x.reshape(middle + (self.registers * _SUBLANES, _LANES))

  def inverse(self, x: jax.Array) -> jax.Array:
    """[..., m * p * 8, 128] -> [level, ..., lon]."""
    middle = x.shape[:-2]
    n = len(middle)
    x = x.reshape(middle + (self.m, self.p, _SUBLANES, _LANES))
    x = x[..., : self.lanes].transpose(n + 2, n, *range(n), n + 3, n + 1)
    x = x.reshape((_SUBLANES * self.m,) + middle + (self.num_lons,))
    return x[: self.num_levels]


@dataclasses.dataclass(frozen=True)
class _KernelSource:
  """Static description of a `_Source` in the kernel.

  Attributes:
    channels: number of channels.
    limited_start: first limited channel.
    has_reference: whether the limiter has a bound reference.
    extra_level: whether the source has one level more than the registers. It
      takes sublane 0 of an additional register `m = M`, whose other
      sublanes repeat register `m = 0`.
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
class _Segment:
  """Arrival rows `[start, stop)`, whose sources keep `kept_lons` longitudes."""

  start: int
  stop: int
  kept_lons: int


@dataclasses.dataclass(frozen=True)
class _KernelLayout:
  """Static geometry of the kernel.

  Attributes:
    lift: register layout of the queries.
    sources: the sources.
    order: horizontal interpolation order.
    lat_shift: latitude window half-width.
    level_shift: vertical window half-width.
    lon_shift: displacement limit in longitude cells.
    segments: the arrival rows, by thinning of their sources.
    compact: whether the ring has the source rows as they are, to be rotated
      when they are used, or extended by columns that are rotated copies. The
      latter is faster, but takes far more memory.
  """

  lift: _Lift
  sources: tuple[_KernelSource, ...]
  order: str
  lat_shift: int
  level_shift: int
  lon_shift: int
  segments: tuple[_Segment, ...]
  compact: bool = False

  @property
  def segment_steps(self) -> tuple[int, ...]:
    """First step of each segment."""
    return tuple(
        s.start + n * (self.window_rows - 1)
        for n, s in enumerate(self.segments)
    )

  @property
  def num_steps(self) -> int:
    return self.segments[-1].stop + len(self.segments) * (self.window_rows - 1)

  @property
  def first_column(self) -> int:
    if self.compact:
      return 0
    return -self.lon_shift - _below(self.order)

  @property
  def num_columns(self) -> int:
    """Longitude columns of a source row in the ring."""
    if self.compact:
      return self.lift.p
    return self.lift.p + self.window_columns - 1

  @property
  def window_columns(self) -> int:
    """Largest number of columns the queries of a register can reach."""
    return 2 * self.lon_shift - 1 + _stencil_size(self.order)

  @property
  def window_rows(self) -> int:
    return 2 * self.lat_shift + _stencil_size(self.order)

  @property
  def ring_rows(self) -> int:
    """Source rows held in the ring: a power of two."""
    return 2 ** math.ceil(math.log2(self.window_rows))

  @property
  def lat_table_columns(self) -> int:
    num_cells = 2 * self.lat_shift + 1
    return num_cells - 1 + num_cells * _num_constants(self.order)

  @property
  def ring_levels(self) -> int:
    return self.lift.m + max(s.extra_level for s in self.sources)

  @property
  def column_counts(self) -> tuple[int, ...]:
    low, high = _stencil_size(self.order), self.window_columns
    return tuple(
        sorted({min(max(n, low), high) for n in _COLUMN_COUNTS} | {high})
    )

  def ring_registers(self, channels: int) -> int:
    return self.ring_rows * channels * self.ring_levels * self.num_columns


class _Position(NamedTuple):
  """What the queries of a register reach.

  Attributes:
    row: first row, in the ring.
    num_lat: number of rows.
    level: first level, relative to the sublane's register `m = 0`.
    num_level: number of levels.
    column: first column.
    case: index in `column_counts` of the number of columns.
  """

  row: jax.Array
  num_lat: jax.Array
  level: jax.Array
  num_level: jax.Array
  column: jax.Array
  case: jax.Array


def _load(ref, register):
  return ref[pl.ds(register * _SUBLANES, _SUBLANES), :]


def _store(ref, register, value):
  ref[pl.ds(register * _SUBLANES, _SUBLANES), :] = value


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
  """Returns the bodies of the kernel and of its adjoint.

  The grid is one axis of steps, each of which puts one source row into the
  ring. The source rows of a segment are those of the windows of its arrival
  rows, in order. From step `window_rows - 1` of the segment on, a step then
  interpolates one arrival row, whose window is complete by then.

  The adjoint kernel does the same steps. It has a second ring, for the
  cotangents of the source rows, to which every arrival row adds its part. A row
  is complete, and written, when it leaves the window.
  """
  lift, order = layout.lift, layout.order
  num_m, num_p = lift.m, lift.p
  size = _stencil_size(order)
  first_column, num_columns = layout.first_column, layout.num_columns
  last_window = layout.window_columns - layout.lon_shift - _below(order)
  counts = layout.column_counts
  sources = layout.sources
  offsets = [sum(s.channels for s in sources[:g]) for g in range(len(sources))]
  total = sum(s.channels for s in sources)

  def ring_register(row, channel, m, column):
    index = ((row * total + channel) * layout.ring_levels + m) * num_columns
    return index + (column - first_column)

  def ingest(fields, ring, step):
    row = step & (layout.ring_rows - 1)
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

  def closest(value, count, other, other_count, choose):
    """Combined extremum, and the number of points where it is attained."""
    result = choose(value, other)
    count = jnp.where(value == result, count, 0.0) + jnp.where(
        other == result, other_count, 0.0
    )
    return result, count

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

    def update_bounds(old, new, inside):
      """Includes the bounds `new` where `inside`."""
      if not count_ties:
        return (
            jnp.where(inside, jnp.minimum(old[0], new[0]), old[0]),
            jnp.where(inside, jnp.maximum(old[1], new[1]), old[1]),
        )
      lo, num_lo = closest(old[0], old[2], new[0], new[2], jnp.minimum)
      hi, num_hi = closest(old[1], old[3], new[1], new[3], jnp.maximum)
      return tuple(
          jnp.where(inside, x, y) for x, y in zip((lo, hi, num_lo, num_hi), old)
      )

    def level_body(iz, acc):
      slot, there, back = source_level(source, position, iz)
      w_lon = [there(_load(lon_w, n)) for n in range(num_lon)]
      if any_limited:
        c_lon = [there(_load(lon_c, n)) > 0 for n in range(num_lon)]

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
        departure_shift = departure_shift + w * shift
        if count_ties:
          derivative = derivative + _load(scratch[8], iz) * shift
      return tuple(result) + ((departure_shift, derivative),)

    return lax.fori_loop(0, position.num_level, level_body, initial)

  def interpolate_source(g, refs, out, v, position):
    channels = range(sources[g].channels)

    def nest(num_lon):
      def run():
        *acc, (shift, _) = interpolate(g, refs, v, position, num_lon, channels)
        for c in channels:
          value, *bounds = acc[c]
          if bounds:
            value = jnp.minimum(
                jnp.maximum(value + shift, bounds[0]), bounds[1]
            )
            value = value - shift
          _store(out, (offsets[g] + c) * lift.registers + v, value)

      return run

    switch_columns(position.case, nest)

  def pull_back_source(g, refs, ring_ct, out_ct, query_cts, v, position):
    """Adds the cotangents of a register of outputs to those of the inputs."""
    ring, _, scratch = refs
    source = sources[g]
    channels = range(source.channels)
    lon_w, lat_w, level_w, lon_c, lat_c, level_c = scratch[:6]
    lon_d, lat_d, level_d = scratch[6:]
    limited = range(source.limited_start, source.channels)
    zero = jnp.zeros(_REGISTER, jnp.float32)

    def nest(num_lon):
      def run():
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
            below = value + shift < lo
            above = value + shift > hi
            bounds[c] = [
                (lo, jnp.where(below, cts[c] / jnp.maximum(num_lo, 1.0), 0.0)),
                (hi, jnp.where(above, cts[c] / jnp.maximum(num_hi, 1.0), 0.0)),
            ]
            d_level = d_level - jnp.where(below | above, cts[c] * d_shift, 0.0)
            cts[c] = jnp.where(below | above, 0.0, cts[c])

        def level_body(iz, acc):
          slot, there, back = source_level(source, position, iz)
          w_lon = [there(_load(lon_w, n)) for n in range(num_lon)]
          d_lon = [there(_load(lon_d, n)) for n in range(num_lon)]
          w_level = _load(level_w, iz)
          source_cts = [there(ct) for ct in cts]
          weighted_cts = [there(w_level * ct) for ct in cts]
          if limited:
            c_lon = [there(_load(lon_c, n)) > 0 for n in range(num_lon)]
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

        acc = lax.fori_loop(
            0, position.num_level, level_body, (zero, zero, d_level)
        )
        for ref, x in zip(query_cts, acc):
          _store(ref, v, x if g == 0 else _load(ref, v) + x)

      return run

    switch_columns(position.case, nest)

  def switch_columns(case, nest):
    if len(counts) == 1:
      nest(counts[0])()
    else:
      lax.switch(case, [nest(n) for n in counts])

  def source_register(g, position, ir, channel, slot):
    """Ring register of the first column of a row, channel and level."""
    row = (position.row + ir) & (layout.ring_rows - 1)
    column = first_column if layout.compact else position.column
    return ring_register(row, offsets[g] + channel, slot, column)

  def locate_column(n, position):
    """Register and lane shift of column `n` in a compact ring."""
    column = position.column + n + num_p * lift.lanes  # Not negative.
    p = column & (num_p - 1) if num_p & (num_p - 1) == 0 else column % num_p
    shift = (column - p) // num_p
    return p, jnp.where(shift >= lift.lanes, shift - lift.lanes, shift)

  def load_column(ring, base, n, position):
    if not layout.compact:
      return _load(ring, base + n)
    p, shift = locate_column(n, position)
    return _rotate_lanes(_load(ring, base + p), shift, lift.lanes)

  def add_to_column(ring_ct, base, n, position, ct):
    if layout.compact:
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
    num_stencils = min(lift.registers, _BATCH) * num_axes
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

  def compute_stencils(refs, v, index, with_derivatives):
    """Computes the stencils of the queries of register `v`."""
    queries, lat_table, vertical, _, *stencil_refs = refs
    lon, lat, sigma = [_load(x, v) for x in queries]
    below = _below(order)

    def store(index, function, x):
      if with_derivatives:
        weights, derivatives, (start, cell) = jax.jvp(
            function, (x,), (jnp.ones_like(x),), has_aux=True
        )
      else:
        weights, (start, cell) = function(x)
        derivatives = ()
      store_stencil(stencil_refs, index, start, cell, weights, derivatives)

    def longitude_stencil(lon):
      # Clamped to the cells [-lon_shift, lon_shift - 1].
      limit = float(layout.lon_shift)
      lon = jnp.where(jnp.abs(lon) > limit, jnp.sign(lon) * limit, lon)
      cell = jnp.minimum(jnp.floor(lon), limit - 1)
      weights = lagrange_interpolation.uniform_lagrange_weights(
          lon - cell, order
      )
      return weights, (cell - below, below)

    def latitude_stencil(lat):
      columns = [lat_table[0, n] for n in range(layout.lat_table_columns)]
      constants = _lookup_cells(lat, columns, _num_constants(order))
      cell, weights, _ = lagrange_interpolation.latitude_stencil_from_constants(
          lat, constants, order, False
      )
      return weights, (cell - below, below)

    store(index, longitude_stencil, lon)
    store(index + 1, latitude_stencil, lat)
    for g, source in enumerate(sources):
      columns = [
          _load(vertical[g][0], v // num_p * source.table_columns + n)
          for n in range(source.table_columns)
      ]
      lower, upper, *columns, level = columns

      def vertical_stencil(sigma):
        sigma = jnp.minimum(jnp.maximum(sigma, lower), upper)  # pylint: disable=cell-var-from-loop
        width = _num_constants(source.order, vertical=True)  # pylint: disable=cell-var-from-loop
        stencil = lagrange_interpolation.vertical_stencil_from_constants(
            sigma,
            _lookup_cells(sigma, columns, width),  # pylint: disable=cell-var-from-loop
            source.num_nodes,  # pylint: disable=cell-var-from-loop
            source.order,  # pylint: disable=cell-var-from-loop
            False,
        )
        start = stencil.indices[0] - level.astype(jnp.int32)  # pylint: disable=cell-var-from-loop
        return stencil.weights, (start, stencil.bracket_offset)

      store(index + 2 + g, vertical_stencil, sigma)

  def visit_register(step, refs, v, index, visit):
    """Calls `visit(g, refs, position)` for every source of a register."""
    _, _, vertical, (ring, scratch), stencils, ranges = refs
    lon_refs, lat_refs, level_refs = [scratch[n::3] for n in range(3)]
    any_limited = any(s.limited_start < s.channels for s in sources)
    m, p = divmod(v, num_p)

    lon0, num_lon = load_range(ranges, index, size)
    # Columns are taken `counts[case]` at a time, within the ring's.
    case, count = 0, counts[0]
    if len(counts) > 1:
      above = [num_lon > n for n in counts[:-1]]
      case = _sum([a.astype(jnp.int32) for a in above])
      count = counts[0] + _sum(
          [
              jnp.where(a, high - low, 0)
              for a, low, high in zip(above, counts, counts[1:])
          ]
      )
    lon0 = jnp.minimum(lon0, last_window - count)
    spread_stencil(lon_refs, stencils, index, lon0, count, size, any_limited)
    lat0, num_lat = load_range(ranges, index + 1, size)
    spread_stencil(
        lat_refs, stencils, index + 1, lat0, num_lat, size, any_limited
    )
    # Ring row of stencil row 0 of the arrival row.
    row = step - (layout.window_rows - 1) + layout.lat_shift + _below(order)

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
      )
      visit(g, (ring, vertical[g][1], scratch), position)

  def visit_registers(step, refs, visit, with_derivatives=False):
    """Calls `visit(v, g, refs, position)` for every register and source."""
    for first in range(0, lift.registers, _BATCH):
      batch = range(first, min(first + _BATCH, lift.registers))
      for v in batch:
        compute_stencils(refs, v, (v - first) * num_axes, with_derivatives)
      for v in batch:
        visit_register(
            step, refs, v, (v - first) * num_axes, functools.partial(visit, v)
        )

  def is_filling(step):
    """Whether the window of an arrival row is still incomplete."""
    ranges = [
        (start, start + layout.window_rows - 1)
        for start in layout.segment_steps
    ]
    inside = [(step >= start) & (step < stop) for start, stop in ranges]
    return functools.reduce(jnp.logical_or, inside)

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

  def start_row(ring_ct, step):
    row = step & (layout.ring_rows - 1)
    zero = jnp.zeros(_REGISTER, jnp.float32)
    for n in range(layout.ring_registers(total) // layout.ring_rows):
      register = ring_register(row, 0, 0, first_column) + n
      _store(ring_ct, register, zero)

  def finish_row(ring_ct, field_cts, step):
    """The transpose of `ingest`, for the row that leaves the window."""
    row = (step - (layout.window_rows - 1)) & (layout.ring_rows - 1)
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

  return kernel, adjoint_kernel


def _scattered_registers(layout: _KernelLayout) -> tuple[int, int, int]:
  """Registers for the weights of all columns, rows and levels in reach."""
  levels = 2 * layout.level_shift + 1 + 4 + 2
  return layout.window_columns, layout.window_rows, levels


def _stencil_registers(layout: _KernelLayout, adjoint: bool) -> int:
  """Registers to store the stencils of a batch of registers of queries."""
  num_stencils = min(layout.lift.registers, _BATCH) * (2 + len(layout.sources))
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
  available = _SCRATCH_BYTES // (_SUBLANES * _LANES * 4) - constant - spilled
  return max(available // (per_channel + spilled_per_channel), 0)


def _fit_ring(layout: _KernelLayout, adjoint: bool) -> _KernelLayout:
  """`layout` with the fastest ring that fits at least one channel."""
  return dataclasses.replace(
      layout, compact=_ring_channels(layout, adjoint) == 0
  )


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


def _call_kernel(inputs, layout: _KernelLayout, interpret: bool, out_ct=None):
  """Calls the kernel, or its adjoint if given a cotangent `out_ct`."""
  fields, queries, lat_table, vertical = inputs
  lift, window_rows = layout.lift, layout.window_rows
  num_rows = lat_table.shape[0]
  channels = sum(s.channels for s in layout.sources)

  def arrival_row(step):
    filled = [
        jnp.clip(step - start, 0, window_rows - 1)
        for start in layout.segment_steps
    ]
    return jnp.minimum(step - _sum(filled), num_rows - 1)

  source_row = lambda step: jnp.minimum(step, layout.num_steps - 1)
  finished_row = lambda step: jnp.maximum(step - (window_rows - 1), 0)
  constant = lambda step: 0

  def spec(x, index):
    shape = (None,) + x.shape[1:]
    return pl.BlockSpec(shape, lambda step: (index(step), 0, 0))

  args = [(x, source_row) for x in fields]
  args += [(x, arrival_row) for x in (*queries, lat_table)]
  args += [(x, constant) for x in jax.tree.leaves(vertical)]

  scratch = lambda n: pltpu.VMEM((n * _SUBLANES, _LANES), jnp.float32)
  ring = scratch(layout.ring_registers(channels))
  num_stencils = min(lift.registers, _BATCH) * (2 + len(layout.sources))
  scratch_shapes = [
      ring,
      scratch(_stencil_registers(layout, adjoint=out_ct is not None)),
      pltpu.VMEM((num_stencils * 2, _LANES), jnp.float32),
  ]
  stencil = [scratch(n) for n in _scattered_registers(layout)]

  as_struct = lambda x: jax.ShapeDtypeStruct(x.shape, jnp.float32)
  kernel, adjoint_kernel = _make_kernels(layout)
  if out_ct is None:
    shape = (num_rows, channels * lift.registers * _SUBLANES, _LANES)
    out = jax.ShapeDtypeStruct(shape, jnp.float32)
    out_specs = spec(out, arrival_row)
    num_steps = layout.num_steps
    scratch_shapes += stencil * 2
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
  )(*(x for x, _ in args))


def _interpolate_lifted(
    fields, queries, tables, layout: _KernelLayout, interpret: bool
):
  """The kernel's output, with the adjoint kernel as its derivative.

  Args:
    fields: per source, [step, channel * registers * 8, 128] rows.
    queries: the lifted `_Queries`.
    tables: the `_latitude_table` and per source the lifted `_level_table` and
      bound reference (or None). They are taken as constant.
    layout: static geometry of the kernel.
    interpret: whether to run the Pallas interpreter.

  Returns:
    [row, channel * registers * 8, 128] values.
  """
  ends = np.cumsum([0] + [s.channels for s in layout.sources])

  def chunks(fields, queries, tables, adjoint):
    """Yields channel groups, and the inputs and layout of the kernel."""
    lat_table, vertical = tables
    ring_layout = _fit_ring(layout, adjoint)
    for chunk in _channel_chunks(ring_layout, adjoint):
      statics = [
          layout.sources[g].slice_channels(start, stop)
          for g, start, stop in chunk
      ]
      slices = []
      for g, start, stop in chunk:
        size = fields[g].shape[1] // layout.sources[g].channels
        slices.append(slice(start * size, stop * size))
      chunk_vertical = [
          (vertical[g][0], vertical[g][1] if s.has_reference else None)
          for (g, _, _), s in zip(chunk, statics)
      ]
      values = [fields[g][:, at] for (g, _, _), at in zip(chunk, slices)]
      yield (
          chunk,
          (values, queries, lat_table, chunk_vertical),
          dataclasses.replace(ring_layout, sources=tuple(statics)),
      )

  @jax.custom_vjp
  def function(*args):
    results = [
        _call_kernel(inputs, chunk_layout, interpret)
        for _, inputs, chunk_layout in chunks(*args, adjoint=False)
    ]
    return jnp.concatenate(results, axis=1)

  def forward(*args):
    return function(*args), args

  def backward(args, out_ct):
    fields, queries, _ = args
    size = layout.lift.registers * _SUBLANES
    field_cts = [[] for _ in fields]
    query_cts = []
    for chunk, inputs, chunk_layout in chunks(*args, adjoint=True):
      first = ends[chunk[0][0]] + chunk[0][1]
      channels = sum(s.channels for s in chunk_layout.sources)
      cts = _call_kernel(
          inputs,
          chunk_layout,
          interpret,
          out_ct[:, first * size : (first + channels) * size],
      )
      for (g, _, _), ct in zip(chunk, cts):
        field_cts[g].append(ct)
      query_cts.append(cts[len(chunk) :])
    return (
        [jnp.concatenate(x, axis=1) for x in field_cts],
        type(queries)(*(_sum(x) for x in zip(*query_cts))),
        None,  # The tables are constant.
    )

  function.defvjp(forward, backward)
  return function(fields, queries, tables)


def _run_kernel(
    sources: Sequence[_Source],
    queries: Sequence[jax.Array],
    lat_table: jax.Array,
    layout: _KernelLayout,
    block: _Block,
    interpret: bool,
) -> list[jax.Array]:
  """Interpolates all arrival rows, giving [channel, level, row, lon].

  Args:
    sources: the fields.
    queries: the lifted `_Queries`.
    lat_table: the `_latitude_table`.
    layout: static geometry of the kernel.
    block: the part of the grid to interpolate.
    interpret: whether to run the Pallas interpreter.
  """
  lift = layout.lift
  num_rows = lat_table.shape[0]

  def lift_source(source: _Source) -> jax.Array:
    """[step, channel * M * P * 8, 128]."""
    x = source.values.transpose(1, 0, 3, 2)  # [level, channel, row, lon]
    x = _source_steps(x, layout, block.row_origin)
    y = lift(x[: lift.m * _SUBLANES])
    shape = y.shape[:2]
    if x.shape[0] > lift.m * _SUBLANES:
      y = y.reshape(shape + (lift.m, lift.p, _SUBLANES, _LANES))
      last = x[-1].reshape(shape + (lift.lanes, lift.p, 1))
      last = last.transpose(0, 1, 3, 4, 2)
      last = jnp.pad(last, [(0, 0)] * 4 + [(0, _LANES - lift.lanes)])
      last = jnp.concatenate([last, y[:, :, 0, :, 1:]], axis=-2)
      y = jnp.concatenate([y, last[:, :, jnp.newaxis]], axis=2)
    return y.transpose(1, 0, *range(2, y.ndim)).reshape(
        layout.num_steps, -1, _LANES
    )

  def lift_levels(x: jax.Array) -> jax.Array:
    """[level, column] -> [1, M * column * 8, 128], alike in all lanes."""
    level = np.arange(lift.m) + lift.m * np.arange(_SUBLANES)[:, np.newaxis]
    x = x[np.minimum(level, x.shape[0] - 1)]  # [sublane, m, column]
    x = x.transpose(1, 2, 0).reshape(1, -1, 1)
    return jnp.broadcast_to(x, x.shape[:-1] + (_LANES,))

  vertical = []
  for source, static in zip(sources, layout.sources):
    table = _level_table(source, block.levels, layout.level_shift, jnp.float32)
    reference = None
    if static.has_reference:
      reference = lift_levels(source.reference[block.levels, jnp.newaxis])
    vertical.append((lift_levels(table), reference))
  tables = (lat_table[:, jnp.newaxis], vertical)
  result = _interpolate_lifted(
      [lift_source(s) for s in sources],
      queries,
      jax.tree.map(lax.stop_gradient, tables),
      layout,
      interpret,
  )
  channels = sum(s.channels for s in layout.sources)
  result = lift.inverse(result.reshape(num_rows, channels, -1, _LANES))
  result = result.transpose(2, 0, 1, 3)  # [channel, level, row, lon]
  ends = np.cumsum([s.channels for s in layout.sources])
  return [
      result[end - s.channels : end] for end, s in zip(ends, layout.sources)
  ]


#  =============================================================================
#  Thinned rows.
#  =============================================================================


def _max_lon_shift(lat_shift: int) -> int:
  """Displacement limit in longitude cells, for a limit of `lat_shift` rows."""
  return max(min(4 * lat_shift, 8), 3 * lat_shift)


def _segments(
    grid: spherical_harmonic.Grid, lat_shift: int, lon_shift: int
) -> tuple[_Segment, ...]:
  """Divides the arrival rows by the number of longitudes to keep in sources.

  A displacement by the angle d from colatitude c changes the longitude by up to
  arcsin(sin(d) / sin(c)). Rows where `lon_shift` nodes don't cover that for a
  displacement by `lat_shift` rows are thinned, by powers of two, until they do
  or until the nodes reach all the way round. This much thinning is then also
  used for the following rows, as long as it resolves them well enough.
  """
  n_lon, n_lat = grid.nodal_shape
  sin_colat = np.sqrt(1 - np.square(grid.nodal_axes[1]))
  displacement = np.sin(min(lat_shift * np.pi / n_lat, np.pi / 2))

  def most_lons(row: int) -> int:
    kept = n_lon
    while kept > 2 * lon_shift and kept % 2 == 0:
      # Arrival points between kept nodes are up to a cell nearer to the limit.
      cells = lon_shift if kept == n_lon else lon_shift - 1
      reach = np.sin(min(2 * np.pi * cells / kept, np.pi / 2))
      if sin_colat[row] * reach >= displacement:
        break
      kept //= 2
    return kept

  segments = []
  for row in range(n_lat // 2):
    most = most_lons(row)
    if most == n_lon:
      break
    if segments:
      start, _, kept = dataclasses.astuple(segments[-1])
      if kept == most or kept >= _THINNED_RESOLUTION * n_lon * sin_colat[row]:
        segments[-1] = _Segment(start, row + 1, kept)
        continue
    segments.append(_Segment(row, row + 1, most))
  thinned = segments[-1].stop if segments else 0
  mirrored = [
      _Segment(n_lat - s.stop, n_lat - s.start, s.kept_lons)
      for s in reversed(segments)
  ]
  middle = _Segment(thinned, n_lat - thinned, n_lon)
  if middle.start < middle.stop:
    mirrored = [middle] + mirrored
  return tuple(segments + mirrored)


def _kept_lons(segments: Sequence[_Segment]) -> np.ndarray:
  """Number of longitudes kept in the sources of each arrival row."""
  return np.concatenate(
      [np.full(s.stop - s.start, s.kept_lons) for s in segments]
  )


def _source_steps(
    x: jax.Array, layout: _KernelLayout, row_origin: int
) -> jax.Array:
  """Source rows `[..., row, lon]` in the order the kernel reads them.

  Row 0 of `x` is `row_origin` rows from the first arrival row.
  """
  n_rows, n_lon = x.shape[-2:]
  first = -row_origin - layout.lat_shift - _below(layout.order)
  leading = [(0, 0)] * (x.ndim - 2)
  steps = []
  for segment in layout.segments:
    start = segment.start + first
    stop = segment.stop + first + layout.window_rows - 1
    y = x[..., max(start, 0) : min(stop, n_rows), :]
    # Rows beyond the pole halo belong to windows but to no stencil.
    pad = (max(-start, 0), max(stop - n_rows, 0))
    y = jnp.pad(y, leading + [pad, (0, 0)])
    stride = n_lon // segment.kept_lons
    if stride > 1:
      y = jnp.concatenate([y[..., ::stride]] * stride, axis=-1)
    steps.append(y)
  return jnp.concatenate(steps, axis=-2)


def _lift_queries(
    x: jax.Array, segments: Sequence[_Segment], lift: _Lift
) -> jax.Array:
  """[level, lon, row] -> [row, m * p * 8, 128], ordered for thinned sources.

  In a row whose sources keep every q-th of n * q longitudes, longitude
  `i * q + r` moves to `r * n + i`, for i < n and r < q. This is done in the
  same transpose as the lift, since every transpose is slow.
  """
  pad = lift.m * _SUBLANES - x.shape[0]
  x = jnp.pad(x, [(0, pad), (0, 0), (0, 0)], mode='edge')
  parts = []
  for segment in segments:
    y = x[..., segment.start : segment.stop]
    kept_lons, rows = segment.kept_lons, y.shape[-1]
    if kept_lons % lift.p:  # Takes two transposes.
      y = y.reshape(y.shape[0], kept_lons, -1, rows).swapaxes(1, 2)
      kept_lons = lift.num_lons
    shape = (_SUBLANES, lift.m, kept_lons // lift.p, lift.p, -1, rows)
    y = y.reshape(shape).transpose(5, 1, 3, 0, 4, 2)
    parts.append(y.reshape(rows, lift.registers * _SUBLANES, lift.lanes))
  y = jnp.concatenate(parts)
  return jnp.pad(y, [(0, 0), (0, 0), (0, _LANES - lift.lanes)], mode='edge')


def _from_thinned_order(
    x: jax.Array, segments: Sequence[_Segment]
) -> jax.Array:
  """Undoes the reordering by `_lift_queries` in `x` [..., row, lon]."""
  parts = []
  for segment in segments:
    y = x[..., segment.start : segment.stop, :]
    if segment.kept_lons < y.shape[-1]:
      shape = y.shape[:-1] + (-1, segment.kept_lons)
      y = y.reshape(shape).swapaxes(-1, -2).reshape(y.shape)
    parts.append(y)
  return jnp.concatenate(parts, axis=-2)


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
    segments: tuple[_Segment, ...],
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
      lon_shift=_max_lon_shift(lat_shift),
      segments=segments,
  )


def _slab_levels(
    sources: Sequence[_Source],
    num_levels: int,
    grid: spherical_harmonic.Grid,
    order: str,
    lat_shift: int,
    level_shift: int,
) -> int | None:
  """Number of levels to interpolate at a time, or None if no number fits."""
  for levels in _SLAB_LEVELS:
    levels = min(levels, num_levels)
    if levels < num_levels and levels <= 2 * _level_halo(level_shift):
      break
    # The layout takes a source with more levels than a slab, which it has if it
    # is on the boundaries of the levels, to need the additional register.
    layout = _kernel_layout(
        sources, levels, grid, order, lat_shift, level_shift, segments=()
    )
    if all(
        _ring_channels(_fit_ring(layout, adjoint), adjoint)
        for adjoint in (False, True)
    ):
      return levels
  return None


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
    level_shift: int,
) -> list[jax.Array]:
  """`_interpolate_block`, for a limited number of levels at a time.

  The kernel's register layout needs sources and queries on the same levels, so
  the levels that a slab shares with its neighbors are interpolated twice.
  """
  num_levels = lon.shape[0]
  halo = _level_halo(level_shift)
  slab_levels = _slab_levels(
      sources, num_levels, grid, order, lat_shift, level_shift
  )
  num_slabs = 1
  if slab_levels < num_levels:
    num_slabs = -(-num_levels // (slab_levels - 2 * halo))
  edges = np.linspace(0, num_levels, num_slabs + 1).round().astype(int).tolist()
  results = []
  for start, stop in zip(edges[:-1], edges[1:]):
    first, last = max(start - halo, 0), min(stop + halo, num_levels)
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
  return [jnp.concatenate(x, axis=1) for x in zip(*results)]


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
  segments = block.segments
  lon_shift = _max_lon_shift(lat_shift)
  num_levels, n_lon, _ = lon.shape
  kept_lons = _kept_lons(segments)
  lon_index = np.arange(n_lon, dtype=np.int32)[:, np.newaxis]
  arrival = lon_index // (n_lon // kept_lons)
  lat_bounds = lagrange_interpolation.lat_clamp_bounds(
      grid, lat_shift, order, sin_lat.dtype
  )
  queries = _Queries(
      lon=_lon_displacement(grid, lon, kept_lons, arrival),
      lat=jnp.clip(
          lagrange_interpolation.latitude_from_sin(sin_lat),
          *(jnp.asarray(x)[block.rows] for x in lat_bounds),
      ),
      sigma=sigma,
  )
  lat_table = _latitude_table(grid, order, block.rows, lat_shift, sin_lat.dtype)
  layout = _kernel_layout(
      sources, num_levels, grid, order, lat_shift, level_shift, segments
  )
  results = _run_kernel(
      sources,
      _Queries(*(_lift_queries(x, segments, layout.lift) for x in queries)),
      lat_table,
      layout,
      block,
      interpret=not lagrange_interpolation.targets_tpu(grid),
  )
  return [_from_thinned_order(x, segments).swapaxes(2, 3) for x in results]


def _local_segments(
    segments: Sequence[_Segment], start: int, stop: int
) -> tuple[_Segment, ...]:
  """The part of the segments in rows `[start, stop)`, numbered from there."""
  clipped = [
      _Segment(
          max(s.start, start) - start, min(s.stop, stop) - start, s.kept_lons
      )
      for s in segments
  ]
  return tuple(s for s in clipped if s.start < s.stop)


def _slice_with_edges(
    x: jax.Array, axis: int, start: Array, size: int, pad: int
) -> jax.Array:
  """`x[start:start + size]` along `axis`, up to `pad` beyond either end."""
  width = [(0, 0)] * x.ndim
  width[axis] = (pad, pad)
  x = jnp.pad(x, width, mode='edge')
  return lax.dynamic_slice_in_dim(x, start + pad, size, axis)


def _interpolate_shard(
    values: Sequence[jax.Array],
    queries: Sequence[jax.Array],
    make_sources,
    grid: spherical_harmonic.Grid,
    *,
    order: str,
    lat_shift: int,
    level_shift: int,
) -> list[jax.Array]:
  """`_interpolate` of one shard, called inside a `shard_map`.

  Args:
    values: per source, the shard's [channel, level, lon, lat] block.
    queries: the shard's `(lon, sin_lat, sigma)`.
    make_sources: function from `values` with halos to a list of `_Source`.
    grid: the horizontal grid.
    order: horizontal interpolation order.
    lat_shift: latitude window half-width.
    level_shift: vertical window half-width.
  """
  mesh = grid.spmd_mesh
  x_shards, y_shards = mesh.shape['x'], mesh.shape['y']
  z_shards = semi_lagrangian_matmul.mesh_z_shards(mesh)
  num_levels, num_lons, num_rows = queries[0].shape
  if x_shards > 1:
    # The kernel relies on longitude being periodic, so every shard along 'x'
    # interpolates all longitudes.
    queries = [lax.all_gather(q, 'x', axis=1, tiled=True) for q in queries]

  # Latitude rows `first_row - lat_halo` to `first_row + num_rows + lat_halo`.
  lat_halo = lat_shift + lagrange_interpolation.HALO_WIDTH
  # Levels `first_level - level_halo` to
  # `first_level + num_levels + level_halo`.
  level_halo = _level_halo(level_shift) if z_shards > 1 else 0
  first_row, first_level = 0, 0
  extended = []
  for x in values:
    total_levels = x.shape[1] * z_shards
    x, first_row, origin = (
        semi_lagrangian_matmul._gather_longitude_and_lat_halo(  # pylint: disable=protected-access
            x, grid, lat_shift, x_shards
        )
    )
    if isinstance(origin, int):  # All rows: the halo doesn't fit in a shard.
      x = _slice_with_edges(
          x, 3, first_row - lat_shift, num_rows + 2 * lat_halo, lat_shift
      )
    x, first_level, _, halo = semi_lagrangian_matmul._gather_z_with_halo(  # pylint: disable=protected-access
        x,
        z_shards=z_shards,
        n_src=total_levels,
        n_src_padded=total_levels,
        n_query=num_levels * z_shards,
        n_query_loc=num_levels,
        max_vertical_shift=level_shift,
    )
    if level_halo and not halo:  # All levels, likewise.
      x = _slice_with_edges(
          x,
          1,
          first_level - level_halo,
          num_levels + 2 * level_halo,
          level_halo,
      )
    extended.append(x)

  # The halo levels take part in the kernel's register layout, so they are
  # interpolated too, at the departure points of the nearest level.
  pad = [(level_halo, level_halo), (0, 0), (0, 0)]
  queries = [jnp.pad(q, pad, mode='edge') for q in queries]
  all_levels = num_levels * z_shards
  levels = first_level - level_halo + jnp.arange(queries[0].shape[0])
  levels = jnp.clip(levels, 0, all_levels - 1).astype(jnp.int32)
  rows = first_row + jnp.arange(num_rows, dtype=jnp.int32)

  # The kernel's layout is static, but depends on the thinning of the rows.
  segments = _segments(grid, lat_shift, _max_lon_shift(lat_shift))
  shard_segments = [
      _local_segments(segments, n * num_rows, (n + 1) * num_rows)
      for n in range(y_shards)
  ]
  distinct = sorted(set(shard_segments), key=shard_segments.index)

  def branch(segments):
    def run(extended, queries, rows, levels):
      return _interpolate_slabs(
          make_sources(extended),
          grid,
          *queries,
          _Block(segments, rows, levels, row_origin=-lat_halo),
          order=order,
          lat_shift=lat_shift,
          level_shift=level_shift,
      )

    return run

  operands = (extended, queries, rows, levels)
  if len(distinct) == 1:
    results = branch(distinct[0])(*operands)
  else:
    index = np.array([distinct.index(s) for s in shard_segments])
    results = lax.switch(
        jnp.asarray(index)[lax.axis_index('y')],
        [branch(s) for s in distinct],
        *operands,
    )
  results = [r[:, level_halo : level_halo + num_levels] for r in results]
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
    max_vertical_shift: int,
) -> list[jax.Array]:
  """Interpolates every source at queries [level, longitude, latitude].

  Returns, per source, [channel, level, longitude, latitude] values.
  """
  kwargs = dict(
      order=order,
      lat_shift=lagrange_interpolation.effective_window_shift(max_lat_shift),
      level_shift=lagrange_interpolation.effective_window_shift(
          max_vertical_shift
      ),
  )
  mesh = semi_lagrangian_matmul.spatial_mesh(grid)
  if mesh is None:
    segments = _segments(
        grid, kwargs['lat_shift'], _max_lon_shift(kwargs['lat_shift'])
    )
    block = _Block(
        segments,
        rows=np.arange(grid.latitude_nodes, dtype=np.int32),
        levels=np.arange(lon.shape[0], dtype=np.int32),
        row_origin=-lagrange_interpolation.HALO_WIDTH,
    )
    sources = [
        dataclasses.replace(
            s,
            values=lagrange_interpolation.extend_with_pole_halo(s.values, grid),
        )
        for s in sources
    ]
    return _interpolate_slabs(
        sources, grid, lon, sin_lat, sigma, block, **kwargs
    )

  z_axis = 'z' if semi_lagrangian_matmul.mesh_z_shards(mesh) > 1 else None
  query_spec = P(z_axis, 'x', 'y')
  value_spec = P(None, z_axis, 'x', 'y')
  constants = [(s.nodes, s.reference) for s in sources]

  def function(values, queries, constants):
    def make_sources(values):
      return [
          dataclasses.replace(s, values=x, nodes=nodes, reference=reference)
          for s, x, (nodes, reference) in zip(sources, values, constants)
      ]

    return _interpolate_shard(values, queries, make_sources, grid, **kwargs)

  return jax.shard_map(
      function,
      mesh=mesh,
      in_specs=(
          [value_spec] * len(sources),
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
  )([s.values for s in sources], [lon, sin_lat, sigma], constants)


def _is_supported(
    sources: Sequence[_Source],
    grid: spherical_harmonic.Grid,
    queries: Sequence[jax.Array],
    order: str,
    max_lat_shift: int,
    max_vertical_shift: int,
) -> bool:
  """Whether the kernel applies. If not, warns that 'matmul' is used."""
  mesh = semi_lagrangian_matmul.spatial_mesh(grid)
  z_shards = semi_lagrangian_matmul.mesh_z_shards(mesh)
  lat_shift = lagrange_interpolation.effective_window_shift(max_lat_shift)
  level_shift = lagrange_interpolation.effective_window_shift(
      max_vertical_shift
  )
  num_levels = queries[0].shape[0]
  arrays = [*queries, *(s.values for s in sources)]

  def fits() -> bool:
    levels = num_levels // z_shards
    if z_shards > 1:
      levels += 2 * _level_halo(level_shift)
    slab = _slab_levels(sources, levels, grid, order, lat_shift, level_shift)
    return slab is not None

  if not (_INTERPRET or lagrange_interpolation.targets_tpu(grid)):
    reason = 'the platform is not a TPU'
  elif any(x.dtype != jnp.float32 for x in arrays):
    reason = 'not all inputs are float32'
  elif grid.nodal_padding != (0, 0):
    reason = 'the nodal grid is padded'
  elif num_levels < _SUBLANES or num_levels % z_shards:
    reason = f'{num_levels} levels are too few, or not divisible among shards'
  elif grid.longitude_nodes < max(
      32, _max_lon_shift(lat_shift) + 4
  ) or grid.latitude_nodes < max(16, 2 * lat_shift + 4):
    reason = f'the grid is too small for a window of {lat_shift} cells'
  elif not fits():
    reason = 'the windows are too large for the scratch memory of a TPU'
  else:
    return True
  warnings.warn(f"method='matmul' is used instead of 'pallas' since {reason}.")
  return False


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

  Falls back to that function, with a warning, on platforms other than TPU, on a
  grid with nodal padding, for dtypes other than float32, for fewer than 8
  levels and for windows that are too large for the grid or the kernel's scratch
  memory.
  """
  num_channels = fields_4d.shape[0]
  limited_start = num_channels if limiter is None else limited_channel_start
  if limited_start >= num_channels:
    limiter_bound_reference = None

  def matmul(fields, lon, sin_lat, sigma, nodes, reference):
    return semi_lagrangian_matmul.interpolate_3d_grid(
        fields,
        grid,
        lon,
        sin_lat,
        sigma,
        nodes,
        order=order,
        limiter=limiter,
        vertical_order=vertical_order,
        limiter_bound_reference=reference,
        max_lat_shift=max_lat_shift,
        max_vertical_shift=max_vertical_shift,
        limited_channel_start=limited_channel_start,
        trilinear_channel_start=trilinear_channel_start,
    )

  nodes = jnp.asarray(sigma_nodes, jnp.float32)
  reference = limiter_bound_reference
  if reference is not None:
    reference = jnp.asarray(reference, jnp.float32)
    reference = reference - reference.mean()
  source = _Source(fields_4d, nodes, vertical_order, limited_start, reference)
  queries = (lon, sin_lat, sigma)
  shifts = (max_lat_shift, max_vertical_shift)
  if lon.shape[0] != fields_4d.shape[1] or not _is_supported(
      [source], grid, queries, order, *shifts
  ):
    return matmul(fields_4d, *queries, sigma_nodes, limiter_bound_reference)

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

  def matmul(wind, sigma_dot, lon, sin_lat, sigma, centers, boundaries):
    return semi_lagrangian_matmul.interpolate_3d_wind_and_sigma_dot(
        wind,
        sigma_dot,
        grid,
        lon,
        sin_lat,
        sigma,
        centers,
        boundaries,
        max_lat_shift=max_lat_shift,
        max_vertical_shift=max_vertical_shift,
    )

  sources = [
      _Source(x, jnp.asarray(nodes, jnp.float32), 'linear', x.shape[0])
      for x, nodes in ((wind, centers), (sigma_dot[jnp.newaxis], boundaries))
  ]
  queries = (lon, sin_lat, sigma)
  shifts = (max_lat_shift, max_vertical_shift)
  if not _is_supported(sources, grid, queries, 'linear', *shifts):
    return matmul(wind, sigma_dot, *queries, centers, boundaries)
  wind_out, sigma_dot_out = _interpolate(
      sources, grid, *queries, 'linear', *shifts
  )
  return wind_out, sigma_dot_out[0]
