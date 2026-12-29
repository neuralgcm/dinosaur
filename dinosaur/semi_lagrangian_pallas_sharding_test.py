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

"""Tests of the Pallas interpolation kernel on sharded grids.

The shards are fake CPU devices, on which the Pallas interpreter runs the
kernel.
"""

import dataclasses
import functools
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import chex
from dinosaur import coordinate_systems
from dinosaur import primitive_equations
from dinosaur import scales
from dinosaur import semi_lagrangian
from dinosaur import semi_lagrangian_limits
from dinosaur import sigma_coordinates
from dinosaur import spherical_harmonic
import jax
import jax.numpy as jnp
import numpy as np

try:
  from dinosaur import semi_lagrangian_pallas  # pylint: disable=g-import-not-at-top
except ImportError as e:  # JAX is too old.
  raise absltest.unittest.SkipTest(str(e))

_NUM_DEVICES = 8

try:
  chex.set_n_cpu_devices(_NUM_DEVICES)  # at top level for standalone pytest
except RuntimeError:
  pass  # The backend was initialized before; `_sharded` checks the devices.


# These helpers are the same as in `semi_lagrangian_pallas_test.py`, since
# importing one test from another doesn't work with some build systems.


def _grid(longitude_nodes, latitude_nodes):
  return spherical_harmonic.Grid(
      longitude_nodes=longitude_nodes,
      latitude_nodes=latitude_nodes,
      longitude_wavenumbers=11,
      total_wavenumbers=12,
  )


def _nodes(levels):
  boundaries = np.linspace(0, 1, levels + 1) ** 1.2
  return (boundaries[1:] + boundaries[:-1]) / 2, boundaries


def _setup(grid, levels, channels, *, cells=1.0, seed=0):
  """Random fields, and departure points of a smooth flow plus noise.

  Points are displaced by up to `cells` rows, whatever the direction.
  """
  rng = np.random.default_rng(seed)
  centers, _ = _nodes(levels)
  n_lon, n_lat = grid.nodal_shape
  lon, sin_lat = np.meshgrid(*grid.nodal_axes, indexing='ij')
  lat = np.arcsin(sin_lat)
  shape = (levels, n_lon, n_lat)

  def noise(scale):
    return scale * rng.uniform(-1, 1, shape)

  row = np.pi / n_lat
  arrival = np.stack(
      [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]
  )
  east = np.stack([-np.sin(lon), np.cos(lon), 0 * lon])
  north = np.stack(
      [-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)]
  )
  distance = np.tan(row * cells * (0.7 * np.sin(2 * lon + lat) + noise(0.3)))
  direction = lon - lat + noise(0.5)
  u = distance * np.cos(direction)
  v = distance * np.sin(direction)
  point = (
      arrival[:, np.newaxis]
      + east[:, np.newaxis] * u
      + north[:, np.newaxis] * v
  )
  point /= np.linalg.norm(point, axis=0)
  k = np.arange(levels)[:, np.newaxis, np.newaxis]
  level = np.clip(k + cells * np.sin(lon + 2 * lat) + noise(0.5), 0, levels - 1)
  sigma = np.interp(level, np.arange(levels), centers)
  fields = 250 + 30 * rng.standard_normal((channels,) + shape)
  queries = (np.arctan2(point[1], point[0]), point[2], sigma)
  to_jax = lambda x: jnp.asarray(x, jnp.float32)
  return to_jax(fields), jax.tree.map(to_jax, queries), centers


def _set_up_kernel(test):
  """Makes `test` run the kernel, off TPU in the Pallas interpreter."""
  test.enter_context(
      mock.patch.object(semi_lagrangian_pallas, '_INTERPRET', True)
  )
  # Other test modules enable float64 for the whole process when imported.
  test.enter_context(jax.enable_x64(False))


def _sharded(grid, z, x, y, nodal_shape_multiple=1):
  if len(jax.devices()) < z * x * y:
    raise absltest.unittest.SkipTest(f'needs {z * x * y} devices')
  devices = np.array(jax.devices()[: z * x * y]).reshape((z, x, y))
  mesh = jax.sharding.Mesh(devices, axis_names=['z', 'x', 'y'])
  return dataclasses.replace(
      grid,
      spmd_mesh=mesh,
      spherical_harmonics_impl=functools.partial(
          spherical_harmonic.FastSphericalHarmonics,
          nodal_shape_multiple=nodal_shape_multiple,
      ),
  )


def _interpolate(
    fields, grid, lon, sin_lat, sigma, *, levels, order='cubic', limited=False
):
  nodes, _ = _nodes(levels)
  return semi_lagrangian.interpolate_3d(
      fields,
      grid,
      lon,
      sin_lat,
      sigma,
      nodes,
      order=order,
      vertical_order=order,
      limiter='quasi_monotone' if limited else None,
      limiter_bound_reference=100 * nodes**2 if limited else None,
      method='pallas',
      max_lat_shift=2,
      max_vertical_shift=2,
  )


def _values_and_gradients(grid, levels):
  """Cubic interpolation, and its cotangents."""
  fields, queries, _ = _setup(
      grid, levels, 1, cells=2.5
  )
  weights = np.random.default_rng(2).standard_normal(fields.shape)
  weights = jnp.asarray(weights, fields.dtype)

  @jax.jit
  def run(fields, *queries):
    values, vjp = jax.vjp(
        lambda f, *q: _interpolate(f, grid, *q, levels=levels),
        fields,
        *queries,
    )
    return values, vjp(weights)

  return run(fields, *queries)


class SemiLagrangianPallasShardingTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    _set_up_kernel(self)

  def _assert_close(self, actual, expected, rtol=1e-5):
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
      np.testing.assert_allclose(a, b, atol=rtol * np.abs(b).max())

  def test_values_and_gradients(self):
    grid = _grid(32, 16)
    expected = _values_and_gradients(grid, 16)
    for z, x, y in ((1, 1, 2), (1, 1, 4), (2, 1, 1), (1, 2, 1)):
      with self.subTest(f'{z=}, {x=}, {y=}'):
        actual = _values_and_gradients(_sharded(grid, z, x, y), 16)
        # Rounding depends on the CPU: gradients with respect to latitude
        # differ by 2e-5 with AVX2.
        self._assert_close(actual, expected, rtol=5e-5)

  @parameterized.parameters(
      dict(y=1, spmd_axis_name='batch'),
      dict(y=1, spmd_axis_name=None),
      dict(y=2, spmd_axis_name='batch'),
  )
  def test_batch_axis(self, y, spmd_axis_name):
    """A mesh may also, or only, spread the members of a batch."""
    levels = 8
    grid = spherical_harmonic.Grid.T21(
        spherical_harmonics_impl=spherical_harmonic.FastSphericalHarmonics
    )
    if len(jax.devices()) < 2 * y:
      raise absltest.unittest.SkipTest(f'needs {2 * y} devices')
    mesh = jax.sharding.Mesh(
        np.array(jax.devices()[: 2 * y]).reshape((2, 1, 1, y)),
        axis_names=['batch', 'z', 'x', 'y'],
    )
    members = [
        _setup(grid, levels, 1, seed=seed)
        for seed in range(2)
    ]
    args = [
        jnp.stack(x) for x in zip(*((f, *queries) for f, queries, _ in members))
    ]

    def run(grid, *args, **vmap_kwargs):
      def loss(fields, *queries):
        out = _interpolate(fields, grid, *queries, levels=levels)
        return jnp.sum(jnp.sin(out)), out

      fn = jax.value_and_grad(loss, argnums=(0, 1, 2, 3), has_aux=True)
      return jax.jit(jax.vmap(fn, **vmap_kwargs))(*args)

    call_kernel = semi_lagrangian_pallas._call_kernel

    def check_axes(*args, **kwargs):
      # On several devices, JAX rejects a kernel elsewhere, but only on TPU.
      self.assertEqual(
          set(jax.sharding.get_abstract_mesh().manual_axes),
          set(mesh.axis_names),
      )
      return call_kernel(*args, **kwargs)

    expected = run(grid, *args)
    sharding = jax.sharding.NamedSharding(
        mesh, jax.sharding.PartitionSpec('batch')
    )
    with mock.patch.object(semi_lagrangian_pallas, '_call_kernel', check_axes):
      actual = run(
          dataclasses.replace(grid, spmd_mesh=mesh),
          *jax.device_put(args, sharding),
          spmd_axis_name=spmd_axis_name,
      )
    self._assert_close(actual, expected)

  @parameterized.parameters(
      dict(z=2, x=2, y=2, order='cubic', limited=True),
      # Shards share the polar rows.
      dict(z=1, x=1, y=4, order='cubic', limited=True),
      # Fewer rows per shard than the halo has.
      dict(z=1, x=1, y=8),
      # Fewer levels per shard than the halo has.
      dict(z=4, x=1, y=1, levels=12),
  )
  def test_values(self, z, x, y, levels=16, order='linear', limited=False):
    grid = _grid(32, 16)
    fields, queries, _ = _setup(
        grid, levels, 1, cells=2.5
    )

    def run(grid):
      return _interpolate(
          fields,
          grid,
          *queries,
          levels=levels,
          order=order,
          limited=limited,
      )

    self._assert_close(run(_sharded(grid, z, x, y)), run(grid))

  @parameterized.parameters(
      # No mesh, but padding of both axes.
      dict(z=1, x=1, y=1, multiple=3),
      # The last shard has some padding, or nothing else.
      dict(z=1, x=1, y=2, multiple=9),
      dict(z=2, x=1, y=3, multiple=8),
      # Only longitudes have padding.
      dict(z=1, x=1, y=4, multiple=4, longitudes=42),
      dict(z=1, x=2, y=2, multiple=3),
  )
  def test_padding(self, z, x, y, multiple, longitudes=32):
    grid = _grid(longitudes, 16)
    padded = _sharded(grid, z, x, y, multiple)
    if z * x * y == 1:
      padded = dataclasses.replace(padded, spmd_mesh=None)
    padding = padded.nodal_padding
    self.assertGreater(max(padding), 0)
    fields, queries, _ = _setup(
        grid, 16, 1, cells=2.5
    )
    weights = np.random.default_rng(2).standard_normal(fields.shape)

    @functools.partial(jax.jit, static_argnums=0)
    def run(padding, fields, *queries):
      def pad(x):
        return semi_lagrangian_pallas._pad_nodes(x, *padding)

      def function(fields, *queries):
        out = _interpolate(
            pad(fields),
            padded if any(padding) else grid,
            *(pad(q) for q in queries),
            levels=16,
            limited=True,
        )
        return out[..., :longitudes, :16]

      values, vjp = jax.vjp(function, fields, *queries)
      return values, vjp(jnp.asarray(weights, fields.dtype))

    self._assert_close(
        run(padding, fields, *queries),
        run((0, 0), fields, *queries),
        rtol=5e-5,
    )

  def test_shared_polar_rows(self):
    grid = _sharded(_grid(32, 16), 1, 1, 4)
    shared = _values_and_gradients(grid, 16)
    with mock.patch.object(semi_lagrangian_pallas, '_SHARED_POLAR_ROWS', 0):
      with mock.patch.object(
          semi_lagrangian_pallas, '_interpolate_sharing_poles'
      ) as sharing:
        expected = _values_and_gradients(grid, 16)
    sharing.assert_not_called()
    self._assert_close(shared, expected, rtol=5e-5)

  @parameterized.parameters((16, True), (24, False))
  def test_shares_polar_rows_of_one_slab(self, levels, expected):
    grid = _sharded(_grid(32, 16), 1, 1, 4)
    fields, queries, _ = _setup(
        grid, levels, 1, cells=1.5
    )
    share = semi_lagrangian_pallas._interpolate_sharing_poles
    with mock.patch.object(semi_lagrangian_pallas, '_MAX_SLAB_LEVELS', 16):
      with mock.patch.object(
          semi_lagrangian_pallas, '_interpolate_sharing_poles', wraps=share
      ) as sharing:
        jax.eval_shape(
            functools.partial(_interpolate, grid=grid, levels=levels),
            fields,
            **dict(zip(('lon', 'sin_lat', 'sigma'), queries)),
        )
    self.assertEqual(sharing.called, expected)

  def test_limits_ignore_padding(self):
    grid = spherical_harmonic.Grid.TL159(
        spherical_harmonics_impl=spherical_harmonic.FastSphericalHarmonics
    )
    mesh = _sharded(grid, 1, 1, 8).spmd_mesh
    padded = dataclasses.replace(grid, spmd_mesh=mesh)
    self.assertGreater(padded.nodal_shape[-1], grid.nodal_shape[-1])
    vertical = sigma_coordinates.SigmaCoordinates.equidistant(8)
    specs = primitive_equations.PrimitiveEquationsSpecs.from_si()
    limits = [
        semi_lagrangian_limits.limits_for_speeds(
            primitive_equations.SemiLagrangianPrimitiveEquations(
                np.full(8, 288.0),
                np.zeros(g.modal_shape),
                coordinate_systems.CoordinateSystem(g, vertical),
                specs,
            ),
            specs.nondimensionalize(1 * scales.units.hour),
        )
        for g in (grid, padded)
    ]
    self.assertGreater(limits[0]['max_lat_shift'], 1)
    self.assertEqual(*limits)

  @parameterized.parameters(
      dict(z=2, x=2, y=2, levels=1), dict(z=2, x=1, y=4, levels=4)
  )
  def test_two_dimensional(self, z, x, y, levels):
    grid = _grid(32, 16)
    fields, (lon, sin_lat, _), _ = _setup(
        grid, 8, 1, cells=2.5
    )
    inputs = (fields[:, :levels], lon[:levels], sin_lat[:levels])
    weights = np.random.default_rng(2).standard_normal(inputs[0].shape)
    weights = jnp.asarray(weights, jnp.float32)

    def run(grid):
      @jax.jit
      def values_and_gradients(fields, *queries):
        values, vjp = jax.vjp(
            lambda f, *q: semi_lagrangian_pallas.interpolate_2d(
                f, grid, *q, order='cubic', limiter=None, max_lat_shift=2
            ),
            fields,
            *queries,
        )
        return values, vjp(weights)

      return values_and_gradients(*inputs)

    self._assert_close(run(_sharded(grid, z, x, y)), run(grid))

  @parameterized.parameters(
      dict(z=1, y=2, levels=9),
      # Fewer levels than a register has.
      dict(z=1, y=1, levels=5),
      dict(z=1, y=4, levels=5),
      dict(z=2, y=2, levels=16),
      # Fewer levels per shard than the halo has.
      dict(z=4, y=1, levels=12),
  )
  def test_midpoint_winds(self, z, y, levels):
    grid = _grid(32, 16)
    fields, queries, _ = _setup(
        grid, levels, 3, cells=1.5
    )
    sigma_dot = jnp.concatenate([fields[0], fields[1, :1]]) / 30

    def run(grid):
      def function(*args):
        return semi_lagrangian._interpolate_3d_wind_and_sigma_dot(
            *args[:2],
            grid,
            *args[2:],
            *_nodes(levels),
            method='pallas',
            max_lat_shift=1,
            max_vertical_shift=1,
        )

      @jax.jit
      def values_and_gradients(*args):
        values, vjp = jax.vjp(function, *args)
        return values, vjp(values)

      return values_and_gradients(fields, sigma_dot, *queries)

    self._assert_close(run(_sharded(grid, z, 1, y)), run(grid), rtol=5e-5)


if __name__ == '__main__':
  absltest.main()
