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

"""Tests of the Pallas interpolation kernel.

Off TPU the kernel runs in the Pallas interpreter. Since that takes seconds to
compile for every distinct kernel, some cases only run on TPU.
"""

import functools
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from dinosaur import coordinate_systems
from dinosaur import hybrid_coordinates
from dinosaur import lagrange_interpolation
from dinosaur import primitive_equations
from dinosaur import primitive_equations_states
from dinosaur import scales
from dinosaur import semi_lagrangian
from dinosaur import semi_lagrangian_gather
from dinosaur import spherical_harmonic
from dinosaur import time_integration
from dinosaur import units
from dinosaur import xarray_utils
import jax
import jax.numpy as jnp
import numpy as np

try:
  from dinosaur import semi_lagrangian_pallas  # pylint: disable=g-import-not-at-top
except ImportError as e:  # JAX is too old.
  raise absltest.unittest.SkipTest(str(e))

# Tolerance relative to the standard deviation of the (white noise) fields. A
# float32 longitude is only accurate to about 1e-5 of a grid cell, over which
# such a field changes by a few standard deviations.
_TOLERANCE = 1e-4

_TINY = dict(longitude_wavenumbers=11, total_wavenumbers=12)


def _grid(longitude_nodes, latitude_nodes):
  return spherical_harmonic.Grid(
      longitude_nodes=longitude_nodes, latitude_nodes=latitude_nodes, **_TINY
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


def set_up_kernel(test):
  """Makes `test` run the kernel, off TPU in the Pallas interpreter."""
  test.enter_context(
      mock.patch.object(semi_lagrangian_pallas, '_INTERPRET', True)
  )
  # Other test modules enable float64 for the whole process when imported.
  test.enter_context(jax.enable_x64(False))


class SemiLagrangianPallasTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    set_up_kernel(self)

  @parameterized.parameters(
      # Partly filled registers, padded levels.
      dict(vertical_order='linear', n_lon=96, levels=11, shift=1),
      # Fewer levels than a register has.
      dict(levels=4, shift=1),
      # Several longitudes per lane and levels per sublane.
      dict(n_lon=320, levels=16, n_lat=16),
      # Displacements beyond the window are clamped.
      dict(order='linear', vertical_order='linear', cells=12),
      dict(tpu_only=True, n_lon=128),
      dict(tpu_only=True, n_lon=128, shift=1),
      dict(tpu_only=True, n_lon=128, cells=4),
      dict(tpu_only=True, n_lon=96, levels=11),
      dict(tpu_only=True, n_lon=256, levels=16, shift=1),
      dict(tpu_only=True, n_lon=320),
      dict(tpu_only=True, n_lon=128, shift=6, levels=60),
      dict(tpu_only=True, order='linear', vertical_order='linear', n_lon=128),
  )
  def test_matches_gather(
      self,
      order='cubic',
      vertical_order='cubic',
      shift=2,
      n_lon=64,
      n_lat=32,
      levels=8,
      cells=1.0,
      tpu_only=False,
  ):
    if tpu_only and jax.default_backend() != 'tpu':
      self.skipTest('compiles slowly for the interpreter')
    grid = _grid(n_lon, n_lat)
    fields, queries, nodes = _setup(grid, levels, 2, cells=cells)

    def interpolate(fields, grid, queries, method='gather'):
      return semi_lagrangian.interpolate_3d(
          fields,
          grid,
          *queries,
          nodes,
          order=order,
          vertical_order=vertical_order,
          method=method,
          max_lat_shift=shift,
          max_vertical_shift=shift,
      )

    expected = interpolate(fields, grid, queries)
    actual = interpolate(fields, grid, queries, 'pallas')
    np.testing.assert_allclose(actual, expected, atol=30 * _TOLERANCE)

  def test_divide_column(self):
    for num_p in range(1, 70):
      column = jnp.arange(512 * num_p, dtype=jnp.int32)
      actual = semi_lagrangian_pallas._divide_column(column, num_p)
      np.testing.assert_array_equal(actual, np.arange(512 * num_p) // num_p)

  @parameterized.parameters(3, 4, 7, 8, 10, 21, 250)
  def test_ring_row(self, window_rows):
    layout = mock.Mock(ring_rows=window_rows)
    steps = np.arange(semi_lagrangian_pallas._MAX_STEPS, dtype=np.int32)
    actual = semi_lagrangian_pallas._KernelLayout.ring_row(layout, steps)
    np.testing.assert_array_equal(actual, steps % window_rows)

  @parameterized.parameters(
      # All fields take a single call each way if there is enough memory.
      dict(levels=32, shift=6, mib=102, calls=[(1, 8), (1, 8)]),
      dict(levels=64, shift=13, mib=102, calls=[(1, 8), (1, 3)]),
      # Fewer longitudes in the ring can save calls.
      dict(levels=64, shift=13, mib=51, calls=[(1, 3), (3, 3)]),
  )
  def test_layout(self, levels, shift, mib, calls):
    module = semi_lagrangian_pallas
    grid = _grid(384, 192)
    source = module._Source(
        values=jax.ShapeDtypeStruct((7, levels, 192, 384), jnp.float32),
        nodes=np.arange(levels),
        order='cubic',
        limited_start=4,
    )
    with mock.patch.object(module, '_SCRATCH_BYTES', mib * 2**20):
      args = grid, 'cubic', 2, shift
      self.assertLen(module._slabs([source], levels, *args), 1)
      layout = module._kernel_layout([source], levels, *args, num_rows=1)
      actual = []
      for adjoint in (False, True):
        fitted = module._fit_ring(layout, adjoint)
        num_calls = len(module._channel_chunks(fitted, adjoint))
        actual.append((num_calls, fitted.ring_shift))
    self.assertEqual(actual, calls)

  @parameterized.parameters(np.nan, np.inf)
  def test_longitude_that_is_not_finite(self, value):
    grid = _grid(64, 32)
    fields, (lon, *others), nodes = _setup(grid, 8, 1)

    @jax.jit
    def interpolate(lon):
      return semi_lagrangian.interpolate_3d(
          fields,
          grid,
          lon,
          *others,
          nodes,
          order='cubic',
          method='pallas',
          max_lat_shift=2,
          max_vertical_shift=2,
      )

    # Only this one output is affected.
    point = (3, 5, 16)
    expected = interpolate(lon).at[(0, *point)].set(np.nan)
    actual = interpolate(lon.at[point].set(value))
    np.testing.assert_array_equal(actual, expected)

  @parameterized.parameters(dict(), dict(tpu_only=True, shift=6))
  def test_primitive_equations_step(self, shift=2, tpu_only=False):
    if tpu_only and jax.default_backend() != 'tpu':
      self.skipTest('compiles slowly for the interpreter')
    layers = 8
    physics_specs = units.SimUnits.from_si()
    coords = coordinate_systems.CoordinateSystem(
        spherical_harmonic.Grid.T21(),
        hybrid_coordinates.HybridCoordinates.analytic_levels(layers),
    )
    state_fn, features = primitive_equations_states.steady_state_jw(
        coords, physics_specs
    )
    state = state_fn()
    state += primitive_equations_states.baroclinic_perturbation_jw(
        coords, physics_specs
    )
    # Without noise, corners tie in the limiter, and methods may pick different
    # ones for the gradient.
    noise = np.random.default_rng(0).standard_normal(coords.nodal_shape)
    noise = coords.horizontal.to_modal(jnp.asarray(noise, jnp.float32))
    state.tracers = {'q': 1e-3 * (state.temperature_variation + 0.01 * noise)}
    state = jax.tree.map(lambda x: jnp.asarray(x, jnp.float32), state)
    dt = float(physics_specs.nondimensionalize(1 * scales.units.hour))

    def step_and_gradient(method):
      equation = primitive_equations.SemiLagrangianPrimitiveEquationsHybrid(
          features[xarray_utils.REF_TEMP_KEY],
          primitive_equations.truncated_modal_orography(
              features[xarray_utils.OROGRAPHY], coords
          ),
          coords,
          physics_specs,
          interpolation_method=method,
          max_lat_shift=shift,
          max_vertical_shift=shift,
          monotone_tracers=True,
      )
      step = time_integration.semi_lagrangian_crank_nicolson_rk2(equation, dt)

      @jax.jit
      def function(state):
        out, vjp = jax.vjp(step, state)
        return out, vjp(out)[0]

      return function(state)

    expected = step_and_gradient('gather')
    actual = step_and_gradient('pallas')
    for a, b, tolerance in zip(actual, expected, (3e-4, 2e-2)):
      # The winds, whose divergence is small, set the scale of both.
      winds = jnp.abs(b.vorticity).max()
      scale = jax.tree.map(lambda x: jnp.abs(x).max(), b)
      scale = scale.replace(divergence=winds)
      jax.tree.map(
          lambda x, y, z: np.testing.assert_allclose(x, y, atol=tolerance * z),  # pylint: disable=cell-var-from-loop
          a,
          b,
          scale,
      )

  @parameterized.named_parameters(
      # Many queries are clamped in latitude and height.
      dict(testcase_name='clamped', n_lon=64, cells=4),
      dict(testcase_name='limiter', limiter='quasi_monotone', trilinear=True),
      # The ring has 10 rows.
      dict(testcase_name='wide_window', shift=3),
      # The adjoint takes a call for each channel.
      dict(testcase_name='little_memory', scratch_kib=3050, num_calls=2),
      # Fewer longitudes can take the fast path, too.
      dict(
          testcase_name='less_memory',
          limiter='quasi_monotone',
          scratch_kib=2150,
          num_calls=2,
          ring_shift=1,
      ),
      # The slabs share the kernel, which JAX traces only once.
      dict(testcase_name='slabs_of_levels', levels=20, shift=1),
  )
  def test_values_and_gradients(
      self,
      limiter=None,
      trilinear=False,
      n_lon=32,
      levels=8,
      cells=1.0,
      shift=2,
      scratch_kib=2**14,
      num_calls=1,
      ring_shift=8,
  ):
    grid = _grid(n_lon, n_lon // 2)
    fields, queries, nodes = _setup(grid, levels, 2, cells=cells)
    reference = None if limiter is None else 100 * nodes**2

    def interpolate(fields, grid, queries, method='gather'):
      return semi_lagrangian._interpolate_3d_mixed(
          fields,
          grid,
          *queries,
          nodes,
          order='cubic',
          vertical_order='cubic',
          limiter=limiter,
          limited_channel_start=1,
          trilinear_channel_start=1 if trilinear else 2,
          limiter_bound_reference=reference,
          method=method,
          max_lat_shift=shift,
          max_vertical_shift=shift,
      )

    call_kernel = semi_lagrangian_pallas._call_kernel
    calls = []  # For each call, whether it is the adjoint, and its ring.

    def record(inputs, layout, interpret, out_ct=None, tangents=None):
      calls.append((out_ct is not None, layout.ring_shift))
      return call_kernel(inputs, layout, interpret, out_ct, tangents)

    jax.clear_caches()
    module = semi_lagrangian_pallas
    with (
        mock.patch.object(module, '_SCRATCH_BYTES', scratch_kib * 1024),
        mock.patch.object(module, '_MAX_SLAB_LEVELS', 16),
        mock.patch.object(module, '_call_kernel', record),
    ):
      self._check_values_and_gradients(
          lambda x: interpolate(x[0], grid, x[1:]),
          lambda x: interpolate(x[0], grid, x[1:], 'pallas'),
          (fields, *queries),
      )
    jax.clear_caches()
    if not trilinear:
      self.assertEqual(calls.count((True, ring_shift)), num_calls)

  def test_batched_gradients(self):
    grid = _grid(32, 16)
    setups = [_setup(grid, 8, 1, cells=1.0, seed=seed) for seed in range(4)]
    nodes = setups[0][-1]
    inputs = [(fields, *queries) for fields, queries, _ in setups]
    stacked = jax.tree.map(lambda *xs: jnp.stack(xs), *inputs)
    stacked = jax.tree.map(lambda x: x.reshape((2, 2) + x.shape[1:]), stacked)

    def interpolate(fields, *queries):
      return semi_lagrangian.interpolate_3d(
          fields,
          grid,
          *queries,
          nodes,
          order='linear',
          limiter='quasi_monotone',
          method='pallas',
          max_lat_shift=1,
          max_vertical_shift=1,
      )

    def loss(inputs, function):
      return jnp.square(function(*inputs)).sum()

    @jax.jit
    def batched_gradient(inputs):
      # One batch axis outside of the gradient, and one inside.
      return jax.vmap(jax.grad(loss), (0, None))(inputs, jax.vmap(interpolate))

    actual = jax.tree.map(
        lambda x: x.reshape((4,) + x.shape[2:]), batched_gradient(stacked)
    )
    gradient = jax.jit(functools.partial(jax.grad(loss), function=interpolate))
    expected = jax.tree.map(
        lambda *xs: jnp.stack(xs), *[gradient(x) for x in inputs]
    )
    jax.tree.map(
        functools.partial(np.testing.assert_allclose, rtol=1e-6),
        actual,
        expected,
    )

  @parameterized.named_parameters(
      dict(testcase_name='one_level', levels=1, limiter='quasi_monotone'),
      dict(testcase_name='levels', levels=3, order='linear', shift=1),
      dict(testcase_name='clamped', levels=1, n_lon=64, cells=4),
  )
  def test_two_dimensional(
      self,
      levels,
      order='cubic',
      limiter=None,
      n_lon=32,
      cells=1.5,
      shift=2,
  ):
    grid = _grid(n_lon, n_lon // 2)
    fields, (lon, sin_lat, _), _ = _setup(grid, 8, 2, cells=cells)
    inputs = (fields[:, :levels], lon[:levels], sin_lat[:levels])

    def interpolate(fields, grid, queries, method='gather'):
      return semi_lagrangian._interpolate_2d_multi(
          fields,
          grid,
          *queries,
          order=order,
          limiter=limiter,
          method=method,
          max_lat_shift=shift,
      )

    def pallas(inputs):
      if levels == 1:  # Without an axis of levels.
        fields, *queries = inputs
        queries = [x[0] for x in queries]
        return interpolate(fields[:, 0], grid, queries, 'pallas')[:, None]
      return interpolate(inputs[0], grid, inputs[1:], 'pallas')

    self._check_values_and_gradients(
        lambda x: interpolate(x[0], grid, x[1:]),
        pallas,
        inputs,
    )

  @parameterized.parameters(
      dict(mode='forward'),
      dict(mode='reverse'),
      dict(mode='forward', limiter=None, tpu_only=True),
      dict(mode='reverse', limiter=None, tpu_only=True),
  )
  def test_second_derivatives(
      self, mode, limiter='quasi_monotone', tpu_only=False
  ):
    if tpu_only and jax.default_backend() != 'tpu':
      self.skipTest('compiles slowly for the interpreter')
    grid = _grid(32, 16)
    fields, queries, nodes = _setup(grid, 8, 1, cells=1.0)
    rng = np.random.default_rng(2)
    normal = lambda x: jnp.asarray(rng.standard_normal(x.shape), jnp.float32)
    inputs = (fields, *queries)
    # Tangents of comparable effect.
    first, second = [
        tuple(s * normal(x) for s, x in zip((30, 0.1, 0.05, 0.05), inputs))
        for _ in range(2)
    ]
    weights = normal(fields)

    def interpolate(fields, grid, queries, method):
      return semi_lagrangian.interpolate_3d(
          fields,
          grid,
          *queries,
          nodes,
          order='cubic',
          limiter=limiter,
          method=method,
          max_lat_shift=1,
          max_vertical_shift=1,
      )

    def second_derivative(function):
      if mode == 'forward':
        derivative = lambda *xs: jax.jvp(function, xs, first)[1]
      else:
        loss = lambda *xs: (weights * jnp.sin(function(*xs) / 300)).sum()
        derivative = jax.grad(loss, argnums=range(4))
      return jax.jvp(derivative, inputs, second)[1]

    def reference(fields, *queries):
      gather = functools.partial(interpolate, method='gather')
      return gather(fields, grid, queries)

    def pallas(fields, *queries):
      return interpolate(fields, grid, queries, 'pallas')

    actual = jax.jit(lambda: second_derivative(pallas))()
    expected = jax.jit(lambda: second_derivative(reference))()
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
      np.testing.assert_allclose(a, b, atol=1e-3 * np.std(b))

  @parameterized.parameters(
      dict(), dict(levels=9), dict(tpu_only=True, n_lon=128, levels=11)
  )
  def test_midpoint_winds(self, n_lon=32, levels=8, tpu_only=False):
    if tpu_only and jax.default_backend() != 'tpu':
      self.skipTest('compiles slowly for the interpreter')
    grid = _grid(n_lon, 32 if tpu_only else 16)
    fields, queries, _ = _setup(grid, levels, 3, cells=1.5)
    rng = np.random.default_rng(1)
    sigma_dot = rng.standard_normal((levels + 1,) + grid.nodal_shape)
    inputs = (fields, jnp.asarray(sigma_dot, jnp.float32), *queries)

    def interpolate(function, fields, grid, queries):
      return function(
          *fields,
          grid,
          *queries,
          *_nodes(levels),
          max_lat_shift=1,
          max_vertical_shift=1,
      )

    gather = functools.partial(
        interpolate,
        semi_lagrangian_gather.interpolate_3d_wind_and_sigma_dot,
    )
    pallas = functools.partial(
        interpolate, semi_lagrangian_pallas.interpolate_3d_wind_and_sigma_dot
    )
    self._check_values_and_gradients(
        lambda x: gather(x[:2], grid, x[2:]),
        lambda x: pallas(x[:2], grid, x[2:]),
        inputs,
        tolerances=(30 * _TOLERANCE, _TOLERANCE),
    )

  def _check_values_and_gradients(
      self, reference, function, inputs, tolerances=(30 * _TOLERANCE,) * 2
  ):
    """Compares values and `J v`, and `<J v, w>` to `<v, J^T w>`."""
    rng = np.random.default_rng(2)
    normal = lambda x: jnp.asarray(rng.standard_normal(x.shape), x.dtype)
    shapes = jax.eval_shape(reference, inputs)
    w = jax.tree.map(normal, shapes)

    @jax.jit
    def values_and_gradient(inputs):
      values, vjp = jax.vjp(function, inputs)
      return values, vjp(w)[0]

    # `inputs` is an argument because libtpu 0.0.50 fails to compile gathers from
    # constants in a loop for TPU v6e.
    @jax.jit
    def values_and_derivative(inputs, v):
      return jax.jvp(reference, (inputs,), (v,))

    @jax.jit
    def derivative(inputs, v):
      return jax.jvp(function, (inputs,), (v,))[1]

    def dot(xs, ys):
      products = jax.tree.map(lambda x, y: np.vdot(x, y), xs, ys)
      return sum(jax.tree.leaves(products))

    actual, gradient = values_and_gradient(inputs)
    for n, x in enumerate(inputs):
      v = [jnp.zeros_like(y) for y in inputs]
      v[n] = normal(x)
      expected, jv = values_and_derivative(inputs, tuple(v))
      scale = np.sqrt(dot(jv, jv) * dot(w, w))
      with self.subTest(f'input {n}'):
        np.testing.assert_allclose(
            dot(jv, w), dot(v[n], gradient[n]), atol=2e-5 * scale
        )
        actual_jv = derivative(inputs, tuple(v))
        error = jax.tree.map(jnp.subtract, actual_jv, jv)
        self.assertLess(dot(error, error), 1e-8 * dot(jv, jv))
    for a, b, tolerance in zip(
        *map(jax.tree.leaves, (actual, expected)), tolerances
    ):
      np.testing.assert_allclose(a, b, atol=tolerance)

  @parameterized.named_parameters(
      ('small_grid', 16, 8, 7, 2, 'grid is too small'),
      ('tall_window', 32, 60, 14, 30, 'on-chip memory'),
  )
  def test_unsupported_inputs(
      self, num_lat, levels, lat_shift, level_shift, message
  ):
    grid = _grid(2 * num_lat, num_lat)
    fields, queries, nodes = _setup(grid, levels, 1)
    interpolate = functools.partial(
        semi_lagrangian.interpolate_3d,
        fields,
        grid,
        *queries,
        nodes,
        max_lat_shift=lat_shift,
        max_vertical_shift=level_shift,
    )
    with mock.patch.object(semi_lagrangian_pallas, '_SCRATCH_BYTES', 2**24):
      with self.assertRaisesRegex(ValueError, message):
        interpolate(method='pallas')

  def test_needs_limits(self):
    grid = _grid(32, 16)
    fields, queries, nodes = _setup(grid, 8, 1)
    with self.assertRaisesRegex(ValueError, 'needs max_lat_shift'):
      semi_lagrangian.interpolate_3d(
          fields, grid, *queries, nodes, method='pallas', max_lat_shift=None
      )
    interpolator = semi_lagrangian.GridInterpolator(
        grid, method='pallas', max_lat_shift=None
    )
    with self.assertRaisesRegex(ValueError, 'needs max_lat_shift'):
      interpolator(fields[0], *queries[:2])

  def test_needs_a_query_for_each_point(self):
    grid = _grid(32, 16)
    fields, (lon, sin_lat, sigma), nodes = _setup(grid, 8, 1)
    with self.assertRaisesRegex(ValueError, 'every point and level'):
      semi_lagrangian.interpolate_3d(
          fields, grid, lon[:4], sin_lat[:4], sigma[:4], nodes, method='pallas'
      )


class SelectionTest(absltest.TestCase):

  def test_other_platforms(self):
    if jax.default_backend() == 'tpu':
      self.skipTest('needs another platform')
    grid = _grid(32, 16)
    fields, queries, nodes = _setup(grid, 8, 1)
    interpolate = functools.partial(
        semi_lagrangian.interpolate_3d, fields, grid, *queries, nodes
    )
    with self.assertRaisesRegex(ValueError, 'only runs on TPU'):
      interpolate(method='pallas')
    np.testing.assert_array_equal(interpolate(), interpolate(method='gather'))

  def test_default_on_tpu(self):
    grid = _grid(32, 16)
    fields, queries, nodes = _setup(grid, 8, 3)
    wind, sigma_dot = fields, jnp.concatenate([fields[0], fields[0, :1]])
    boundaries = _nodes(8)[1]
    limits = dict(max_lat_shift=1, max_vertical_shift=1)
    interpolator = functools.partial(
        semi_lagrangian.GridInterpolator, grid, max_lat_shift=1
    )
    functions = {
        'interpolate_3d': lambda method: semi_lagrangian.interpolate_3d(
            fields, grid, *queries, nodes, method=method, **limits
        ),
        'interpolate_2d': lambda method: interpolator(
            method=method
        )(fields[0], *queries[:2]),
        'interpolate_3d_wind_and_sigma_dot': lambda method: (
            semi_lagrangian._interpolate_3d_wind_and_sigma_dot(
                wind,
                sigma_dot,
                grid,
                *queries,
                nodes,
                boundaries,
                method=method,
                **limits,
            )
        ),
    }
    with mock.patch.object(
        lagrange_interpolation, 'targets_tpu', return_value=True
    ):
      for name, function in functions.items():
        with self.subTest(name):
          with mock.patch.object(semi_lagrangian_pallas, name) as kernel:
            kernel.side_effect = ValueError('unsupported')
            # There is no fallback.
            for method in (None, 'pallas'):
              with self.assertRaisesRegex(ValueError, 'unsupported'):
                function(method)
            function('gather')
            self.assertEqual(kernel.call_count, 2)


if __name__ == '__main__':
  absltest.main()
