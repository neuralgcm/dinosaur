# Copyright 2023 Google LLC

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     https://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for jax_numpy_utils."""
import math
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import chex

from dinosaur import jax_numpy_utils

import jax
import jax.numpy as jnp
import numpy as np


chex.set_n_cpu_devices(8)  # set at top level so it works in pytest


class ResolveDotPrecisionTest(parameterized.TestCase):

  @parameterized.parameters(
      ('tensorfloat32', jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X3),
      ('bfloat16_3x', jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X3),
      ('high', jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X3),
      ('bfloat16', jax.lax.DotAlgorithmPreset.BF16_BF16_F32),
      ('highest', 'highest'),
      ('float32', 'float32'),
      (('bfloat16', 'highest'), ('bfloat16', 'highest')),
  )
  def test_legacy_alias_normalization(self, precision, expected):
    x = np.zeros((2, 2), np.float32)
    with (
        mock.patch.object(jax, 'default_backend', return_value='gpu'),
        mock.patch.object(  # older GPUs always resolve to HIGHEST
            jax_numpy_utils,
            '_gpu_supports_bf16_dot_algorithms',
            return_value=True,
        ),
    ):
      resolved = jax_numpy_utils.resolve_dot_precision(precision, x, x)
    self.assertEqual(resolved, expected)

  @parameterized.parameters(
      ('tensorfloat32', jax.lax.Precision.HIGH),
      (jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X3, jax.lax.Precision.HIGH),
      (jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X6, jax.lax.Precision.HIGHEST),
      ('bfloat16', jax.lax.DotAlgorithmPreset.BF16_BF16_F32),
  )
  def test_no_multi_pass_algorithms_on_tpu(self, precision, expected):
    # XLA:TPU can drop them, see _TPU_PRECISIONS.
    x = np.zeros((2, 2), np.float32)
    with mock.patch.object(jax, 'default_backend', return_value='tpu'):
      resolved = jax_numpy_utils.resolve_dot_precision(precision, x, x)
    self.assertEqual(resolved, expected)

  def test_float64_resolves_to_highest(self):
    x = np.zeros((2, 2), np.float64)
    with jax.enable_x64(True):  # otherwise it becomes float32
      resolved = jax_numpy_utils.resolve_dot_precision(None, x, x)
    self.assertEqual(resolved, jax.lax.Precision.HIGHEST)


class EinsumTest(parameterized.TestCase):
  """XLA:GPU is only accurate with bfloat16 algorithms in matrix products."""

  def setUp(self):
    super().setUp()
    if (
        jax.default_backend() == 'gpu'
        and not jax_numpy_utils._gpu_supports_bf16_dot_algorithms()
    ):
      self.skipTest('this GPU does not support bfloat16 algorithms')
    for target, name, value in [
        (jax, 'default_backend', 'gpu'),
        (jax_numpy_utils, '_gpu_supports_bf16_dot_algorithms', True),
    ]:
      patch = mock.patch.object(target, name, return_value=value)
      patch.start()
      self.addCleanup(patch.stop)

  def check_dots(self, f, *arrays, expected_dots):
    """Checks that all bfloat16 dots of `f` are matrix products."""
    count = 0
    for eqn in jax.make_jaxpr(f)(*arrays).eqns:
      if eqn.primitive.name != 'dot_general':
        continue
      if eqn.params['precision'] != jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X6:
        self.assertEmpty(sum(eqn.params['dimension_numbers'][0], ()))
        continue
      count += 1
      contracting_dims, batch_dims = eqn.params['dimension_numbers']
      for operand, contracting, batch in zip(
          eqn.invars, contracting_dims, batch_dims, strict=True
      ):
        shape = operand.aval.shape
        free = set(range(len(shape))) - {*contracting, *batch}
        self.assertGreater(np.prod([shape[i] for i in contracting]), 1)
        self.assertGreater(np.prod([shape[i] for i in free]), 1)
    self.assertEqual(count, expected_dots)

  @parameterized.parameters(
      ('mjl,...ml->...mj', (3, 4, 5), (1, 3, 5)),
      ('mjl,...ml->...mj', (3, 4, 5), (3, 5)),
      ('mjl,...ml->...mj', (3, 4, 5), (2, 3, 5)),
      ('h,hml->ml', (5,), (5, 3, 4)),
      ('lgh,...hml->...gml', (4, 1, 5), (5, 3, 4)),
      ('lgh,...hml->...gml', (4, 5, 1), (1, 3, 4)),
      ('lgh,...hml->...gml', (4, 1, 1), (1, 1, 4)),
      ('y,...xy->...', (5,), (3, 4, 5)),
      ('y,...xy->...', (5,), (4, 5)),
      ('ab,b->a', (3, 5), (5,)),
      ('ab,b->a', (3, 5), (1,)),
      ('ab,cd,...bd->...ac', (3, 4), (2, 5), (4, 5), 2),
      ('ia,ib,...ab->...i', (3, 4), (3, 5), (2, 4, 5), 2),
      ('hml,h->hml', (3, 4, 5), (3,), 0),
      ('a,b->ab', (3,), (4,), 0),
      (',b->b', (), (4,), 0),
      ('hml->ml', (3, 4, 5), 0),
  )
  def test_precise_einsum(self, subscripts, *shapes):
    expected_dots = 1
    if isinstance(shapes[-1], int):
      *shapes, expected_dots = shapes
    rng = np.random.default_rng(0)
    arrays = [np.float32(rng.normal(size=shape)) for shape in shapes]
    f = lambda *xs: jax_numpy_utils.precise_einsum(subscripts, *xs)
    self.check_dots(f, *arrays, expected_dots=expected_dots)
    expected = np.einsum(subscripts, *arrays)
    np.testing.assert_allclose(f(*arrays), expected, rtol=1e-5, atol=1e-6)

  def test_interleaved_einsum(self):
    x, d = np.ones((3, 4, 5), np.float32), np.arange(4, dtype=np.float32)
    f = lambda x, d: jax_numpy_utils.precise_einsum(
        x, [0, 1, 2], d, [1], [0, 1, 2]
    )
    self.check_dots(f, x, d, expected_dots=0)
    np.testing.assert_allclose(f(x, d), x * d[:, np.newaxis])

  def test_python_scalar(self):
    x = jnp.arange(4.0)
    actual = jax_numpy_utils.precise_einsum(',b->b', 2.0, x)
    np.testing.assert_allclose(actual, 2 * x)

  @parameterized.parameters(
      ((3, 5), (5,)),
      ((5,), (5,)),
      ((5,), (5, 3)),
      ((1, 5), (5, 3)),
      ((3, 4, 5), (2, 5, 3)),
      ((), (3,)),
  )
  def test_precise_dot(self, a_shape, b_shape):
    rng = np.random.default_rng(0)
    a = jnp.asarray(rng.normal(size=a_shape), jnp.float32)
    b = jnp.asarray(rng.normal(size=b_shape), jnp.float32)
    f = jax_numpy_utils.precise_dot
    self.check_dots(f, a, b, expected_dots=int(bool(a_shape)))
    np.testing.assert_allclose(f(a, b), np.dot(a, b), rtol=1e-5, atol=1e-6)

  def test_gradient(self):
    p = np.random.default_rng(0).normal(size=(3, 4, 5)).astype(np.float32)
    x = jnp.ones((3, 5), jnp.float32)
    f = lambda x: jax_numpy_utils.precise_einsum('mjl,ml->mj', p, x).sum()
    self.check_dots(jax.grad(f), x, expected_dots=2)
    np.testing.assert_allclose(jax.grad(f)(x), p.sum(axis=1), rtol=1e-5)


class CumsumTest(parameterized.TestCase):

  @parameterized.parameters({'axis': 0}, {'axis': 1}, {'axis': -1})
  def test_cumsum(self, axis):
    x = np.random.RandomState(0).randn(3, 4)
    expected = np.cumsum(x, axis=axis)
    actual = jax_numpy_utils.cumsum(x, axis=axis, method='dot')
    np.testing.assert_allclose(actual, expected, atol=1e-6)

  @parameterized.parameters({'axis': 0}, {'axis': 1}, {'axis': -1})
  def test_reverse_cumsum_consistency(self, axis):
    x = np.random.RandomState(0).randn(3, 4)
    expected = jax_numpy_utils.reverse_cumsum(x, axis=axis, method='jax')
    actual = jax_numpy_utils.reverse_cumsum(x, axis=axis, method='dot')
    np.testing.assert_allclose(actual, expected, atol=1e-6)

  @parameterized.parameters(0, 1, 2)
  def test_cumsum_keeps_data_in_float32(self, axis):
    x = jnp.ones((3, 4, 5), jnp.float32)
    cumsum = lambda x: jax_numpy_utils.cumsum(x, axis=axis, method='dot')
    gradient = lambda x: jax.linear_transpose(cumsum, x)(x)
    for name, fn in [('value', cumsum), ('gradient', gradient)]:
      with self.subTest(name):
        with mock.patch.object(jax, 'default_backend', return_value='tpu'):
          jaxpr = jax.make_jaxpr(fn)(x)
        (dot,) = [e for e in jaxpr.eqns if e.primitive.name == 'dot_general']
        dtypes = {v.aval.ndim: v.aval.dtype for v in dot.invars}
        self.assertEqual(dtypes, {2: jnp.bfloat16, 3: jnp.float32})
        self.assertEqual(
            dot.params['precision'], (jax.lax.Precision.HIGHEST,) * 2
        )

  def test_shmap(self):
    x = np.random.RandomState(0).randn(16)
    sharding = jax.sharding.NamedSharding(
        jax.sharding.Mesh(jax.devices(), axis_names=['z']),
        jax.sharding.PartitionSpec('z'),
    )
    y = jax.device_put(x, sharding)

    expected = jax_numpy_utils.cumsum(x, axis=0)
    actual = jax_numpy_utils.cumsum(y, axis=0, sharding=sharding)
    np.testing.assert_allclose(actual, expected, atol=1e-6)

    expected = jax_numpy_utils.reverse_cumsum(x, axis=0)
    actual = jax_numpy_utils.reverse_cumsum(y, axis=0, sharding=sharding)
    np.testing.assert_allclose(actual, expected, atol=1e-6)

  @parameterized.parameters({'axis': 0}, {'axis': 1}, {'axis': -1})
  def test_shmap_2d(self, axis):
    x = np.random.RandomState(0).randn(16, 3)
    sharding = jax.sharding.NamedSharding(
        jax.sharding.Mesh(jax.devices(), axis_names=['z']),
        jax.sharding.PartitionSpec('z', None),
    )
    y = jax.device_put(x, sharding)

    expected = jax_numpy_utils.cumsum(x, axis=axis)
    actual = jax_numpy_utils.cumsum(y, axis=axis, sharding=sharding)
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)

    expected = jax_numpy_utils.reverse_cumsum(x, axis=axis)
    actual = jax_numpy_utils.reverse_cumsum(y, axis=axis, sharding=sharding)
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)


class ShiftTest(parameterized.TestCase):

  @parameterized.parameters(
      {
          'inputs': np.array([1, 2, 3]),
          'offset': 0,
          'expected': np.array([1, 2, 3]),
      },
      {
          'inputs': np.array([1, 2, 3]),
          'offset': +1,
          'expected': np.array([0, 1, 2]),
      },
      {
          'inputs': np.array([1, 2, 3]),
          'offset': -1,
          'expected': np.array([2, 3, 0]),
      },
      {
          'inputs': np.array([1, 2, 3]),
          'offset': +5,
          'expected': np.array([0, 0, 0]),
      },
      {
          'inputs': np.array([1, 2, 3]),
          'offset': -5,
          'expected': np.array([0, 0, 0]),
      },
      {
          'inputs': np.ones((2, 3)),
          'offset': +1,
          'axis': 0,
          'expected': np.stack([np.zeros(3), np.ones(3)]),
      },
      {
          'inputs': np.ones((2, 3)),
          'offset': -1,
          'axis': -2,
          'expected': np.stack([np.ones(3), np.zeros(3)]),
      },
      {
          'inputs': np.ones((2, 3), int),
          'offset': +1,
          'axis': 1,
          'expected': np.array([[0, 1, 1], [0, 1, 1]]),
      },
  )
  def test_shift(self, inputs, offset, expected, axis=0):
    actual = jax_numpy_utils.shift(inputs, offset, axis)
    np.testing.assert_array_equal(expected, actual)


P = jax.sharding.PartitionSpec


_EINSUM_CASES = [
    {
        'subscripts': 'ij,jk->ik',
        'lhs_shape': (2, 2),
        'rhs_shape': (2, 2),
        'axis_names': ['x', 'y'],
        'mesh_shape': (2, 2),
        'rhs_spec': P('x', 'y'),
        'out_spec': P('x', 'y'),
    },
    {
        'subscripts': 'ij,jk->ik',
        'lhs_shape': (4, 4),
        'rhs_shape': (4, 3),
        'axis_names': ['x', 'y'],
        'mesh_shape': (4, 1),
        'rhs_spec': P('x', 'y'),
        'out_spec': P('x', 'y'),
    },
    {
        'subscripts': 'ij,jk->ik',
        'lhs_shape': (3, 3),
        'rhs_shape': (3, 4),
        'axis_names': ['x', 'y'],
        'mesh_shape': (1, 4),
        'rhs_spec': P('x', 'y'),
        'out_spec': P('x', 'y'),
    },
    {
        # inverse Legendre
        'subscripts': 'mjl,zsml->zsmj',
        'lhs_shape': (2, 2, 2),
        'rhs_shape': (3, 2, 2, 2),
        'axis_names': ['z', 'x', 'y'],
        'mesh_shape': (1, 2, 2),
        'rhs_spec': P('z', None, 'x', 'y'),
        'out_spec': P('z', None, 'x', 'y'),
    },
    {
        # inverse Fourier
        'subscripts': 'ism,zsmj->zij',
        'lhs_shape': (2, 2, 2),
        'rhs_shape': (3, 2, 2, 2),
        'axis_names': ['z', 'x', 'y'],
        'mesh_shape': (1, 2, 2),
        'rhs_spec': P('z', None, 'x', 'y'),
        'out_spec': P('z', 'x', 'y'),
    },
    {
        # forward Fourier
        'subscripts': 'ism,zij->zsmj',
        'lhs_shape': (4, 2, 4),
        'rhs_shape': (3, 4, 2),
        'axis_names': ['z', 'x', 'y'],
        'mesh_shape': (1, 4, 2),
        'rhs_spec': P('z', 'x', 'y'),
        'out_spec': P('z', None, 'x', 'y'),
    },
    {
        # forward Legendre
        'subscripts': 'mjl,zsmj->zsml',
        'lhs_shape': (2, 2, 2),
        'rhs_shape': (4, 2, 2, 2),
        'axis_names': ['z', 'x', 'y'],
        'mesh_shape': (2, 2, 2),
        'rhs_spec': P('z', None, 'x', 'y'),
        'out_spec': P('z', None, 'x', 'y'),
    },
    {
        # vertical matvec
        'subscripts': 'gh,hml->gml',
        'lhs_shape': (8, 8),
        'rhs_shape': (8, 1, 1),
        'axis_names': ['z', 'x', 'y'],
        'mesh_shape': (8, 1, 1),
        'rhs_spec': P('z', 'x', 'y'),
        'out_spec': P('z', 'x', 'y'),
    },
    {
        # vertical matvec per wavenumber
        'subscripts': 'lgh,hml->gml',
        'lhs_shape': (2, 4, 4),
        'rhs_shape': (4, 2, 2),
        'axis_names': ['z', 'x', 'y'],
        'mesh_shape': (4, 1, 2),
        'rhs_spec': P('z', 'x', 'y'),
        'out_spec': P('z', 'x', 'y'),
    },
]
_GATHER_CASES = [dict(case, gather_inputs=True) for case in _EINSUM_CASES]
_SCATTER_CASES = [dict(case, gather_inputs=False) for case in _EINSUM_CASES]
_FLEX_CASES = [dict(case, gather_inputs=None) for case in _EINSUM_CASES]


class ShardedEinsum(parameterized.TestCase):

  @parameterized.parameters(*_GATHER_CASES, *_SCATTER_CASES, *_FLEX_CASES)
  def test_sharded_einsum(
      self, subscripts, lhs_shape, rhs_shape, axis_names, mesh_shape, **kwargs
  ):
    mesh_size = math.prod(mesh_shape)
    if len(jax.devices()) < mesh_size:
      self.skipTest(f'needs {mesh_size} devices')
    devices = np.array(jax.devices()[:mesh_size]).reshape(mesh_shape)
    mesh = jax.sharding.Mesh(devices, axis_names)
    lhs = 1.0 * np.arange(math.prod(lhs_shape)).reshape(lhs_shape)
    rhs = 2.0 * np.arange(math.prod(rhs_shape)).reshape(rhs_shape)
    expected = np.einsum(subscripts, lhs, rhs)
    actual = jax_numpy_utils.sharded_einsum(
        subscripts, lhs, rhs, mesh=mesh, **kwargs
    )
    np.testing.assert_allclose(actual, expected, atol=1e-6)


if __name__ == '__main__':
  jax.config.update('jax_traceback_filtering', 'off')
  absltest.main()
