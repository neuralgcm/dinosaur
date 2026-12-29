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

"""jax.numpy functions that could belong upstream."""
from __future__ import annotations

import functools
import math
import re

import jax
from jax import lax
from jax.experimental import shard_map
import jax.numpy as jnp
import numpy as np
import opt_einsum


# pylint: disable=logging-fstring-interpolation


# On GPU, 6-pass bfloat16 emulation is both faster (tensor cores) and more
# accurate (exact bf16 x bf16 products, i.e., compensated arithmetic) than
# plain float32 matrix multiplication. Measured on A100/H100: ~5x smaller
# error than float32 at ~0.8x the runtime.
FLOAT32_DOT_ALGORITHM = lax.DotAlgorithmPreset.BF16_BF16_F32_X6


@functools.cache
def _gpu_supports_bf16_dot_algorithms() -> bool:
  """Whether GPU devices support the bfloat16 dot algorithm family.

  bf16 (and tf32) dot algorithm presets require Ampere or newer GPUs;
  pre-Ampere GPUs like the T4 (compute capability 7.5) reject them with
  UNIMPLEMENTED errors.
  """
  capability = getattr(jax.devices()[0], 'compute_capability', None)
  if capability is None:
    return False
  try:
    return float(capability) >= 8.0
  except ValueError:
    return False


# The legacy precision strings 'tensorfloat32', 'bfloat16_3x' and 'high' are
# all aliases for Precision.HIGH, whose meaning is backend-dependent: 3-pass
# bfloat16 emulation on TPU but single-pass tensorfloat32 (10-bit mantissa,
# ~50x less accurate) on GPU. Downstream users (e.g., NeuralGCM) wrote these
# strings on TPU expecting bfloat16_3x semantics, so all of them -- including
# 'tensorfloat32', which notably does NOT become single-pass tensorfloat32 --
# resolve to explicit 3-pass bfloat16 emulation, matching their historical
# TPU behavior on every platform. 'bfloat16' is likewise mapped to true
# single-pass bfloat16 rather than backend-dependent Precision.DEFAULT.
# Dtype-relative values ('float32', 'highest', 'default', 'fastest',
# per-operand tuples) pass through unchanged.
_LEGACY_PRECISION_ALIASES = {
    'high': lax.DotAlgorithmPreset.BF16_BF16_F32_X3,
    'tensorfloat32': lax.DotAlgorithmPreset.BF16_BF16_F32_X3,
    'bfloat16_3x': lax.DotAlgorithmPreset.BF16_BF16_F32_X3,
    'bfloat16': lax.DotAlgorithmPreset.BF16_BF16_F32,
}


# The same 3 and 6 passes on TPU, in a form that the compiler keeps. From JAX
# 0.10.2 (the oldest release checked) to 0.11.2, XLA:TPU drops an explicit
# algorithm from plain matrix products in programs that run on several devices,
# which then use a single bfloat16 pass. This hits transforms of surface fields.
# TODO(shoyer): remove when JAX >= 0.12.0 is required.
_TPU_PRECISIONS = {
    lax.DotAlgorithmPreset.BF16_BF16_F32_X3: lax.Precision.HIGH,
    lax.DotAlgorithmPreset.BF16_BF16_F32_X6: lax.Precision.HIGHEST,
}


def resolve_dot_precision(
    precision: jax.lax.PrecisionLike,
    *operands,
    float32_algorithm: lax.DotAlgorithmPreset | None = None,
    lhs_exact_in_bf16: bool = False,
) -> jax.lax.PrecisionLike:
  """Resolves `precision=None` to an explicit precision choice.

  The legacy Precision.HIGH alias strings ('tensorfloat32', 'bfloat16_3x',
  'high') are normalized to explicit 3-pass bfloat16 emulation -- their
  historical TPU meaning -- so they behave identically on all platforms;
  'bfloat16' becomes true single-pass bfloat16 (see
  `_LEGACY_PRECISION_ALIASES`).

  Explicit dot algorithms pin operand types, so they only apply to float32
  inputs: float64 inputs (e.g., with x64 enabled) would be silently demoted.
  Non-float32 inputs use Precision.HIGHEST, which is dtype-relative.

  If `float32_algorithm` is provided, it is used for float32 inputs on every
  platform. Otherwise float32 inputs resolve to BF16_BF16_F32_X6 on GPU
  (faster and more accurate than float32 there) and Precision.HIGHEST
  elsewhere: on TPU, mandating the explicit 6-pass algorithm measures ~50%
  slower per model step than the equivalent-accuracy Precision.HIGHEST.

  If `lhs_exact_in_bf16` is set (the left operand is exactly representable
  in bfloat16, e.g. a binary matrix), TPUs use per-operand precision
  ('bfloat16', 'highest'), which older XLA:TPU generations lower
  asymmetrically (1x3 MXU passes instead of HIGHEST's 3x3) and which
  measures identical to HIGHEST on v5e, so it can only help. Explicit
  DotAlgorithms cannot express per-operand asymmetry on any current backend.

  Pre-Ampere GPUs reject the bf16/tf32 dot algorithm families outright, so
  bf16/tf32 algorithms (defaulted or explicitly requested) are downgraded to
  Precision.HIGHEST there.
  """
  if isinstance(precision, str):
    precision = _LEGACY_PRECISION_ALIASES.get(precision.lower(), precision)
  if precision is None:
    arrays = [x for x in operands if hasattr(x, 'dtype')]
    if jnp.result_type(*arrays) == jnp.float32:
      if lhs_exact_in_bf16 and jax.default_backend() == 'tpu':
        precision = ('bfloat16', 'highest')
      elif float32_algorithm is not None:
        precision = float32_algorithm
      elif jax.default_backend() == 'gpu':
        precision = FLOAT32_DOT_ALGORITHM
      else:
        precision = jax.lax.Precision.HIGHEST
    else:
      precision = jax.lax.Precision.HIGHEST
  if (
      isinstance(precision, lax.DotAlgorithmPreset)
      and precision.name.startswith(('BF16', 'TF32'))
      and jax.default_backend() == 'gpu'
      and not _gpu_supports_bf16_dot_algorithms()
  ):
    return jax.lax.Precision.HIGHEST
  if (
      isinstance(precision, lax.DotAlgorithmPreset)
      and jax.default_backend() == 'tpu'
  ):
    return _TPU_PRECISIONS.get(precision, precision)
  return precision


def _split_in_two(x: jax.Array | np.ndarray, axis: int):
  """Stacks `x` with only its first and only its second half along `axis`."""
  xp = np if isinstance(x, np.ndarray) else jnp
  shape = [1] * x.ndim
  shape[axis] = x.shape[axis]
  first = (np.arange(x.shape[axis]) < x.shape[axis] // 2).reshape(shape)
  zero = np.zeros((), x.dtype)
  return xp.stack([xp.where(first, x, zero), xp.where(first, zero, x)])


def _two_operand_einsum(terms, output, operands, precision, **kwargs):
  """Implementation of `_einsum` on GPU for one or two operands."""
  einsum = functools.partial(jnp.einsum, precision=precision, **kwargs)
  spec = ','.join(terms) + '->' + output
  if len(operands) == 1:
    return einsum(spec, *operands)
  sizes = {}
  for term, x in zip(terms, operands):
    for k, size in zip(term, np.shape(x)):
      sizes[k] = max(size, sizes.get(k, 1))
  summed = [k for k in terms[0] if k in terms[1] and k not in output]
  if not summed:
    kwargs['precision'] = lax.Precision.HIGHEST
    return jnp.einsum(spec, *operands, **kwargs)

  summed = max(summed, key=lambda k: sizes[k])
  for i, (term, x) in enumerate(zip(terms, operands)):
    xp = np if isinstance(x, np.ndarray) else jnp
    if sizes[summed] == 1:
      operands[i] = xp.pad(x, [(0, int(k == summed)) for k in term])
    elif x.shape[term.index(summed)] == 1:
      operands[i] = xp.repeat(x, sizes[summed], axis=term.index(summed))

  extra = ''
  new_terms = list(terms)
  for i, (term, other) in enumerate(zip(terms, terms[::-1])):
    if all(sizes[k] == 1 for k in term if k in output and k not in other):
      extra += opt_einsum.get_symbol(1000 + i)
      new_terms[i] = extra[-1] + term
      operands[i] = _split_in_two(operands[i], term.index(summed))
  result = einsum(','.join(new_terms) + f'->{extra}{output}', *operands)
  return result.sum(axis=tuple(range(len(extra))))


def _einsum(*args, precision: jax.lax.PrecisionLike, **kwargs) -> jax.Array:
  """jnp.einsum with a resolved precision, also if it is no matrix product.

  XLA:GPU turns products in which one side has nothing but summed and shared
  dimensions into multiplications, and rounds each of them to bfloat16 if the
  precision is a bfloat16 algorithm. Relative errors are then about 2e-3 on
  Hopper and newer GPUs, and in some cases also on Ampere. See
  https://github.com/neuralgcm/dinosaur/issues/147.

  Such products are written as matrix products here, by summing the two halves
  of a summed dimension separately, with the same algorithm. Products without
  any summed dimension are plain multiplications.

  TODO(shoyer): remove once all supported versions of JAX include
  https://github.com/openxla/xla/pull/52822.
  """
  if not (
      isinstance(precision, lax.DotAlgorithmPreset)
      and precision.name.startswith('BF16')
      and jax.default_backend() == 'gpu'
  ):
    return jnp.einsum(*args, precision=precision, **kwargs)
  inputs, output, operands = opt_einsum.parser.parse_einsum_input(args)
  terms = inputs.split(',')
  operands = list(operands)
  if len(operands) > 2:
    shapes = [x.shape for x in operands]
    path, _ = opt_einsum.contract_path(
        f'{inputs}->{output}', *shapes, shapes=True
    )
    for pair in path:
      pair = sorted(pair, reverse=True)
      pair_terms = [terms.pop(i) for i in pair]
      pair_operands = [operands.pop(i) for i in pair]
      kept = set(output).union(*terms)
      result = ''.join(sorted(set().union(*pair_terms) & kept))
      if not terms:
        result = output
      terms.append(result)
      operands.append(
          _two_operand_einsum(
              pair_terms, result, pair_operands, precision, **kwargs
          )
      )
    return operands[0]
  return _two_operand_einsum(terms, output, operands, precision, **kwargs)


def precise_einsum(*args, precision: jax.lax.PrecisionLike = None, **kwargs):
  """einsum with a platform-independent explicit precision by default."""
  precision = resolve_dot_precision(precision, *args)
  return _einsum(*args, precision=precision, **kwargs)


def precise_dot(a: jax.Array, b: jax.Array) -> jax.Array:
  """jnp.dot with precision resolved like `precise_einsum`.

  Matrix-vector shaped products don't use tensor cores directly, but under
  `vmap` they batch into matrix-matrix products, so they get the same
  precision treatment as einsums.
  """
  if not a.ndim or not b.ndim:
    return a * b
  a_axes = list(range(a.ndim))
  b_axes = list(range(a.ndim, a.ndim + b.ndim))
  b_axes[max(b.ndim - 2, 0)] = a_axes[-1]
  out_axes = [k for k in a_axes + b_axes if k != a_axes[-1]]
  return precise_einsum(a, a_axes, b, b_axes, out_axes)


@jax.named_call
def _single_device_dot_cumsum(
    x: jax.Array, axis: int, reverse: bool = False
) -> jax.Array:
  """cumsum() implemented via matrix-multiplciation."""
  # This is much faster on TPUs than the default cumsum.
  if not -x.ndim <= axis < x.ndim:
    raise ValueError(f'invalid {axis=}')
  if axis < 0:
    axis = axis + x.ndim
  size = x.shape[axis]
  i = jnp.arange(size)[:, jnp.newaxis]
  j = jnp.arange(size)[jnp.newaxis, :]
  op = jnp.greater_equal if reverse else jnp.less_equal
  w = op(i, j).astype(x.dtype)
  # The new axis comes first because einsum may otherwise swap its operands,
  # but not their precisions.
  out_axes = [x.ndim] + [k for k in range(x.ndim) if k != axis]
  precision = resolve_dot_precision(None, w, x, lhs_exact_in_bf16=True)
  result = _einsum(
      w,
      [axis, x.ndim],
      x,
      list(range(x.ndim)),
      out_axes,
      precision=precision,
  )
  return jnp.moveaxis(result, 0, axis)


def _parallel_dot_cumsum(
    x: jax.Array, axis: int, reverse: bool, axis_name: str
) -> jax.Array:
  """Parallel implementation of dot cumsum using lax primitives."""
  partials = _single_device_dot_cumsum(x, axis=axis, reverse=reverse)
  last_partial = lax.index_in_dim(partials, 0 if reverse else -1, axis)
  sums = lax.all_gather(last_partial, axis_name, tiled=True)
  axis_index = lax.axis_index(axis_name)
  op = jnp.greater if reverse else jnp.less
  total = partials
  terms = sums[1:] if reverse else sums[:-1]
  start = 1 if reverse else 0
  for i, term in enumerate(terms, start=start):
    total += op(i, axis_index) * term
  return total


def _dot_cumsum(
    x: jax.Array,
    axis: int,
    sharding: jax.sharding.NamedSharding | None,
    reverse: bool = False,
) -> jax.Array:
  """Dot product based cumsum() with custom parallel implementation."""
  if sharding is None or sharding.spec[axis] is None:
    # axis being summed along is not sharded
    return _single_device_dot_cumsum(x, axis, reverse=reverse)

  mesh = sharding.mesh
  spec = sharding.spec

  @jax.jit
  @functools.partial(
      shard_map.shard_map,
      mesh=mesh,
      in_specs=(spec,),
      out_specs=spec,
      check_rep=False,
  )
  def dot_cumsum(x):
    return _parallel_dot_cumsum(
        x, axis=axis, reverse=reverse, axis_name=sharding.spec[axis]
    )

  return dot_cumsum(x)


def cumsum(
    x: np.ndarray | jax.Array,
    axis: int,
    method: str = 'dot',
    sharding: jax.sharding.NamedSharding | None = None,
) -> jax.Array:
  """Optimized version of cumsum for short axes on TPUs."""
  if method == 'dot':
    return _dot_cumsum(x, axis, sharding=sharding)  # pyrefly: ignore[bad-argument-type]
  elif method == 'jax':
    return jnp.cumsum(x, axis)
  else:
    raise ValueError(f'invalid {method=}')


def reverse_cumsum(
    x: np.ndarray | jax.Array,
    axis: int,
    method: str = 'dot',
    sharding: jax.sharding.NamedSharding | None = None,
) -> jax.Array:
  """Performs cumsum in reverse order along `axis`."""
  if method == 'dot':
    return _dot_cumsum(x, axis, reverse=True, sharding=sharding)  # pyrefly: ignore[bad-argument-type]
  elif method == 'jax':
    return jnp.flip(jnp.cumsum(jnp.flip(x, axis), axis), axis)
  else:
    raise ValueError(f'invalid {method=}')


# XLA can generate rather inefficient code for Gather and DynamicSlice,
# especially on TPUs and when using automatic parallelization (because Gather
# can in principle be between arbitrary machines), batching (because the
# batching rule for DynamicSlice turns it into Gather) or reverse mode automatic
# differentiation (because the transpose of Gather is Scatter, which TPUs
# implement even less efficiently than Gather).
#
# To work around this issue, we need to reimplement jax.numpy operations
# (indexing regular array indexing) in terms of lax.slice and lax.pad, which are
# much easier for XLA to optimize.


def pad_in_dim(
    x: np.ndarray | jax.Array, pad_width: tuple[int, int], axis: int
) -> jax.Array:
  """Pad an array along an axis."""
  padding_value = jnp.array(0, dtype=x.dtype)
  padding_config = [(0, 0, 0)] * x.ndim
  padding_config[axis] = pad_width + (0,)  # add "interior" padding for lax.pad
  return lax.pad(x, padding_value, padding_config)


def shift(x: np.ndarray | jax.Array, offset: int, axis: int) -> jax.Array:
  """Like jnp.roll, but zero pads and implemented with different primitives."""
  if abs(offset) >= x.shape[axis]:
    return jnp.zeros_like(x)
  if offset > 0:
    sliced = lax.slice_in_dim(x, 0, x.shape[axis] - offset, axis=axis)
    return pad_in_dim(sliced, (offset, 0), axis=axis)
  else:
    sliced = lax.slice_in_dim(x, -offset, x.shape[axis], axis=axis)
    return pad_in_dim(sliced, (0, -offset), axis=axis)


def diff(x, axis=-1):
  """Like jnp.diff, but implemented in terms of simpler primitives."""
  upper = lax.slice_in_dim(x, 1, None, axis=axis)
  lower = lax.slice_in_dim(x, 0, -1, axis=axis)
  return upper - lower


def _reversed_arg_order_einsum(
    subscripts: str, x: jax.Array, y: jax.Array, **kwargs
) -> jax.Array:
  # Surprisingly, XLA can generate code with up to ~10% speed differences
  # depending on the order of einsum arguments. There is no consistent pattern
  # about which is better.
  in_subscripts, out_subscripts = subscripts.split('->')
  lhs_subscripts, rhs_subscripts = in_subscripts.split(',')
  new_subscripts = f'{rhs_subscripts},{lhs_subscripts}->{out_subscripts}'
  return _einsum(new_subscripts, y, x, **kwargs)


def _allgather_matmul_twoway(
    einsum_spec: str,
    lhs: jax.Array,
    rhs: jax.Array,
    split_axis: int,
    axis_name: str | tuple[str, str],
    reverse_arg_order: bool = False,
    *,
    precision: jax.lax.PrecisionLike,
) -> jax.Array:
  """All-gather matmul using two way communication.

  This function is designed to be called from within `shmap`. It transfers
  inputs chunks using two way communication along a JAX mesh dimension, and then
  computes matrix-multiplication on each chunk.

  Args:
    einsum_spec: matmul specification.
    lhs: constant coefficients.
    rhs: sharded inputs.
    split_axis: the axis of `lhs` to split.
    axis_name: name of the axis to reduce along.
    reverse_arg_order: whether to reverse the order of arguments when calling
      einsum on chunks.
    precision: floating point precision to use for einsum.

  Returns:
    Result of einsum operation.
  """
  # adapted/simplified from
  # http://google3/third_party/google_research/google_research/scaling_transformer_inference_efficiency/collectives.py;l=327;rcl=521587778
  axis_size = lax.psum(1, axis_name)

  matmul = functools.partial(
      _reversed_arg_order_einsum if reverse_arg_order else _einsum,
      einsum_spec,
      precision=precision,
  )

  if axis_size == 1:
    return matmul(lhs, rhs)

  if axis_size % 2:
    raise ValueError(f'axis_size must be 1 or even: {axis_size}')

  axis_index = lax.axis_index(axis_name)
  chunk_size = lhs.shape[split_axis] // axis_size

  def get_lhs_chunk(i):
    chunk_index = (axis_index + i) % axis_size
    lhs_chunk = lax.dynamic_slice_in_dim(
        lhs, chunk_index * chunk_size, chunk_size, axis=split_axis
    )
    return lhs_chunk

  def indexed_computation(i, rhs_fwd, rhs_bwd):
    lhs_fwd = get_lhs_chunk(-i)
    lhs_bwd = get_lhs_chunk(i + 1)
    return matmul(lhs_fwd, rhs_fwd) + matmul(lhs_bwd, rhs_bwd)

  perm_fwd = [(j, (j + 1) % axis_size) for j in range(axis_size)]
  perm_bwd = [(j, (j - 1) % axis_size) for j in range(axis_size)]

  def collective_matmul(i, carrys):
    accum, rhs_fwd, rhs_bwd = carrys
    rhs_fwd = lax.ppermute(rhs_fwd, axis_name, perm=perm_fwd)
    rhs_bwd = lax.ppermute(rhs_bwd, axis_name, perm=perm_bwd)
    accum += indexed_computation(i, rhs_fwd, rhs_bwd)
    return accum, rhs_fwd, rhs_bwd

  rhs_fwd = rhs
  rhs_bwd = lax.ppermute(rhs, axis_name, perm=perm_bwd)
  accum = indexed_computation(0, rhs_fwd, rhs_bwd)

  accum, rhs_fwd, rhs_bwd = lax.fori_loop(
      1, axis_size // 2, collective_matmul, (accum, rhs_fwd, rhs_bwd)
  )
  return accum


def _matmul_reducescatter_twoway(
    einsum_spec: str,
    lhs: jax.Array,
    rhs: jax.Array,
    scatter_axis: int,
    axis_name: str | tuple[str, str],
    reverse_arg_order: bool = False,
    *,
    precision: jax.lax.PrecisionLike,
) -> jax.Array:
  """All-gather matmul using two way communication.

  This function is designed to be called from within `shmap`. It computes
  matrix-multiplication on each chunk, and then transfers the result using two
  way communication along a JAX mesh dimension.

  Args:
    einsum_spec: matmul specification.
    lhs: constant coefficients.
    rhs: sharded inputs.
    scatter_axis: the axis of `lhs` to scatter along.
    axis_name: name of the axis to reduce along.
    reverse_arg_order: whether to reverse the order of arguments when calling
      einsum on chunks.
    precision: floating point precision to use for einsum.

  Returns:
    Result of einsum operation.
  """
  # adapted/simplified from
  # http://google3/third_party/google_research/google_research/scaling_transformer_inference_efficiency/collectives.py;l=671;rcl=521587778
  axis_size = lax.psum(1, axis_name)
  matmul = functools.partial(
      _reversed_arg_order_einsum if reverse_arg_order else _einsum,
      einsum_spec,
      precision=precision,
  )

  if axis_size == 1:
    return matmul(lhs, rhs)

  if axis_size % 2:
    raise ValueError(f'axis_size must be 1 or even: {axis_size}')

  axis_index = lax.axis_index(axis_name)
  chunk_size = lhs.shape[scatter_axis] // axis_size

  def indexed_computation(i):
    chunk_index = (axis_index + axis_size // 2 + i) % axis_size
    lhs_chunk = lax.dynamic_slice_in_dim(
        lhs, chunk_index * chunk_size, chunk_size, axis=scatter_axis
    )
    return matmul(lhs_chunk, rhs)

  perm_fwd = [(j, (j + 1) % axis_size) for j in range(axis_size)]
  perm_bwd = [(j, (j - 1) % axis_size) for j in range(axis_size)]

  def collective_matmul(i, carrays):
    accum_fwd, accum_bwd = carrays
    accum_fwd = lax.ppermute(accum_fwd, axis_name, perm=perm_fwd)
    accum_bwd = lax.ppermute(accum_bwd, axis_name, perm=perm_bwd)
    accum_fwd += indexed_computation(-i)
    accum_bwd += indexed_computation(i + 1)
    return accum_fwd, accum_bwd

  accum_fwd = indexed_computation(0)
  accum_bwd = indexed_computation(1)

  (accum_fwd, accum_bwd) = lax.fori_loop(
      1, axis_size // 2, collective_matmul, (accum_fwd, accum_bwd)
  )
  accum_fwd = lax.ppermute(accum_fwd, axis_name, perm=perm_fwd)
  accum = accum_fwd + accum_bwd
  return accum


def _parse_einsum_subscripts(subscripts: str) -> tuple[str, str, str]:
  if '...' in subscripts:
    raise ValueError(f'ellipsis not supported by sharded_einsum: {subscripts}')
  matches = re.fullmatch(r'(\w+)\,(\w+)\-\>(\w+)', subscripts)
  if matches is None:
    raise ValueError(f'{subscripts=} does not match the expected pattern')
  lhs_subscripts, rhs_subscripts, out_subscripts = matches.groups()
  return lhs_subscripts, rhs_subscripts, out_subscripts


def _determine_reduce_subscript(
    lhs_subscripts: str,
    rhs_subscripts: str,
    out_subscripts: str,
    rhs_spec: jax.sharding.PartitionSpec,
) -> str:
  """Determine the reduce axis subscript from einsum subscripts."""
  subscripts = []
  for subscript in lhs_subscripts:
    if (
        subscript not in out_subscripts
        and subscript in rhs_subscripts
        and rhs_spec[rhs_subscripts.index(subscript)] is not None
    ):
      subscripts.append(subscript)
  if len(subscripts) != 1:
    raise ValueError(f'multiple sharded axes are reduced over: {subscripts}')
  (subscript,) = subscripts  # pylint: disable=unbalanced-tuple-unpacking
  return subscript


def _determine_transfer_subscript(
    lhs_subscripts: str,
    rhs_subscripts: str,
    out_subscripts: str,
    out_spec: jax.sharding.PartitionSpec,
) -> str:
  """Determine the transfer axis subscript from einsum subscripts."""
  subscripts = []
  for subscript in lhs_subscripts:
    if (
        subscript not in rhs_subscripts
        and subscript in out_subscripts
        and out_spec[out_subscripts.index(subscript)] is not None
    ):
      subscripts.append(subscript)
  if len(subscripts) != 1:
    raise ValueError(
        f'multiple sharded axes are transferred over: {subscripts}'
    )
  (subscript,) = subscripts  # pylint: disable=unbalanced-tuple-unpacking
  return subscript


@jax.named_call
def sharded_einsum(
    subscripts: str,
    lhs: np.ndarray | jax.Array,
    rhs: jax.Array,
    /,
    *,
    gather_inputs: bool | None = None,
    reverse_arg_order: bool = False,
    precision: jax.lax.PrecisionLike = None,
    mesh: jax.sharding.Mesh | None,
    rhs_spec: jax.sharding.PartitionSpec,
    out_spec: jax.sharding.PartitionSpec,
) -> jax.Array:
  """Calculate a two argument einsum with a single sharded inputs.

  Designed for supporting `einsum` patterns that arise in the Neural GCM dycore,
  i.e., forward/inverse Fourier and Legendre transforms. Only reductions along
  a single sharded axis are supported.

  Args:
    subscripts: einsum specification string.
    lhs: non-sharded left hand side argument, in the form of a static NumPy or
      JAX array.
    rhs: right hand side argument, potentially sharded along any axes.
    gather_inputs: if `True`, transfer input data between cores to implement the
      parallel einsum; if `False`, transfer output data from the result of
      calculating each chunk. The default behavior is to use whichever strategy
      results in less data movement, i.e., `gather_inputs=False` iff the outputs
      are smaller than the `rhs``.
    reverse_arg_order: if True, call einsum on each chunk like `einsum(..., rhs,
      lhs)` instead of `einsum(..., lhs, rhs)`. This results in different XLA
      optimizations and can occasionally be somewhat faster.
    precision: floating point precision to use for einsum; None resolves to an
      explicit choice like `precise_einsum`.
    mesh: parallel mesh to use for implementing this operation, or `None`, which
      indicates no sharding.
    rhs_spec: sharding spec for `rhs`.
    out_spec: sharding spec for outputs. Dimensions in `rhs` that are preserved
      in the outputs should be chunked in the way on `rhs_spec`.

  Returns:
    Result of `einsum(subscripts, lhs, rhs)`, sharded according to `out_spec`.
  """
  all_subscripts = _parse_einsum_subscripts(subscripts)
  lhs_subscripts, rhs_subscripts, out_subscripts = all_subscripts
  precision = resolve_dot_precision(precision, lhs, rhs)

  if mesh is None:
    # validation complete; calculate non-sharded einsum if no mesh supplied
    return _einsum(subscripts, lhs, rhs, precision=precision)

  reduce_subscript = _determine_reduce_subscript(*all_subscripts, rhs_spec)
  transfer_subscript = _determine_transfer_subscript(*all_subscripts, out_spec)
  reduce_axis_name = rhs_spec[rhs_subscripts.index(reduce_subscript)]

  if gather_inputs is None:
    out_shape = jax.eval_shape(
        functools.partial(jnp.einsum, subscripts), lhs, rhs
    ).shape
    gather_inputs = math.prod(out_shape) > math.prod(rhs.shape)

  if gather_inputs:
    lhs_partitions = [
        out_spec[out_subscripts.index(i)] if i in out_subscripts else None
        for i in lhs_subscripts
    ]
    split_axis = lhs_subscripts.index(reduce_subscript)
    matmul_impl = functools.partial(
        _allgather_matmul_twoway, split_axis=split_axis
    )
  else:
    lhs_partitions = [
        rhs_spec[rhs_subscripts.index(i)] if i in rhs_subscripts else None
        for i in lhs_subscripts
    ]
    scatter_axis = lhs_subscripts.index(transfer_subscript)
    matmul_impl = functools.partial(
        _matmul_reducescatter_twoway, scatter_axis=scatter_axis
    )

  lhs_spec = jax.sharding.PartitionSpec(*lhs_partitions)
  in_specs = (lhs_spec, rhs_spec)

  @functools.partial(
      shard_map.shard_map,
      mesh=mesh,
      in_specs=in_specs,
      out_specs=out_spec,
      check_rep=False,  # https://github.com/google/jax/issues/15894
  )
  @jax.jit  # https://github.com/google/jax/issues/15723
  def distributed_matmul(lhs, rhs):
    return matmul_impl(
        subscripts,
        lhs,
        rhs,
        axis_name=reduce_axis_name,
        precision=precision,
        reverse_arg_order=reverse_arg_order,
    )

  return distributed_matmul(lhs, rhs)
