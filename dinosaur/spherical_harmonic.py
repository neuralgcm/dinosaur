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

"""Spherical harmonics basis evaluation, and differential operators."""

from __future__ import annotations

import dataclasses
import functools
import math
from typing import Any, Callable, Literal

from dinosaur import associated_legendre
from dinosaur import fourier
from dinosaur import jax_numpy_utils
from dinosaur import pytree_utils
from dinosaur import typing
import jax
from jax import lax
import jax.numpy as jnp
import numpy as np


Array = typing.Array
ArrayOrArrayTuple = typing.ArrayOrArrayTuple


einsum = jax_numpy_utils.precise_einsum

# The default algorithm for spherical harmonic transform matmuls.
# Setting to None allows `resolve_dot_precision` to use platform-optimal
# Precision.HIGHEST on TPU (with native multi-pass),
# BF16_BF16_F32_X6 on GPU which is far more accurate than the historical
# single-pass tensorfloat32.
FAST_TRANSFORM_DOT_ALGORITHM = None


LATITUDE_SPACINGS = dict(
    gauss=associated_legendre.gauss_legendre_nodes,
    equiangular=associated_legendre.equiangular_nodes,
    equiangular_with_poles=associated_legendre.equiangular_nodes_with_poles,
)


TransformMethod = Literal['quadrature', 'least_squares']
TRANSFORM_METHODS = ('quadrature', 'least_squares')


def get_latitude_nodes(n: int, spacing: str) -> tuple[np.ndarray, np.ndarray]:
  """Computes latitude nodes using the given spacing."""
  get_nodes = LATITUDE_SPACINGS.get(spacing)
  if get_nodes is None:
    raise ValueError(
        f'Unknown spacing: {spacing}'
        f'available spacings are {list(LATITUDE_SPACINGS.keys())}'
    )
  return get_nodes(n)


def _solve_weighted_least_squares_block(
    s_fold: np.ndarray,
    w_fold: np.ndarray,
    rcond: float = 1e-12,
) -> np.ndarray:
  """Computes `p_fold` so `p_fold.T @ (w_fold[:, None] * s_fold) ≈ I`."""
  if s_fold.size == 0:
    return np.zeros_like(s_fold)
  sqrt_w = np.sqrt(np.maximum(w_fold, 0.0))
  weighted_s = sqrt_w[:, np.newaxis] * s_fold
  _, singular_values, vt = np.linalg.svd(weighted_s, full_matrices=False)
  if singular_values.size == 0 or singular_values[0] == 0:
    return np.zeros_like(s_fold)
  cutoff = rcond * singular_values[0]
  safe_s = np.where(singular_values > cutoff, singular_values, 1.0)
  inv_s2 = np.where(singular_values > cutoff, 1.0 / (safe_s * safe_s), 0.0)
  return (s_fold @ (vt.T * inv_s2)) @ vt


def _least_squares_legendre(
    p: np.ndarray,
    x: np.ndarray,
    wp: np.ndarray,
    rcond: float = 1e-12,
) -> np.ndarray:
  """Computes quadrature-weighted least-squares Legendre transform matrices.

  Given nodal synthesis evaluations `p[m, j, l] = c_{l,m} P_l^m(x_j)` and
  latitudinal quadrature weights `wp[j]`, returns `p_fwd` of the same shape such
  that contracting `p_fwd` against quadrature-weighted Fourier coefficients
  `wp[j] * f_m[j]` solves the `wp`-weighted least-squares problem
  `min_c || sqrt(wp) * (p[m] @ c - f_m) ||_2` for each zonal wavenumber `m`.

  On grids with symmetric latitudes (`x == -x[::-1]`, `wp == wp[::-1]`), modes
  with even and odd `l - m` are decoupled by parity and capped at the number of
  independent latitudinal nodes in each parity sector (excluding poles for
  `m >= 1`, where `P_l^m(±1) == 0`). Any higher modes that exceed the available
  degrees of freedom are left as zeros in `p_fwd`. When a parity sector is
  filled to its node count (e.g., low `m` on linear grids with `n_l ≈ n_lat`),
  the solve becomes exact interpolation on `x = sin(θ)` (Chebyshev-clustered
  near `±1`, hence well-conditioned), so out-of-band power (`l >= n_lat`)
  aliases into retained modes without overdetermined damping.

  Args:
    p: synthesis Legendre array of shape `(n_m, n_lat, n_l)`.
    x: `sin(latitude)` nodes of shape `(n_lat,)`.
    wp: latitudinal quadrature weights of shape `(n_lat,)`.
    rcond: relative singular-value cutoff for pseudoinversion.

  Returns:
    Array `p_fwd` of shape `(n_m, n_lat, n_l)` with dtype `float64`.
  """
  n_m, n_lat, n_l = p.shape
  p_fwd = np.zeros_like(p, dtype=np.float64)
  if n_m == 0 or n_lat == 0 or n_l == 0:
    return p_fwd

  is_symmetric = np.allclose(x, -x[::-1]) and np.allclose(wp, wp[::-1])
  if is_symmetric:
    half = n_lat // 2
    odd_start = half if n_lat % 2 == 0 else half + 1
    x_even = x[half:]
    w_even = 2.0 * wp[half:]
    if n_lat % 2 == 1:
      w_even[0] = wp[half]
    x_odd = x[odd_start:]
    w_odd = 2.0 * wp[odd_start:]

    dof_even_m0 = int(np.sum(w_even > 0))
    dof_odd_m0 = int(np.sum(w_odd > 0))
    dof_even_pos = int(np.sum((1.0 - x_even**2 > 1e-15) & (w_even > 0)))
    dof_odd_pos = int(np.sum((1.0 - x_odd**2 > 1e-15) & (w_odd > 0)))

    for m in range(n_m):
      p_m = p_fwd[m]
      dof_even = dof_even_m0 if m == 0 else dof_even_pos
      dof_odd = dof_odd_m0 if m == 0 else dof_odd_pos

      even_cols = np.arange(m, n_l, 2)[:dof_even]
      if even_cols.size > 0:
        s_even = p[m, half:, :][:, even_cols]
        p_even = _solve_weighted_least_squares_block(s_even, w_even, rcond)
        p_m[half:, even_cols] = p_even
        if n_lat % 2 == 0:
          p_m[:half, even_cols] = p_even[::-1, :]
        else:
          p_m[:half, even_cols] = p_even[1:, :][::-1, :]

      odd_cols = np.arange(m + 1, n_l, 2)[:dof_odd]
      if odd_cols.size > 0:
        s_odd = p[m, odd_start:, :][:, odd_cols]
        p_odd = _solve_weighted_least_squares_block(s_odd, w_odd, rcond)
        p_m[odd_start:, odd_cols] = p_odd
        p_m[:half, odd_cols] = -p_odd[::-1, :]
  else:
    dof_m0 = int(np.sum(wp > 0))
    dof_pos = int(np.sum((1.0 - x**2 > 1e-15) & (wp > 0)))
    for m in range(n_m):
      p_m = p_fwd[m]
      dof = dof_m0 if m == 0 else dof_pos
      cols = np.arange(m, n_l)[:dof]
      if cols.size > 0:
        p_m[:, cols] = _solve_weighted_least_squares_block(
            p[m, :, :][:, cols], wp, rcond
        )

  return p_fwd


@dataclasses.dataclass
class _SphericalHarmonicBasis:
  """Data structure representing a basis for spherical harmonics.

  Attributes:
    f: Fourier matrix.
    p: Legendre inverse-transform coefficients (modal to nodal).
    w: nodal quadrature weights.
    p_fwd: Legendre forward-transform coefficients (nodal to modal). Equals `p`
      when `transform_method == 'quadrature'`.
  """

  # The large Fourier and Legendre matrices can be stored either as jax (device)
  # arrays or as numpy arrays. jax.Array operands are de-duplicated by identity
  # in jnp.einsum (important for FastSphericalHarmonics). numpy arrays allow XLA
  # constant-folding but may be duplicated at each call site during lowering
  # (acceptable for RealSphericalHarmonics where total size is smaller).
  # `f` is None for implementations that do not use an explicit Fourier matrix.
  f: np.ndarray | jax.Array | None
  p: np.ndarray | jax.Array
  w: np.ndarray
  p_fwd: np.ndarray | jax.Array


def _make_basis(
    f: np.ndarray | None,
    p: np.ndarray,
    w: np.ndarray,
    p_fwd: np.ndarray | None = None,
    *,
    as_jax_arrays: bool = True,
) -> _SphericalHarmonicBasis:
  """Builds a _SphericalHarmonicBasis from numpy arrays.

  Args:
    f: Fourier matrix, or None for FFT-based implementations.
    p: Legendre inverse-transform coefficients (modal to nodal).
    w: Nodal quadrature weights (always kept as numpy).
    p_fwd: Legendre forward-transform coefficients (nodal to modal). If None,
      reuses `p` without allocating a second matrix.
    as_jax_arrays: if True (default), ``f``, ``p``, and ``p_fwd`` are converted
      to ``jax.Array`` so that ``jnp.einsum`` can de-duplicate them by identity.
      If False they are kept as numpy arrays, which allows XLA constant folding
      but may be duplicated at each einsum call site during lowering.

  Returns:
    A _SphericalHarmonicBasis instance.
  """
  if as_jax_arrays:
    # ensure_compile_time_eval yields concrete arrays even if the basis is
    # first evaluated inside a traced function (caching a tracer would leak)
    with jax.ensure_compile_time_eval():
      p_jax = jnp.asarray(p)
      p_fwd_jax = p_jax if p_fwd is None else jnp.asarray(p_fwd)
      return _SphericalHarmonicBasis(
          f=None if f is None else jnp.asarray(f),
          p=p_jax,
          w=w,
          p_fwd=p_fwd_jax,
      )
  return _SphericalHarmonicBasis(
      f=f, p=p, w=w, p_fwd=p if p_fwd is None else p_fwd
  )


@dataclasses.dataclass(frozen=True)
class SphericalHarmonics:
  """Base class for spherical harmonics implementations.

  Attributes:
    longitude_wavenumbers: the maximum (exclusive) wavenumber in the
      longitudinal direction. Indexes along longitudinal wavenumber are
      typically denoted by `m`.
    total_wavenumbers: the maximum (exclusive) sum of the latitudinal and
      longitudinal wavenumbers. Indices along total wavenumber are typically
      denoted by `l`.
    longitude_nodes: the number of nodes in the longitudinal direction. The
      selected nodes will be the equally spaced points in [0, 2π).
    latitude_nodes: the number of nodes in the latitudinal direction. The
      selected nodes will be the Gauss-Legendre quadrature points.
    latitude_spacing: a string indicating the spacing of latitude nodes. If
      'gauss' is passed, then Gauss-Legendre nodes are used. If 'equiangular' or
      'equiangular_with_poles' is passed, then the nodes are equally spaced in
      latitude (without or with points at the poles, respectively).
    basis_as_jax_arrays: controls whether the Fourier / Legendre basis matrices
      are stored as ``jax.Array`` (de-duplicated by identity in ``jnp.einsum``)
      or as numpy arrays (eligible for XLA constant-folding, but may be
      duplicated at each call site during lowering). ``None`` (default) lets
      each subclass choose its own preferred default.
    transform_method: method used to compute forward (nodal to modal) Legendre
      transform coefficients. ``'quadrature'`` (default) projects onto
      associated Legendre functions via nodal quadrature weights; on ``N``-node
      ``'gauss'`` grids, Gauss-Legendre quadrature integrates polynomials up to
      degree ``2 * N - 1``, so ``'quadrature'`` is already exact up to
      ``l_max = N - 1``. On ``'equiangular'`` and ``'equiangular_with_poles'``
      grids, interpolatory latitude weights only integrate up to degree
      ``N - 1``, so ``'quadrature'`` loses discrete orthogonality once
      ``l + l' >= N`` (corrupting ``l >= N / 2`` on linear grids).
      ``'least_squares'`` precomputes weighted least-squares Legendre analysis
      matrices per zonal wavenumber, yielding exact round-trips for all
      resolvable modes on non-Gaussian grids.
  """

  longitude_wavenumbers: int = 0
  total_wavenumbers: int = 0
  longitude_nodes: int = 0
  latitude_nodes: int = 0
  latitude_spacing: str = 'gauss'
  basis_as_jax_arrays: bool | None = None
  transform_method: TransformMethod = 'quadrature'

  def __post_init__(self):
    if self.transform_method not in TRANSFORM_METHODS:
      raise ValueError(
          f'Unsupported `transform_method` "{self.transform_method}". '
          f'Supported values are: {list(TRANSFORM_METHODS)}.'
      )

  @property
  def nodal_axes(self) -> tuple[np.ndarray, np.ndarray]:
    """Longitude and sin(latitude) coordinates of the nodal basis."""
    raise NotImplementedError

  @property
  def nodal_shape(self) -> tuple[int, int]:
    """Shape in the nodal basis."""
    raise NotImplementedError

  @property
  def nodal_padding(self) -> tuple[int, int]:
    """Padding in the nodal basis."""
    raise NotImplementedError

  @property
  def modal_axes(self) -> tuple[np.ndarray, np.ndarray]:
    """Longitudinal and total wavenumbers (m, l) of the modal basis."""
    raise NotImplementedError

  @property
  def modal_shape(self) -> tuple[int, int]:
    """Shape in the modal basis."""
    raise NotImplementedError

  @property
  def modal_padding(self) -> tuple[int, int]:
    """Padding in the modal basis."""
    raise NotImplementedError

  @property
  def modal_dtype(self) -> np.dtype:
    """Dtype in the modal state."""
    raise NotImplementedError

  @property
  def mask(self) -> np.ndarray:
    """Mask of valid values in modal representation."""
    raise NotImplementedError

  @property
  def basis(self) -> _SphericalHarmonicBasis:
    """Basis functions for these spherical harmonics."""
    raise NotImplementedError

  def inverse_transform(self, x: jax.Array) -> jax.Array:
    """Maps `x` from a modal to nodal representation."""
    raise NotImplementedError

  def transform(self, x: jax.Array) -> jax.Array:
    """Maps `x` from a nodal to modal representation."""
    raise NotImplementedError

  def transform_with_longitudinal_derivative(
      self, x: jax.Array, y: jax.Array
  ) -> jax.Array:
    """Maps `x + ∂y/∂λ` from a nodal to modal representation.

    Subclasses can add the derivative before the Legendre transform, which
    they then need to do only once.

    Args:
      x: nodal field.
      y: nodal field of the same shape.

    Returns:
      The same, up to rounding, as
      `transform(x) + longitudinal_derivative(transform(y))`.
    """
    return self.transform(x) + self.longitudinal_derivative(self.transform(y))

  def longitudinal_derivative(self, x: Array) -> Array:
    """Computes `∂x/∂λ` in the modal basis, where λ denotes longitude."""
    raise NotImplementedError


class RealSphericalHarmonics(SphericalHarmonics):
  """Pedagogical implementation of spherical harmonics transforms.

  This transform represents spherical harmonic (modal) coefficients as a two
  dimensional grid of longtitudinal wavenumber (m) and total wavenumber (l)
  values:
      m = [0, +1, -1, +2, -2, ..., +M, -M]
      l = [0, 1, 2, ..., L]
  where `M = longitude_wavenumbers - 1` and `L = total_wavenumbers`.

  Entries with `abs(m) > l` are structural zeros,

  For better performance when using computing forward and inverse transforms,
  but no guaranteed stable representation, use FastSphericalHarmonics, which
  also supports parallelism.
  """

  @functools.cached_property
  def nodal_axes(self) -> tuple[np.ndarray, np.ndarray]:
    longitude, _ = fourier.quadrature_nodes(self.longitude_nodes)
    sin_latitude, _ = get_latitude_nodes(
        self.latitude_nodes, self.latitude_spacing
    )
    return longitude, sin_latitude

  @functools.cached_property
  def nodal_shape(self) -> tuple[int, int]:
    return (self.longitude_nodes, self.latitude_nodes)

  @functools.cached_property
  def nodal_padding(self) -> tuple[int, int]:
    return (0, 0)

  @functools.cached_property
  def modal_axes(self) -> tuple[np.ndarray, np.ndarray]:
    m_pos = np.arange(1, self.longitude_wavenumbers)
    m_pos_neg = np.stack([m_pos, -m_pos], axis=1).ravel()
    lon_wavenumbers = np.concatenate([[0], m_pos_neg])  # [0, 1, -1, 2, -2, ...]
    tot_wavenumbers = np.arange(self.total_wavenumbers)
    return lon_wavenumbers, tot_wavenumbers

  @functools.cached_property
  def modal_shape(self) -> tuple[int, int]:
    return (2 * self.longitude_wavenumbers - 1, self.total_wavenumbers)

  @functools.cached_property
  def modal_padding(self) -> tuple[int, int]:
    return (0, 0)

  @functools.cached_property
  def modal_dtype(self) -> np.dtype:
    return np.dtype(np.float32)

  @functools.cached_property
  def mask(self) -> np.ndarray:
    m, l = np.meshgrid(*self.modal_axes, indexing='ij')
    return abs(m) <= l

  @functools.cached_property
  def basis(self) -> _SphericalHarmonicBasis:
    # The product of the arrays `f` and `p` gives the real normalized spherical
    # harmonic basis evaluated on a grid of longitudes λ and latitudes θ:
    #
    #   f[i, 0]      p[0     , j, l] = cₗ₀ P⁰ₗ(sin θⱼ)
    #   f[i, 2m - 1] p[2m - 1, j, l] = cₗₘ cos(m λᵢ) Pᵐₗ(sin θⱼ)
    #   f[i, 2m]     p[2m,     j, l] = cₗₘ sin(m λᵢ) Pᵐₗ(sin θⱼ)
    #
    # where the constants cₗₘ are chosen such that each function has unit L²
    # norm on the unit sphere. The longitudes λᵢ are `longitude_nodes` equally
    # spaced points in [0, 2π). The latitude nodes θⱼ are chosen such that
    # (sin θⱼ) are the Gauss-Legendre quadrature points if
    # `latitude_spacing = 'gauss'`, or θⱼ are `latitude_nodes` equally spaced
    # points if `latitude_spacing = 'equiangular'` (or
    # `'equiangular_with_poles'` for equally spaced points including points at
    # the poles).
    #
    # The shapes of the returned arrays are
    #
    #   f.shape == [longitude_nodes, (2 * longitude_wavenumbers - 1)]
    #   p.shape == [2 * longitude_wavenumbers - 1,
    #               latitude_nodes,
    #               total_wavenumbers]
    f = fourier.real_basis(
        wavenumbers=self.longitude_wavenumbers,
        nodes=self.longitude_nodes,
    )
    _, wf = fourier.quadrature_nodes(self.longitude_nodes)
    x, wp = get_latitude_nodes(self.latitude_nodes, self.latitude_spacing)
    w = wf * wp
    p = associated_legendre.evaluate(
        n_m=self.longitude_wavenumbers, n_l=self.total_wavenumbers, x=x
    )
    if self.transform_method == 'least_squares':
      p_fwd = _least_squares_legendre(p, x, wp)
      p_fwd = np.repeat(p_fwd, 2, axis=0)[1:]
    else:
      p_fwd = None
    # Each associated Legendre polynomial Pᵐₗ with m > 0 is paired with both
    # the sin and cos components of the Fourier basis. As a result, we have to
    # duplicate the rows of the associated Legendre matrix.
    p = np.repeat(p, 2, axis=0)
    # When m = 0, the associated Legendre polynomial is paired only with the
    # constant component of the Fourier matrix, so we only need one copy.
    p = p[1:]
    as_jax_arrays = (
        self.basis_as_jax_arrays
        if self.basis_as_jax_arrays is not None
        else False  # default to numpy arrays.
    )
    return _make_basis(f, p, w, p_fwd=p_fwd, as_jax_arrays=as_jax_arrays)

  def inverse_transform(self, x):
    p = self.basis.p
    f = self.basis.f
    px = jax.named_call(einsum, name='inv_legendre')('mjl,...ml->...mj', p, x)
    # note: explicitly matrix multiplication seems to be faster than using an
    # explicit FFT at the resolutions we use.
    fpx = jax.named_call(einsum, name='inv_fourier')('im,...mj->...ij', f, px)
    return fpx

  def transform(self, x):
    return self._forward_legendre(self._forward_fourier(x))

  def transform_with_longitudinal_derivative(self, x, y):
    dy = self.longitudinal_derivative(self._forward_fourier(y))
    return self._forward_legendre(self._forward_fourier(x) + dy)

  def _forward_fourier(self, x):
    return jax.named_call(einsum, name='fwd_fourier')(
        'im,...ij->...mj', self.basis.f, self.basis.w * x
    )

  def _forward_legendre(self, x):
    return jax.named_call(einsum, name='fwd_legendre')(
        'mjl,...mj->...ml', self.basis.p_fwd, x
    )

  def longitudinal_derivative(self, x: Array) -> Array:
    return fourier.real_basis_derivative(x, axis=-2)  # pyrefly: ignore[bad-argument-type]


def _round_to_multiple(x: int, multiple: int) -> int:
  return multiple * math.ceil(x / multiple)


P = jax.sharding.PartitionSpec
shmap = jax.shard_map


@jax.named_call
def _unstack_m(x: jax.Array, /, mesh: jax.sharding.Mesh | None) -> jax.Array:
  """Unstack positive and negative values of `m` along a separate dimension."""

  def unstack(x):
    shape = x.shape[:-2] + (2, x.shape[-2] // 2) + x.shape[-1:]
    return jnp.reshape(x, shape, order='F')

  if mesh is None:
    return unstack(x)

  assert x.ndim in {2, 3}, x.shape
  z = None if x.shape[0] == 1 else 'z'
  in_spec = P(z, 'x', 'y') if x.ndim == 3 else P('x', 'y')
  out_spec = P(z, None, 'x', 'y') if x.ndim == 3 else P(None, 'x', 'y')
  return shmap(unstack, mesh=mesh, in_specs=(in_spec,), out_specs=out_spec)(x)


@jax.named_call
def _stack_m(x: jax.Array, /, mesh: jax.sharding.Mesh | None) -> jax.Array:
  """Stack a separate "sign" dimension into single dimension for `m`."""

  def stack(x):
    shape = x.shape[:-3] + (-1,) + x.shape[-1:]
    return jnp.reshape(x, shape, order='F')

  if mesh is None:
    return stack(x)

  assert x.ndim in {3, 4}, x.shape
  z = None if x.shape[0] == 1 else 'z'
  in_spec = P(z, None, 'x', 'y') if x.ndim == 4 else P(None, 'x', 'y')
  out_spec = P(z, 'x', 'y') if x.ndim == 4 else P('x', 'y')
  return shmap(stack, mesh=mesh, in_specs=(in_spec,), out_specs=out_spec)(x)


@jax.named_call
def _fourier_derivative_for_real_basis_with_zero_imag(
    x: jax.Array, /, mesh: jax.sharding.Mesh | None
) -> jax.Array:
  """Calculate a Fourier basis derivative."""

  if mesh is None:
    return fourier.real_basis_derivative_with_zero_imag(x, axis=-2)

  # FastHarmonicsWithZeroImage always pads longitudinal frequencies by a
  # multiple of two times the number of X shards, so we can safely differentiate
  # without any distributed communication.

  def differentiate(u):
    axis = -2
    frequency_offset = u.shape[axis] // 2 * lax.axis_index('x')
    return fourier.real_basis_derivative_with_zero_imag(
        u, axis, frequency_offset
    )

  assert x.ndim in {2, 3}, x.shape
  z = None if x.shape[0] == 1 else 'z'
  spec = P(z, 'x', 'y') if x.ndim == 3 else P('x', 'y')
  # TODO(shoyer): understand why this bogus check_rep=False is necessary to
  # avoid crashing
  return shmap(
      differentiate,
      mesh=mesh,
      in_specs=(spec,),
      out_specs=spec,
      check_vma=False,
  )(x)


def _transform_einsum(
    subscripts: str,
    lhs: np.ndarray | jax.Array,
    rhs: jax.Array,
    mesh: jax.sharding.Mesh | None,
    reverse_einsum_arg_order: bool | None,
    precision: jax.lax.PrecisionLike,
) -> jax.Array:
  """einsum for calculating Fourier and Legendre transforms."""
  precision = jax_numpy_utils.resolve_dot_precision(
      precision, lhs, rhs, float32_algorithm=FAST_TRANSFORM_DOT_ALGORITHM
  )
  if mesh is None:
    return jnp.einsum(subscripts, lhs, rhs, precision=precision)

  out_ndim = len(
      jax.eval_shape(functools.partial(jnp.einsum, subscripts), lhs, rhs).shape
  )
  in_subscripts, _ = subscripts.split('->')
  _, rhs_subscripts = in_subscripts.split(',')

  if rhs.ndim == len(rhs_subscripts.replace('...', '')):
    # no ellipsis dimensions
    subscripts = subscripts.replace('...', '')
    in_spec = P(None, 'x', 'y') if rhs.ndim == 3 else P('x', 'y')
    out_spec = P(None, 'x', 'y') if out_ndim == 3 else P('x', 'y')
  elif rhs.ndim == len(rhs_subscripts.replace('...', 'z')):
    # one ellipsis dimension, for 'z'
    subscripts = subscripts.replace('...', 'z')
    z = None if rhs.shape[0] == 1 else 'z'
    in_spec = P(z, None, 'x', 'y') if rhs.ndim == 4 else P(z, 'x', 'y')
    out_spec = P(z, None, 'x', 'y') if out_ndim == 4 else P(z, 'x', 'y')
  else:
    raise ValueError(
        'only 0 or 1 dimensions supported for ... when using a mesh:'
        f' {subscripts}'
    )

  return jax_numpy_utils.sharded_einsum(
      subscripts,
      lhs,
      rhs,
      mesh=mesh,
      rhs_spec=in_spec,
      out_spec=out_spec,
      reverse_arg_order=bool(reverse_einsum_arg_order),
      precision=precision,
  )


def has_spatial_sharding(mesh: jax.sharding.Mesh | None) -> bool:
  """Whether `mesh` splits a spatial axis ('z', 'x' or 'y') across devices.

  A mesh may be attached for another reason, e.g. with a 'batch' or 'ensemble'
  axis and every spatial axis of size 1. Code that asks whether the model
  itself is parallelized should use this rather than `mesh is not None`.

  Args:
    mesh: an SPMD mesh, or None.

  Returns:
    True if `mesh` has a spatial axis with more than one shard.
  """
  return mesh is not None and any(
      mesh.shape[axis] > 1 for axis in 'zxy' if axis in mesh.axis_names
  )


@dataclasses.dataclass(frozen=True)
class FastSphericalHarmonics(SphericalHarmonics):
  """Fast implementation of spherical harmonic transformation.

  No stability guarantees are made about the shapes of arrays in the modal
  representation.

  Currently uses an extra imaginary term for m=-0. This can be more efficient
  because the array of Legendre transform coefficients is the same for positive
  and negative coefficients, so this halves the size of the `p` array on the
  MXU.

  This version of spherical harmonics also supports model parallelism, if
  `spmd_mesh` is provided. The additional optional arguments allow for low-level
  control of how the transforms are implemented.

  `base_shape_multiple` (by default 8 with model parallelism, else 1) is the
  multiple, per shard, to which the modal shape is padded.
  `nodal_shape_multiple` is the same for the nodal shape and defaults to
  `base_shape_multiple`. Pass `nodal_shape_multiple=1` for a sharded grid with
  no nodal padding beyond what the shard counts require: `fourier_method='fft'`
  needs that in longitude, and the semi-Lagrangian interpolation needs it in
  latitude to exchange halos between neighbouring shards instead of gathering
  the whole axis (see `semi_lagrangian`).

  With `transpose_levels=True`, a sharded field is redistributed for each
  transform so that every device holds some of the levels at all longitudes and
  latitudes, like the transpositions of ECMWF's IFS. The transform then needs no
  communication, where otherwise partial sums travel around the 'x' and 'y'
  shards. Fields should have several levels per device. This is efficient if at
  most one of the 'x' and 'y' axes is sharded; if both are, XLA replicates the
  fields to change their sharding. By default, it is used if only 'y' is
  sharded, over at least 4 devices and with at most 32 zonal wavenumbers per
  device. With fewer devices, partial sums are faster.
  """

  spmd_mesh: jax.sharding.Mesh | None = None
  base_shape_multiple: int | None = None
  reverse_einsum_arg_order: bool | None = None
  stacked_fourier_transforms: bool | None = None
  transform_precision: jax.lax.PrecisionLike = None
  fourier_method: Literal['matmul', 'fft'] | None = None
  nodal_shape_multiple: int | None = dataclasses.field(
      default=None, kw_only=True
  )
  transpose_levels: bool | None = dataclasses.field(default=None, kw_only=True)

  def __post_init__(self):
    super().__post_init__()
    model_parallelism = has_spatial_sharding(self.spmd_mesh)

    if self.base_shape_multiple is None:
      shape_multiple = 8 if model_parallelism else 1
      object.__setattr__(self, 'base_shape_multiple', shape_multiple)

    if self.nodal_shape_multiple is None:
      # By default the nodal grid is padded like the modal one.
      object.__setattr__(
          self, 'nodal_shape_multiple', self.base_shape_multiple
      )

    if self.reverse_einsum_arg_order is None:
      object.__setattr__(self, 'reverse_einsum_arg_order', model_parallelism)

    if self.transpose_levels is None:
      shards = dict(self.spmd_mesh.shape) if self.spmd_mesh is not None else {}
      transpose = (
          shards.get('y', 1) >= max(4, self.longitude_wavenumbers / 32)
          and shards.get('x', 1) == shards.get('z', 1) == 1
      )
      object.__setattr__(self, 'transpose_levels', transpose)

    if self.fourier_method is not None and self.fourier_method not in (
        'matmul', 'fft'):
      raise ValueError(f'unknown {self.fourier_method=}')

    if self.stacked_fourier_transforms is None and (
        self.fourier_method is None or self.fourier_method == 'matmul'):
      # it's faster to avoid explicitly stacking outputs from Fourier
      # transforms, but only if we don't have to do additional multiplications
      # on the MXU.
      unstacked_matmuls = math.ceil(self.longitude_wavenumbers / 128)
      stacked_matmuls = 2 * math.ceil(self.longitude_wavenumbers / 256)
      stack = stacked_matmuls <= unstacked_matmuls
      object.__setattr__(self, 'stacked_fourier_transforms', stack)

  @functools.cached_property
  def resolved_fourier_method(self) -> str:
    """Lazily resolves the fourier_method to a concrete value.

    This avoids calling jax.default_backend() at class instantiation time,
    which is important when instances are created at module scope (e.g.
    jax.default_backend() cannot be called before the full environment is
    initialized in google3).
    """
    if self.fourier_method is not None:
      method = self.fourier_method
    else:
      # cuFFT wins over the explicit DFT matmul on GPU; on TPU the matmul is
      # ~3x faster (measured at T170 on A100/H100 vs TPU v5e).
      method = (
          'fft'
          if (self.spmd_mesh is None
              and jax.default_backend() == 'gpu'
              and self.nodal_padding[0] == 0)
          else 'matmul'
      )

    model_parallelism = has_spatial_sharding(self.spmd_mesh)
    if method == 'fft' and model_parallelism and not self.transpose_levels:
      raise NotImplementedError(
          'fourier_method="fft" does not support model parallelism without '
          'transpose_levels=True'
      )
    if method == 'fft':
      if self.stacked_fourier_transforms:
        raise ValueError(
            'stacked_fourier_transforms=True is incompatible with '
            'fourier_method="fft". If you want to use FFT-based Fourier '
            'transforms, set fourier_method="fft" explicitly instead of '
            'relying on default backend detection.'
        )
    if method == 'fft' and self.nodal_padding[0]:
      raise ValueError(
          'fourier_method="fft" does not support nodal padding in longitude; '
          f'got {self.nodal_padding[0]=} from {self.nodal_shape_multiple=}'
      )
    return method

  @functools.cached_property
  def nodal_limits(self) -> tuple[int, int]:
    return (self.longitude_nodes, self.latitude_nodes)

  @functools.cached_property
  def modal_limits(self) -> tuple[int, int]:
    return (2 * self.longitude_wavenumbers, self.total_wavenumbers)

  def _mesh_shape(self) -> tuple[int, int]:
    if self.spmd_mesh is not None:
      return (self.spmd_mesh.shape['x'], self.spmd_mesh.shape['y'])
    else:
      return (1, 1)

  @functools.cached_property
  def nodal_shape(self) -> tuple[int, int]:
    base = self.nodal_shape_multiple or 1
    x_shards, y_shards = self._mesh_shape()
    shape_multiples = (base * x_shards, base * y_shards)
    return tuple(map(_round_to_multiple, self.nodal_limits, shape_multiples))  # pyrefly: ignore[bad-return]

  @functools.cached_property
  def modal_shape(self) -> tuple[int, int]:
    base = self.base_shape_multiple or 1
    x_shards, y_shards = self._mesh_shape()
    # twice the padding for x to handle positive and negative m when unstacked
    shape_multiples = (2 * base * x_shards, base * y_shards)
    return tuple(map(_round_to_multiple, self.modal_limits, shape_multiples))  # pyrefly: ignore[bad-return]

  @functools.cached_property
  def nodal_padding(self) -> tuple[int, int]:
    return tuple(x - y for x, y in zip(self.nodal_shape, self.nodal_limits))  # pyrefly: ignore[bad-return]

  @functools.cached_property
  def modal_padding(self) -> tuple[int, int]:
    return tuple(x - y for x, y in zip(self.modal_shape, self.modal_limits))  # pyrefly: ignore[bad-return]

  @functools.cached_property
  def nodal_axes(self) -> tuple[np.ndarray, np.ndarray]:
    nodal_pad_x, nodal_pad_y = self.nodal_padding
    longitude, _ = fourier.quadrature_nodes(self.longitude_nodes)
    longitude = np.pad(longitude, [(0, nodal_pad_x)])
    sin_latitude, _ = get_latitude_nodes(
        self.latitude_nodes, self.latitude_spacing
    )
    sin_latitude = np.pad(sin_latitude, [(0, nodal_pad_y)])
    return longitude, sin_latitude

  @functools.cached_property
  def modal_axes(self) -> tuple[np.ndarray, np.ndarray]:
    modal_pad_x, modal_pad_y = self.modal_padding
    m_pos = np.arange(1, self.longitude_wavenumbers)
    m_pos_neg = np.stack([m_pos, -m_pos], axis=1).ravel()
    lon_wavenumbers = np.pad(
        np.concatenate([[0, 0], m_pos_neg]), [(0, modal_pad_x)]
    )
    tot_wavenumbers = np.pad(
        np.arange(self.total_wavenumbers), [(0, modal_pad_y)]
    )
    return lon_wavenumbers, tot_wavenumbers

  @functools.cached_property
  def modal_dtype(self) -> np.dtype:
    return np.dtype(np.float32)

  @functools.cached_property
  def mask(self) -> np.ndarray:
    m, l = np.meshgrid(*self.modal_axes, indexing='ij')
    i, j = np.meshgrid(*(np.arange(s) for s in self.modal_shape), indexing='ij')
    i_lim, j_lim = self.modal_limits
    return (abs(m) <= l) & (i != 1) & (i < i_lim) & (j < j_lim)

  @functools.cached_property
  def basis(self) -> _SphericalHarmonicBasis:
    # The product of the arrays `f` and `p` gives the real normalized spherical
    # harmonic basis evaluated on a grid of longitudes λ and latitudes θ:
    #
    #   f[i, 2m    ]  p[2m,     j, l] = cₗₘ cos(m λᵢ) Pᵐₗ(sin θⱼ)
    #   f[i, 2m + 1]  p[2m + 1, j, l] = cₗₘ sin(m λᵢ) Pᵐₗ(sin θⱼ)
    #
    # where the constants cₗₘ are chosen such that each function has unit L²
    # norm on the unit sphere. The longitudes λᵢ are `longitude_nodes` equally
    # spaced points in [0, 2π). The latitude nodes θⱼ are chosen such that
    # (sin θⱼ) are the Gauss-Legendre quadrature points if
    # `latitude_spacing = 'gauss'`, or θⱼ are `latitude_nodes` equally spaced
    # points if `latitude_spacing = 'equiangular'` (or
    # `'equiangular_with_poles'` for equally spaced points including points at
    # the poles).
    #
    # The shapes of the returned arrays are
    #
    #   f.shape == (longitude_nodes, 2*longitude_wavenumbers)
    #   p.shape == (2*longitude_wavenumbers, latitude_nodes, total_wavenumbers)
    nodal_pad_x, nodal_pad_y = self.nodal_padding
    modal_pad_x, modal_pad_y = self.modal_padding

    if self.resolved_fourier_method == 'fft':
      f = None  # the FFT path never uses the explicit Fourier matrix
    else:
      f = fourier.real_basis_with_zero_imag(
          wavenumbers=self.longitude_wavenumbers,
          nodes=self.longitude_nodes,
      )
      f = np.pad(f, [(0, nodal_pad_x), (0, modal_pad_x)])
      if self.stacked_fourier_transforms:
        f = np.reshape(f, (-1, 2, f.shape[-1] // 2), order='F')

    _, wf = fourier.quadrature_nodes(self.longitude_nodes)
    x, wp = get_latitude_nodes(self.latitude_nodes, self.latitude_spacing)
    w = wf * wp
    w = np.pad(w, [(0, nodal_pad_y)])

    p = associated_legendre.evaluate(
        n_m=self.longitude_wavenumbers, n_l=self.total_wavenumbers, x=x
    )
    pad_width = [(0, modal_pad_x // 2), (0, nodal_pad_y), (0, modal_pad_y)]
    if self.transform_method == 'least_squares':
      p_fwd = _least_squares_legendre(p, x, wp)
      p_fwd = np.pad(p_fwd, pad_width)
    else:
      p_fwd = None
    p = np.pad(p, pad_width)

    as_jax_arrays = (
        self.basis_as_jax_arrays
        if self.basis_as_jax_arrays is not None
        else False
    )
    return _make_basis(f, p, w, p_fwd=p_fwd, as_jax_arrays=as_jax_arrays)

  @functools.cached_property
  def _fft_forward_scale(self) -> jax.Array:
    """Per-(wavenumber, latitude) scale mapping rfft output to the real basis.

    In the "unstacked" modal representation, the cos/sin coefficient pair for
    wavenumber m equals (Re, -Im) of the complex rfft coefficient, up to the
    normalization of the real basis functions (unit L² norm on [0, 2π],
    matching `fourier.real_basis_with_zero_imag`). The per-latitude
    quadrature weights commute with the Fourier transform over longitude, so
    they are folded in here — a (num_m, latitudes) constant — rather than
    spent on a separate elementwise pass over nodal data.
    """
    num_m = self.modal_shape[0] // 2
    m = np.arange(num_m)[:, np.newaxis]
    scale = np.where(m == 0, 1 / np.sqrt(2 * np.pi), 1 / np.sqrt(np.pi))
    # structural zeros for padded wavenumber columns
    scale = np.where(m < self.longitude_wavenumbers, scale, 0.0)
    with jax.ensure_compile_time_eval():
      return jnp.asarray((scale * self.basis.w).astype(np.float32))

  @functools.cached_property
  def _fft_inverse_scale(self) -> jax.Array:
    """Per-wavenumber scale mapping the real basis to irfft input."""
    num_m = self.modal_shape[0] // 2
    m = np.arange(num_m)[:, np.newaxis]
    nodes = self.longitude_nodes
    scale = np.where(
        m == 0, nodes / np.sqrt(2 * np.pi), nodes / (2 * np.sqrt(np.pi))
    )
    with jax.ensure_compile_time_eval():
      return jnp.asarray(scale.astype(np.float32))

  def _fourier_fft(self, x: jax.Array) -> jax.Array:
    """Forward Fourier transform via FFT, to the unstacked representation."""
    num_m = self.modal_shape[0] // 2
    scale = self._fft_forward_scale
    with jax.named_scope('fwd_fourier_fft'):
      freqs = jnp.fft.rfft(x, axis=-2)[..., :num_m, :]
      return jnp.stack(
          [scale * freqs.real, -scale * freqs.imag], axis=-3
      ).astype(x.dtype)

  def _inverse_fourier_fft(self, x: jax.Array) -> jax.Array:
    """Inverse Fourier transform via FFT, from the unstacked representation."""
    scale = self._fft_inverse_scale
    with jax.named_scope('inv_fourier_fft'):
      coefficients = jax.lax.complex(
          scale * x[..., 0, :, :], -scale * x[..., 1, :, :]
      )
      return jnp.fft.irfft(
          coefficients, n=self.longitude_nodes, axis=-2
      ).astype(x.dtype)

  def _transpose_levels(
      self, transform: Callable[..., jax.Array], *xs: jax.Array
  ) -> jax.Array:
    """Applies an unsharded transform with the levels split over all devices."""
    mesh = self.spmd_mesh

    def redistribute(x, source, target):
      # Pinning both layouts makes XLA exchange data exactly here. With only
      # `target`, it would also use that layout for the computations before, and
      # exchange each of their inputs.
      for spec in (source, target):
        sharding = jax.sharding.NamedSharding(mesh, spec)
        x = jax.lax.with_sharding_constraint(x, sharding)
      return x

    x = xs[0]
    if x.ndim == 2 or x.shape[0] == 1:  # Every device transforms the field.
      surface = P(*(None,) * (x.ndim - 2), 'x', 'y')
      xs = [redistribute(x, surface, P()) for x in xs]
      y = transform(*xs, None)
      return redistribute(y, P(), surface)

    levels = x.shape[0]
    axes = ('z', 'x', 'y') if 'z' in mesh.axis_names else ('x', 'y')
    padding = _round_to_multiple(levels, mesh.size) - levels
    split_space = P('z' if 'z' in axes else None, 'x', 'y')
    split_levels = P(axes, None, None)
    xs = [jnp.pad(x, [(0, padding), (0, 0), (0, 0)]) for x in xs]
    xs = [redistribute(x, split_space, split_levels) for x in xs]
    y = transform(*xs, None)
    y = redistribute(y, split_levels, split_space)
    return jax.lax.slice_in_dim(y, 0, levels, axis=0) if padding else y

  def inverse_transform(self, x):
    if self.transpose_levels and self.spmd_mesh is not None:
      return self._transpose_levels(self._inverse_transform, x)
    return self._inverse_transform(x, self.spmd_mesh)

  def _inverse_transform(self, x, mesh):
    p = self.basis.p
    einsum_args = (self.reverse_einsum_arg_order, self.transform_precision)

    # TODO(shoyer): consider supporting a "stacked" modal representation with
    # positive & negative values of `m` separated. This would allow for omitting
    # this call to _unstack_m().
    x = _unstack_m(x, mesh)
    x = jax.named_call(_transform_einsum, name='inv_legendre')(
        'mjl,...sml->...smj', p, x, mesh, *einsum_args
    )
    if self.resolved_fourier_method == 'fft':
      x = self._inverse_fourier_fft(x)
    elif self.stacked_fourier_transforms:
      # note: on TPU, explicit matrix multiplication seems to be faster than
      # using an explicit FFT at the resolutions we use.
      x = jax.named_call(_transform_einsum, name='inv_fourier')(
          'ism,...smj->...ij', self.basis.f, x, mesh, *einsum_args
      )
    else:
      x = _stack_m(x, mesh)
      x = jax.named_call(_transform_einsum, name='inv_fourier')(
          'im,...mj->...ij', self.basis.f, x, mesh, *einsum_args
      )
    return x

  def transform(self, x):
    if self.transpose_levels and self.spmd_mesh is not None:
      return self._transpose_levels(self._transform, x)
    return self._transform(x, self.spmd_mesh)

  def _transform(self, x, mesh):
    return self._forward_legendre(self._forward_fourier(x, mesh), mesh)

  def transform_with_longitudinal_derivative(self, x, y):
    if self.transpose_levels and self.spmd_mesh is not None:
      return self._transpose_levels(self._transform_with_derivative, x, y)
    return self._transform_with_derivative(x, y, self.spmd_mesh)

  def _transform_with_derivative(self, x, y, mesh):
    dy = _stack_m(self._forward_fourier(y, mesh), mesh)
    dy = _unstack_m(
        _fourier_derivative_for_real_basis_with_zero_imag(dy, mesh), mesh
    )
    return self._forward_legendre(self._forward_fourier(x, mesh) + dy, mesh)

  def _forward_fourier(self, x, mesh):
    """Returns Fourier coefficients with a separate dimension for the sign."""
    einsum_args = (self.reverse_einsum_arg_order, self.transform_precision)

    if self.resolved_fourier_method == 'fft':
      # quadrature weights are folded into the forward FFT scale
      return self._fourier_fft(x)
    x = self.basis.w * x
    if self.stacked_fourier_transforms:
      return jax.named_call(_transform_einsum, name='fwd_fourier')(
          'ism,...ij->...smj', self.basis.f, x, mesh, *einsum_args
      )
    x = jax.named_call(_transform_einsum, name='fwd_fourier')(
        'im,...ij->...mj', self.basis.f, x, mesh, *einsum_args
    )
    return _unstack_m(x, mesh)

  def _forward_legendre(self, x, mesh):
    einsum_args = (self.reverse_einsum_arg_order, self.transform_precision)
    x = jax.named_call(_transform_einsum, name='fwd_legendre')(
        'mjl,...smj->...sml', self.basis.p_fwd, x, mesh, *einsum_args
    )
    return _stack_m(x, mesh)

  def longitudinal_derivative(self, x: Array) -> Array:
    return _fourier_derivative_for_real_basis_with_zero_imag(x, self.spmd_mesh)


@dataclasses.dataclass(frozen=True)
class RealSphericalHarmonicsWithZeroImag(FastSphericalHarmonics):
  """Deprecated alias for `FastSphericalHarmonics`."""


def _vertical_pad(
    field: jax.Array, mesh: jax.sharding.Mesh | None
) -> tuple[jax.Array, int | None]:
  if field.ndim < 3 or field.shape[0] == 1 or mesh is None:
    return field, None
  assert field.ndim == 3, field.shape
  z_multiple = mesh.shape['z']
  z_padding = _round_to_multiple(field.shape[0], z_multiple) - field.shape[0]
  return jnp.pad(field, [(0, z_padding), (0, 0), (0, 0)]), z_padding


def _vertical_crop(field: jax.Array, padding: int | None) -> jax.Array:
  if not padding:
    return field
  assert field.ndim == 3, field.shape
  return jax.lax.slice_in_dim(field, 0, -padding, axis=0)


def _with_vertical_padding(
    f: Callable[[jax.Array], jax.Array], mesh: jax.sharding.Mesh | None
) -> Callable[[jax.Array], jax.Array]:
  """Apply a function with vertical padding on a mesh.

  This is useful for implementing sharded Grid operations even the case where
  the z dimension has some irregular size (e.g., the 37 pressure levels for
  ERA5).

  Args:
    f: function to apply on padded data.
    mesh: SPMD mesh.

  Returns:
    Function that can be applied to non-padded arrays.
  """

  def g(x):
    x, padding = _vertical_pad(x, mesh)
    return _vertical_crop(f(x), padding)

  return g


SPHERICAL_HARMONICS_IMPL_KEY = 'spherical_harmonics_impl'
SPMD_MESH_KEY = 'spmd_mesh'


SphericalHarmonicsImpl = Callable[..., SphericalHarmonics]


@dataclasses.dataclass(frozen=True)
class Grid:
  """A class that represents real-space and spectral grids over the sphere.

  The number of wavenumbers and nodes is entirely flexible, although in practice
  one should use one of the established conventions used by the constructors
  below. Typically both wavenumbers and nodes should be specified, unless you
  only need operations in real or spectral space.

  Attributes:
    longitude_wavenumbers: the maximum (exclusive) wavenumber in the
      longitudinal direction. Indexes along longitudinal wavenumber are
      typically denoted by `m`. Must satisfy `longitude_wavenumbers <=
      total_wavenumbers`.
    total_wavenumbers: the maximum (exclusive) sum of the latitudinal and
      longitudinal wavenumbers. Indices along total wavenumber are typically
      denoted by `l`. Must satisfy `longitude_wavenumbers <= total_wavenumbers`.
    longitude_nodes: the number of nodes in the longitudinal direction. The
      selected nodes will be the equally spaced points in [0, 2π) incremented by
      longitude_offset.
    latitude_nodes: the number of nodes in the latitudinal direction. The
      selected nodes will be the Gauss-Legendre quadrature points.
    latitude_spacing: a string indicating the spacing of latitude nodes. If
      'gauss' is passed, then Gauss-Legendre nodes are used. If 'equiangular' or
      'equiangular_with_poles' is passed, then the nodes are equally spaced in
      latitude (without or with points at the poles, respectively).
    longitude_offset: the value of the first longitude node, in radians.
    radius: radius of the sphere. If `None` a default value of `1` is used.
    spherical_harmonics_impl: class providing an implementation of spherical
      harmonics.
    spmd_mesh: mesh to use for parallelism in the single program multiple device
      (SPMD) paradigm with distributed JAX arrays, if any. Required if using
      model parallelism.
    basis_as_jax_arrays: controls whether the Fourier / Legendre basis matrices
      are stored as ``jax.Array`` or as numpy arrays. See
      ``SphericalHarmonics.basis_as_jax_arrays`` for details. ``None`` (default)
      defers to the subclass default.
    transform_method: method used to compute forward (nodal to modal) Legendre
      transform coefficients (``'quadrature'`` or ``'least_squares'``). See
      ``SphericalHarmonics.transform_method`` for details. Defaults to
      ``'quadrature'``.
  """

  longitude_wavenumbers: int = 0
  total_wavenumbers: int = 0
  longitude_nodes: int = 0
  latitude_nodes: int = 0
  latitude_spacing: str = 'gauss'
  longitude_offset: float = 0.0
  radius: float | None = None
  spherical_harmonics_impl: SphericalHarmonicsImpl = RealSphericalHarmonics
  spmd_mesh: jax.sharding.Mesh | None = None
  basis_as_jax_arrays: bool | None = None
  transform_method: TransformMethod = 'quadrature'

  def __post_init__(self):
    if self.radius is None:
      # TODO(shoyer): consider updating this to scales.RADIUS instead
      object.__setattr__(self, 'radius', 1.0)

    if self.latitude_spacing not in LATITUDE_SPACINGS:
      raise ValueError(
          f'Unsupported `latitude_spacing` "{self.latitude_spacing}". '
          f'Supported values are: {list(LATITUDE_SPACINGS)}.'
      )

    if self.transform_method not in TRANSFORM_METHODS:
      raise ValueError(
          f'Unsupported `transform_method` "{self.transform_method}". '
          f'Supported values are: {list(TRANSFORM_METHODS)}.'
      )

    bound_keywords = getattr(self.spherical_harmonics_impl, 'keywords', None)
    if bound_keywords and 'transform_method' in bound_keywords:
      raise ValueError(
          'Pass `transform_method` directly to `Grid` instead of binding it on'
          ' `spherical_harmonics_impl`.'
      )

    if self.spmd_mesh is not None:
      if not {'x', 'y'} <= set(self.spmd_mesh.axis_names):
        raise ValueError(
            "mesh is missing one or more of the required axis names 'x' and "
            f"'y': {self.spmd_mesh}"
        )
      assert isinstance(self.spherical_harmonics, FastSphericalHarmonics)

  @classmethod
  def with_wavenumbers(
      cls,
      longitude_wavenumbers: int,
      dealiasing: str = 'quadratic',
      latitude_spacing: str = 'gauss',
      longitude_offset: float = 0.0,
      spherical_harmonics_impl: SphericalHarmonicsImpl = RealSphericalHarmonics,
      radius: float | None = None,
      spmd_mesh: jax.sharding.Mesh | None = None,
      transform_method: TransformMethod = 'quadrature',
  ) -> Grid:
    """Construct a `Grid` by specifying only wavenumbers."""

    # The number of nodes is chosen for de-aliasing.
    order = {'linear': 2, 'quadratic': 3, 'cubic': 4}[dealiasing]
    longitude_nodes = order * longitude_wavenumbers + 1
    latitude_nodes = math.ceil(longitude_nodes / 2)

    return cls(
        longitude_wavenumbers=longitude_wavenumbers,
        total_wavenumbers=longitude_wavenumbers + 1,
        longitude_nodes=longitude_nodes,
        latitude_nodes=latitude_nodes,
        latitude_spacing=latitude_spacing,
        longitude_offset=longitude_offset,
        spherical_harmonics_impl=spherical_harmonics_impl,
        radius=radius,
        spmd_mesh=spmd_mesh,
        transform_method=transform_method,
    )

  @classmethod
  def construct(
      cls,
      max_wavenumber: int,
      gaussian_nodes: int,
      latitude_spacing: str = 'gauss',
      longitude_offset: float = 0.0,
      radius: float | None = None,
      spherical_harmonics_impl: SphericalHarmonicsImpl = RealSphericalHarmonics,
      spmd_mesh: jax.sharding.Mesh | None = None,
      transform_method: TransformMethod = 'quadrature',
  ) -> Grid:
    """Construct a `Grid` by specifying max wavenumber & the number of nodes.

    Args:
      max_wavenumber: maximum wavenumber to resolve.
      gaussian_nodes: number of nodes on the Gaussian grid between the equator
        and a pole.
      latitude_spacing: either 'gauss' or 'equiangular'. This determines the
        spacing of nodal grid points in the latitudinal (north-south) direction.
      longitude_offset: the value of the first longitude node, in radians.
      radius: radius of the sphere. If `None` a default values of `1` is used.
      spherical_harmonics_impl: class providing an implementation of spherical
        harmonics.
      spmd_mesh: mesh to use for parallelism in the single program multiple
        device (SPMD) paradigm with distributed JAX arrays, if any. Required if
        using model parallelism.
      transform_method: method used to compute forward (nodal to modal) Legendre
        transform coefficients (`'quadrature'` or `'least_squares'`).

    Returns:
      Constructed Grid object.
    """

    return cls(
        longitude_wavenumbers=max_wavenumber + 1,
        total_wavenumbers=max_wavenumber + 2,
        longitude_nodes=4 * gaussian_nodes,
        latitude_nodes=2 * gaussian_nodes,
        latitude_spacing=latitude_spacing,
        longitude_offset=longitude_offset,
        spherical_harmonics_impl=spherical_harmonics_impl,
        radius=radius,
        spmd_mesh=spmd_mesh,
        transform_method=transform_method,
    )

  # The factory methods below return "standard" grids that appear in the
  # literature. See, e.g. https://doi.org/10.5194/tc-12-1499-2018 and
  # https://www.ecmwf.int/en/forecasts/documentation-and-support/data-spatial-coordinate-systems

  # The number in these names correspond to the maximum resolved wavenumber,
  # which is one less than the number of wavenumbers used in the Grid
  # constructor. An additional total wavenumber is added because the top
  # wavenumber is clipped from the initial state and each calculation of
  # explicit tendencies.

  # The names for these factory methods (including capilatization) are
  # standard in the literature.
  # pylint:disable=invalid-name

  # T* grids can model quadratic terms without aliasing, because the maximum
  # total wavenumber is <= 2/3 of the number of latitudinal nodes. ECMWF
  # sometimes calls these "TQ" (truncated quadratic) grids.

  @classmethod
  def T21(cls, **kwargs) -> Grid:
    return cls.construct(max_wavenumber=21, gaussian_nodes=16, **kwargs)

  @classmethod
  def T31(cls, **kwargs) -> Grid:
    return cls.construct(max_wavenumber=31, gaussian_nodes=24, **kwargs)

  @classmethod
  def T42(cls, **kwargs) -> Grid:
    return cls.construct(max_wavenumber=42, gaussian_nodes=32, **kwargs)

  @classmethod
  def T63(cls, **kwargs) -> Grid:
    return cls.construct(max_wavenumber=63, gaussian_nodes=48, **kwargs)

  @classmethod
  def T85(cls, **kwargs) -> Grid:
    return cls.construct(max_wavenumber=85, gaussian_nodes=64, **kwargs)

  @classmethod
  def T106(cls, **kwargs) -> Grid:
    return cls.construct(max_wavenumber=106, gaussian_nodes=80, **kwargs)

  @classmethod
  def T119(cls, **kwargs) -> Grid:
    return cls.construct(max_wavenumber=119, gaussian_nodes=90, **kwargs)

  @classmethod
  def T170(cls, **kwargs) -> Grid:
    return cls.construct(max_wavenumber=170, gaussian_nodes=128, **kwargs)

  @classmethod
  def T213(cls, **kwargs) -> Grid:
    return cls.construct(max_wavenumber=213, gaussian_nodes=160, **kwargs)

  @classmethod
  def T340(cls, **kwargs) -> Grid:
    return cls.construct(max_wavenumber=340, gaussian_nodes=256, **kwargs)

  @classmethod
  def T425(cls, **kwargs) -> Grid:
    return cls.construct(max_wavenumber=425, gaussian_nodes=320, **kwargs)

  # TL* grids do not truncate any frequencies, and hence can only model linear
  # terms exactly. ECMWF used "TL" (truncated linear) grids for semi-Lagrangian
  # advection (which eliminates quadratic terms) up to 2016, which it switched
  # to "cubic" grids for resolutions above TL1279:
  # https://www.ecmwf.int/sites/default/files/elibrary/2016/17262-new-grid-ifs.pdf

  @classmethod
  def TL31(cls, **kwargs) -> Grid:
    return cls.construct(max_wavenumber=31, gaussian_nodes=16, **kwargs)

  @classmethod
  def TL47(cls, **kwargs) -> Grid:
    return cls.construct(max_wavenumber=47, gaussian_nodes=24, **kwargs)

  @classmethod
  def TL63(cls, **kwargs) -> Grid:
    return cls.construct(max_wavenumber=63, gaussian_nodes=32, **kwargs)

  @classmethod
  def TL95(cls, **kwargs) -> Grid:
    return cls.construct(max_wavenumber=95, gaussian_nodes=48, **kwargs)

  @classmethod
  def TL127(cls, **kwargs) -> Grid:
    return cls.construct(max_wavenumber=127, gaussian_nodes=64, **kwargs)

  @classmethod
  def TL159(cls, **kwargs) -> Grid:
    return cls.construct(max_wavenumber=159, gaussian_nodes=80, **kwargs)

  @classmethod
  def TL179(cls, **kwargs) -> Grid:
    return cls.construct(max_wavenumber=179, gaussian_nodes=90, **kwargs)

  @classmethod
  def TL255(cls, **kwargs) -> Grid:
    return cls.construct(max_wavenumber=255, gaussian_nodes=128, **kwargs)

  @classmethod
  def TL639(cls, **kwargs) -> Grid:
    return cls.construct(max_wavenumber=639, gaussian_nodes=320, **kwargs)

  @classmethod
  def TL1279(cls, **kwargs) -> Grid:
    return cls.construct(max_wavenumber=1279, gaussian_nodes=640, **kwargs)

  # pylint:enable=invalid-name

  def asdict(self) -> dict[str, Any]:
    """Returns grid attributes as a dictionary."""
    items = dataclasses.asdict(self)
    items[SPHERICAL_HARMONICS_IMPL_KEY] = self.spherical_harmonics_impl.__name__  # pylint:disable=attribute-error
    if self.spmd_mesh is not None:
      items[SPMD_MESH_KEY] = ','.join(
          f'{k}={v}' for k, v in self.spmd_mesh.shape.items()
      )
    else:
      items[SPMD_MESH_KEY] = ''
    return items

  # pylint:disable=g-missing-from-attributes

  @functools.cached_property
  def spherical_harmonics(self) -> SphericalHarmonics:
    """Implementation of spherical harmonic transformations."""
    kwargs: dict[str, Any] = {}
    if self.spmd_mesh is not None:
      kwargs['spmd_mesh'] = self.spmd_mesh
    if self.transform_method != 'quadrature':
      kwargs['transform_method'] = self.transform_method
    return self.spherical_harmonics_impl(
        longitude_wavenumbers=self.longitude_wavenumbers,
        total_wavenumbers=self.total_wavenumbers,
        longitude_nodes=self.longitude_nodes,
        latitude_nodes=self.latitude_nodes,
        latitude_spacing=self.latitude_spacing,
        basis_as_jax_arrays=self.basis_as_jax_arrays,
        **kwargs,
    )

  @property
  def longitudes(self) -> np.ndarray:
    return self.nodal_axes[0]

  @property
  def latitudes(self) -> np.ndarray:
    return np.arcsin(self.nodal_axes[1])

  @functools.cached_property
  def nodal_axes(self) -> tuple[np.ndarray, np.ndarray]:
    """Longitude and sin(latitude) coordinates of the nodal basis."""
    lon, sin_lat = self.spherical_harmonics.nodal_axes
    return lon + self.longitude_offset, sin_lat

  @functools.cached_property
  def nodal_shape(self) -> tuple[int, int]:
    return self.spherical_harmonics.nodal_shape

  @functools.cached_property
  def nodal_padding(self) -> tuple[int, int]:
    return self.spherical_harmonics.nodal_padding

  def pad_nodal(self, x: Array) -> Array:
    """Zero-pads a nodal array that was given without the nodal padding.

    Args:
      x: array whose two trailing axes have shape `nodal_shape`, or the
        unpadded shape `(longitude_nodes, latitude_nodes)`.

    Returns:
      `x` with trailing shape `nodal_shape`: as given in the first case,
      extended with zeros over `nodal_padding` in the second.
    """
    unpadded_shape = (self.longitude_nodes, self.latitude_nodes)
    if x.shape[-2:] == self.nodal_shape:
      return x
    if x.shape[-2:] != unpadded_shape:
      raise ValueError(
          f'expected a nodal array with trailing shape {self.nodal_shape} or'
          f' {unpadded_shape}; got {x.shape}'
      )
    pad_x, pad_y = self.nodal_padding
    return jnp.pad(x, [(0, 0)] * (x.ndim - 2) + [(0, pad_x), (0, pad_y)])

  def zero_nodal_padding(self, x: Array) -> jnp.ndarray:
    """Zeros the entries of a nodal array that lie in the nodal padding.

    Nodal operations that are not transforms (e.g. interpolation) may leave
    arbitrary values at the padded nodes; this restores the zeros there.

    Args:
      x: array whose two trailing axes have shape `nodal_shape`. An array
        with any other trailing shape (e.g. values at a set of points) has
        no padding and is returned as it is.

    Returns:
      `x` with zeros at the nodes beyond `(longitude_nodes, latitude_nodes)`.
    """
    x = jnp.asarray(x)
    pad_x, pad_y = self.nodal_padding
    if (pad_x == 0 and pad_y == 0) or x.shape[-2:] != self.nodal_shape:
      return x
    nx, ny = self.nodal_shape
    valid = jnp.ones((nx, ny), dtype=bool)
    if pad_x:
      valid = valid & (jnp.arange(nx)[:, jnp.newaxis] < self.longitude_nodes)
    if pad_y:
      valid = valid & (jnp.arange(ny)[jnp.newaxis, :] < self.latitude_nodes)
    return jnp.where(valid, x, 0)

  @functools.cached_property
  def nodal_mesh(self) -> tuple[np.ndarray, np.ndarray]:
    return np.meshgrid(*self.nodal_axes, indexing='ij')

  @functools.cached_property
  def modal_axes(self) -> tuple[np.ndarray, np.ndarray]:
    """Longitudinal and total wavenumbers (m, l) of the modal basis."""
    return self.spherical_harmonics.modal_axes

  @functools.cached_property
  def modal_shape(self) -> tuple[int, int]:
    return self.spherical_harmonics.modal_shape

  @functools.cached_property
  def modal_padding(self) -> tuple[int, int]:
    return self.spherical_harmonics.modal_padding

  @functools.cached_property
  def mask(self) -> np.ndarray:
    """Modal mask."""
    return self.spherical_harmonics.mask

  @functools.cached_property
  def modal_mesh(self) -> tuple[np.ndarray, np.ndarray]:
    """Mesh of longitudinal and total wavenumbers (m, l) for the modal basis."""
    return np.meshgrid(*self.spherical_harmonics.modal_axes, indexing='ij')

  @functools.cached_property
  def cos_lat(self) -> jnp.ndarray:
    _, sin_lat = self.nodal_axes
    return np.sqrt(1 - sin_lat**2)  # pyrefly: ignore[bad-return]

  @functools.cached_property
  def sec2_lat(self) -> jnp.ndarray:
    _, sin_lat = self.nodal_axes
    return 1 / (1 - sin_lat**2)  # pytype: disable=bad-return-type  # jnp-array

  @functools.cached_property
  def laplacian_eigenvalues(self) -> np.ndarray:
    _, l = self.modal_axes
    return -l * (l + 1) / (self.radius**2)  # pyrefly: ignore[unsupported-operation]

  # pylint:enable=g-missing-from-attributes

  @jax.named_call
  def to_nodal(self, x: typing.Pytree) -> typing.Pytree:
    """Maps `x` from a modal to nodal representation."""
    f = _with_vertical_padding(
        self.spherical_harmonics.inverse_transform, self.spmd_mesh
    )
    return pytree_utils.tree_map_over_nonscalars(f, x)  # pyrefly: ignore[bad-argument-type]

  @jax.named_call
  def to_modal(self, z: typing.Pytree) -> typing.Pytree:
    """Maps `x` from a nodal to modal representation."""
    f = _with_vertical_padding(
        self.spherical_harmonics.transform, self.spmd_mesh
    )
    return pytree_utils.tree_map_over_nonscalars(f, z)  # pyrefly: ignore[bad-argument-type]

  @jax.named_call
  def to_modal_with_longitudinal_derivative(self, x: Array, y: Array) -> Array:
    """Returns `to_modal(x) + d_dlon(to_modal(y))`, but faster."""
    x, padding = _vertical_pad(x, self.spmd_mesh)
    y, _ = _vertical_pad(y, self.spmd_mesh)
    transform = self.spherical_harmonics.transform_with_longitudinal_derivative
    return _vertical_crop(transform(x, y), padding)

  @jax.named_call
  def laplacian(self, x: Array) -> jnp.ndarray:
    """Computes `∇²(x)` in the spectral basis."""
    return x * self.laplacian_eigenvalues

  @jax.named_call
  def inverse_laplacian(self, x: Array) -> jnp.ndarray:
    """Computes `(∇²)⁻¹(x)` in the spectral basis."""
    with np.errstate(divide='ignore', invalid='ignore'):
      inverse_eigenvalues = 1 / self.laplacian_eigenvalues
    inverse_eigenvalues[0] = 0
    inverse_eigenvalues[self.total_wavenumbers :] = 0
    assert not np.isnan(inverse_eigenvalues).any()
    return x * inverse_eigenvalues  # pyrefly: ignore[bad-return]

  @jax.named_call
  def clip_wavenumbers(self, x: typing.Pytree, n: int = 1) -> typing.Pytree:
    """Zeros out the highest `n` total wavenumbers."""
    if n <= 0:
      raise ValueError(f'`n` must be >= 0; got {n}.')

    def clip(x):
      # Multiplication by the mask is significantly faster than directly using
      # `x.at[..., -n:].set(0)`
      num_zeros = n + self.modal_padding[-1]
      mask = jnp.ones(self.modal_shape[-1], x.dtype).at[-num_zeros:].set(0)
      return x * mask

    return pytree_utils.tree_map_over_nonscalars(clip, x)

  @functools.cached_property
  def _derivative_recurrence_weights(self) -> tuple[np.ndarray, np.ndarray]:
    m, l = self.modal_mesh
    a = np.sqrt(self.mask * (l**2 - m**2) / (4 * l**2 - 1))
    a[:, 0] = 0
    b = np.sqrt(self.mask * ((l + 1) ** 2 - m**2) / (4 * (l + 1) ** 2 - 1))
    b[:, -1] = 0
    return a, b

  @jax.named_call
  def d_dlon(self, x: Array) -> Array:
    """Computes `∂x/∂λ` where λ denotes longitude."""
    return _with_vertical_padding(
        self.spherical_harmonics.longitudinal_derivative, self.spmd_mesh  # pyrefly: ignore[bad-argument-type]
    )(x)  # pyrefly: ignore[bad-argument-type]

  @jax.named_call
  def cos_lat_d_dlat(self, x: Array) -> Array:
    """Computes `cosθ ∂x/∂θ`, where θ denotes latitude.

    Args:
      x: input field in the spectral basis.

    Returns:
      `cosθ ∂x/∂θ` with potential numerical artifact in the highest wavenumber.
    """
    _, l = self.modal_mesh
    a, b = self._derivative_recurrence_weights
    x_lm1 = jax_numpy_utils.shift(((l + 1) * a) * x, -1, axis=-1)
    x_lp1 = jax_numpy_utils.shift((-l * b) * x, +1, axis=-1)
    return x_lm1 + x_lp1

  @jax.named_call
  def sec_lat_d_dlat_cos2(self, x: Array) -> Array:
    """Computes `secθ ∂/∂θ(cos²θ x)`, where θ denotes latitude."""
    _, l = self.modal_mesh
    a, b = self._derivative_recurrence_weights
    x_lm1 = jax_numpy_utils.shift(((l - 1) * a) * x, -1, axis=-1)
    x_lp1 = jax_numpy_utils.shift((-(l + 2) * b) * x, +1, axis=-1)
    return x_lm1 + x_lp1

  @jax.named_call
  def cos_lat_grad(self, x: Array, clip: bool = True) -> Array:
    """Computes `cosθ ∇(x)` where θ denotes latitude."""
    # we clip the last wavenumber to remove numerical artifacts in d_dlat.
    raw = self.d_dlon(x) / self.radius, self.cos_lat_d_dlat(x) / self.radius
    if clip:
      return self.clip_wavenumbers(raw)
    return raw  # pytype: disable=bad-return-type  # jnp-array

  @jax.named_call
  def k_cross(self, v: ArrayOrArrayTuple) -> Array:
    """Computes `k ✕ v`,  where k is the normal unit vector."""
    return -v[1], v[0]  # pytype: disable=bad-return-type  # jnp-array

  @jax.named_call
  def div_cos_lat(
      self,
      v: ArrayOrArrayTuple,
      clip: bool = True,
  ) -> Array:
    """Computes `∇ · (v cosθ)` where θ denotes latitude."""
    raw = (self.d_dlon(v[0]) + self.sec_lat_d_dlat_cos2(v[1])) / self.radius
    if clip:
      return self.clip_wavenumbers(raw)
    return raw

  @jax.named_call
  def curl_cos_lat(
      self,
      v: ArrayOrArrayTuple,
      clip: bool = True,
  ) -> Array:
    """Computes `k · ∇ ✕ (v cosθ)` where θ denotes latitude."""
    raw = (self.d_dlon(v[1]) - self.sec_lat_d_dlat_cos2(v[0])) / self.radius
    if clip:
      return self.clip_wavenumbers(raw)
    return raw

  @property
  def quadrature_weights(self) -> np.ndarray:
    """Calculates quadrature weights in nodal space."""
    return np.broadcast_to(self.spherical_harmonics.basis.w, self.nodal_shape)

  @jax.named_call
  def integrate(self, z: Array) -> Array:
    """Approximates the integral of nodal values `z` over the sphere."""
    w = self.spherical_harmonics.basis.w * self.radius**2  # pyrefly: ignore[unsupported-operation]
    return einsum('y,...xy->...', w, z)


# In the spectral basis, a constant field of ones has this value in entry
# [0, 0]. This is a consequence of the way we normalize Legendre polynomials.
_CONSTANT_NORMALIZATION_FACTOR = 3.5449077


def add_constant(x: jnp.ndarray, c: float | Array) -> jnp.ndarray:
  """Adds the constant `c` to the array `x` in the spectral basis."""
  return x.at[..., 0, 0].add(_CONSTANT_NORMALIZATION_FACTOR * c)


@jax.named_call
def get_cos_lat_vector(
    vorticity: Array,
    divergence: Array,
    grid: Grid,
    clip: bool = True,
) -> Array:
  """Computes `v cosθ`, where θ denotes latitude."""
  stream_function = grid.inverse_laplacian(vorticity)
  velocity_potential = grid.inverse_laplacian(divergence)
  return jax.tree_util.tree_map(
      lambda x, y: x + y,
      grid.cos_lat_grad(velocity_potential, clip=clip),
      grid.k_cross(grid.cos_lat_grad(stream_function, clip=clip)),
  )


@functools.partial(jax.jit, static_argnames=('grid', 'clip'))
def uv_nodal_to_vor_div_modal(
    grid: Grid,
    u_nodal: Array,
    v_nodal: Array,
    clip: bool = True,
) -> tuple[Array, Array]:
  """Converts nodal `u, v` velocities to a modal `vort, div` representation."""
  u_over_cos_lat = grid.to_modal(u_nodal / grid.cos_lat)
  v_over_cos_lat = grid.to_modal(v_nodal / grid.cos_lat)

  vorticity = grid.curl_cos_lat((u_over_cos_lat, v_over_cos_lat), clip=clip)
  divergence = grid.div_cos_lat((u_over_cos_lat, v_over_cos_lat), clip=clip)
  return vorticity, divergence


@functools.partial(jax.jit, static_argnames=('grid', 'clip'))
def vor_div_to_uv_nodal(
    grid: Grid,
    vorticity: Array,
    divergence: Array,
    clip: bool = True,
) -> tuple[Array, Array]:
  """Converts modal `vorticity, divergence` to a nodal `u, v` representation."""
  u_cos_lat, v_cos_lat = get_cos_lat_vector(
      vorticity, divergence, grid, clip=clip
  )
  u_nodal = grid.to_nodal(u_cos_lat) / grid.cos_lat
  v_nodal = grid.to_nodal(v_cos_lat) / grid.cos_lat
  return u_nodal, v_nodal
