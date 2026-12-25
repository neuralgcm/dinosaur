# Copyright 2025 Google LLC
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
"""Double-precision checks of the primitive equations on hybrid levels.

The tests pin `PrimitiveEquationsHybrid` to the vertical discretization of
Simmons & Burridge (1981): an independent transcription of their tendencies
and the discrete total energy they conserve. Both checks compare small
residuals of large terms, so they need double precision. JAX handles the x64
flag reliably only when set once at import time, so these tests live in
their own module (see `semi_lagrangian_x64_test.py`).
"""

from absl.testing import absltest
from absl.testing import parameterized
from dinosaur import coordinate_systems
from dinosaur import hybrid_coordinates
from dinosaur import primitive_equations
from dinosaur import primitive_equations_states
from dinosaur import scales
from dinosaur import sigma_coordinates
from dinosaur import spherical_harmonic
from dinosaur import time_integration
from dinosaur import units
from dinosaur import xarray_utils
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update('jax_enable_x64', True)

FIELDS = (
    'vorticity',
    'divergence',
    'temperature_variation',
    'log_surface_pressure',
)


def simmons_burridge_reference_tendencies(
    state: primitive_equations.State,
    equation: primitive_equations.PrimitiveEquationsHybrid,
) -> primitive_equations.State:
  """Total dry tendencies on hybrid levels, written directly from S&B (1981).

  Every vertical term (interface mass flux, vertical advection, hydrostatic
  geopotential, pressure-gradient and energy-conversion terms) is evaluated
  at the actual surface pressure with no reference-state linearization, so
  the sum of the model's explicit and implicit terms must reproduce it. The
  horizontal operators and the horizontally uniform part of the
  pressure-gradient term (reference temperature at the reference surface
  pressure, applied spectrally as in the model) are shared with the model,
  so the comparison isolates the vertical discretization.
  """
  grid = equation.coords.horizontal
  physics_specs = equation.physics_specs
  R, kappa = physics_specs.R, physics_specs.kappa
  a_ref, b_ref = (
      x[:, np.newaxis, np.newaxis]
      for x in (
          equation.nondim_levels.a_boundaries,
          equation.nondim_levels.b_boundaries,
      )
  )
  spatial_levels = equation.nondim_spatial_levels
  if spatial_levels is None:
    a, b = a_ref, b_ref
    grad_a = grad_b = (0.0, 0.0)
  else:
    a, b = spatial_levels.a_boundaries, spatial_levels.b_boundaries
    grad_a = spatial_levels.cos_lat_grad_a
    grad_b = spatial_levels.cos_lat_grad_b
  # only fields that do not depend on the vertical coordinate are used
  aux = primitive_equations.compute_diagnostic_state_hybrid(
      state, equation.nondim_coords
  )
  surface_pressure = jnp.exp(grid.to_nodal(state.log_surface_pressure))

  def coefficients(p_half):
    """Returns the S&B layer coefficients for interface pressures."""
    # layer thickness, ln(p_{k+1/2} / p_{k-1/2}) and alpha_k (S&B eq. 2.10)
    dp = p_half[1:] - p_half[:-1]
    p_top = p_half[:-1]
    # The log ratio is unused for a p = 0 model top, where this adopts the
    # model's `alpha_1 = 1` convention (S&B and the IFS use ln 2 instead), so
    # the top-layer convention itself is not checked by this reference.
    safe_ratio = p_half[1:] / jnp.where(p_top > 0, p_top, 1.0)
    dlnp = jnp.where(p_top > 0, jnp.log(safe_ratio), 0.0)
    alpha = 1 - p_top / dp * dlnp
    return dp, dlnp, alpha

  def grad_log_pressure(grad_p, dp, dlnp, alpha):
    """Returns the discrete grad(ln p_k) (S&B eq. 2.11)."""
    return (dlnp * grad_p[:-1] + alpha * (grad_p[1:] - grad_p[:-1])) / dp

  dp, dlnp, alpha = coefficients(a + b * surface_pressure)
  # total cos(lat) grad(p) at interfaces
  grad_p = [
      da + surface_pressure * (db + b * grad_log_sp)
      for da, db, grad_log_sp in zip(grad_a, grad_b, aux.cos_lat_grad_log_sp)
  ]
  grad_ln_p = [grad_log_pressure(x, dp, dlnp, alpha) for x in grad_p]
  divergence = aux.divergence

  def u_dot(vector):
    return grid.sec2_lat * sum(x * y for x, y in zip(aux.cos_lat_u, vector))

  # div(v dp) per layer, its cumulative sum and the interface mass flux
  # eta_dot dp/deta (S&B eqs. 2.5-2.6).
  mass_divergence = dp * divergence + u_dot([x[1:] - x[:-1] for x in grad_p])
  cumulative = jnp.cumsum(mass_divergence, axis=0)
  total = cumulative[-1:]
  mass_flux = b * total - jnp.concatenate(
      [jnp.zeros_like(total), cumulative]
  )

  def vertical_advection(x):
    flux = mass_flux[1:-1] * (x[1:] - x[:-1])
    zero = jnp.zeros_like(flux[:1])
    padded = jnp.concatenate([zero, flux, zero])
    return -0.5 * (padded[1:] + padded[:-1]) / dp

  # omega / p (S&B eq. 2.13), thermodynamic equation
  omega_over_p = (
      u_dot(grad_ln_p)
      - (dlnp * (cumulative - mass_divergence) + alpha * mass_divergence) / dp
  )
  temperature = equation.T_ref + aux.temperature_variation
  if equation.humidity_key is None:
    virtual_temperature = heating_temperature = temperature
  else:
    # virtual temperature (less condensate) in the hydrostatic and
    # pressure-gradient terms; the moist thermodynamic equation heats with
    # the virtual temperature and the moist heat capacity.
    q = aux.tracers[equation.humidity_key]
    condensate = sum(aux.tracers[k] for k in equation.cloud_keys or ())
    gas_const_ratio = physics_specs.R_vapor / physics_specs.R
    heat_capacity_ratio = physics_specs.Cp_vapor / physics_specs.Cp
    virtual_temperature = temperature * (
        1 + (gas_const_ratio - 1) * q - condensate
    )
    heating_temperature = (
        temperature
        * (1 + (gas_const_ratio - 1) * q)
        / (1 + (heat_capacity_ratio - 1) * q)
    )
  nodal, modal = equation.horizontal_scalar_advection(
      aux.temperature_variation, aux_state=aux
  )
  temperature_tendency = (
      grid.to_modal(
          nodal
          + vertical_advection(temperature)
          + kappa * heating_temperature * omega_over_p
      )
      + modal
  )
  # hydrostatic geopotential above the surface (S&B eq. 2.9)
  t_dlnp = virtual_temperature * dlnp
  geopotential = R * (
      jnp.cumsum(t_dlnp[::-1], axis=0)[::-1]
      - t_dlnp
      + alpha * virtual_temperature
  )
  # coefficient of grad(ln ps) in the reference pressure-gradient force
  pgf_coefficient_ref = (
      R
      * equation.T_ref
      * grad_log_pressure(
          b_ref * equation.p_s_ref,
          *coefficients(a_ref + b_ref * equation.p_s_ref),
      )
  )
  # momentum equations in vector-invariant form
  sec2_lat = grid.sec2_lat
  cos_lat_u, cos_lat_v = aux.cos_lat_u
  grad_x, grad_y = aux.cos_lat_grad_log_sp
  absolute_vorticity = aux.vorticity + equation.coriolis_parameter
  pgf_x, pgf_y = (
      R * virtual_temperature * x - pgf_coefficient_ref * y
      for x, y in zip(grad_ln_p, (grad_x, grad_y))
  )
  vector_u = (
      -cos_lat_v * absolute_vorticity
      - vertical_advection(cos_lat_u)
      + pgf_x
  ) * sec2_lat
  vector_v = (
      cos_lat_u * absolute_vorticity
      - vertical_advection(cos_lat_v)
      + pgf_y
  ) * sec2_lat
  modal_vector = (grid.to_modal(vector_u), grid.to_modal(vector_v))
  kinetic_energy = (cos_lat_u**2 + cos_lat_v**2) * sec2_lat / 2
  vorticity_tendency = -grid.curl_cos_lat(modal_vector, clip=False)
  divergence_tendency = (
      -grid.div_cos_lat(modal_vector, clip=False)
      - grid.laplacian(grid.to_modal(kinetic_energy + geopotential))
      - grid.laplacian(pgf_coefficient_ref * state.log_surface_pressure)
      - physics_specs.g * grid.laplacian(equation.orography)
  )
  tendency = primitive_equations.State(
      vorticity=vorticity_tendency,  # pyrefly: ignore[unexpected-keyword]
      divergence=divergence_tendency,  # pyrefly: ignore[unexpected-keyword]
      temperature_variation=temperature_tendency,  # pyrefly: ignore[unexpected-keyword]
      log_surface_pressure=grid.to_modal(-total / surface_pressure),  # pyrefly: ignore[unexpected-keyword]
      tracers={k: jnp.zeros_like(v) for k, v in state.tracers.items()},  # pyrefly: ignore[unexpected-keyword]
  )
  return grid.clip_wavenumbers(tendency)


def total_energy_tendency(
    state: primitive_equations.State,
    tendency: primitive_equations.State,
    equation: primitive_equations.PrimitiveEquationsBase,
) -> tuple[float, float]:
  """Returns (dE/dt, E) for the total energy E = ∫ Σ_k Δp_k (K + cp T) + ps Φs.

  This is the discrete total energy that the vertical discretization of
  Simmons & Burridge (1981) conserves exactly, evaluated from the model's
  own tendencies (so no time-integration error enters).
  """
  grid = equation.coords.horizontal
  physics_specs = equation.physics_specs
  levels = equation.coords.vertical
  if isinstance(levels, hybrid_coordinates.HybridCoordinates):
    levels = equation.nondim_spatial_levels or equation.nondim_levels
    a, b = levels.a_boundaries, levels.b_boundaries
  else:
    a, b = np.zeros(levels.layers + 1), levels.boundaries
  a, b = (hybrid_coordinates.column_coefficients(x) for x in (a, b))
  da = a[1:] - a[:-1]
  db = b[1:] - b[:-1]
  u, v = spherical_harmonic.vor_div_to_uv_nodal(
      grid, state.vorticity, state.divergence, clip=False
  )
  du, dv = spherical_harmonic.vor_div_to_uv_nodal(
      grid, tendency.vorticity, tendency.divergence, clip=False
  )
  temperature = grid.to_nodal(state.temperature_variation) + equation.T_ref
  temperature_tendency = grid.to_nodal(tendency.temperature_variation)
  surface_pressure = jnp.exp(grid.to_nodal(state.log_surface_pressure))
  surface_pressure_tendency = surface_pressure * grid.to_nodal(
      tendency.log_surface_pressure
  )
  dp = da + db * surface_pressure
  cp = physics_specs.Cp
  surface_geopotential = physics_specs.g * grid.to_nodal(equation.orography)
  kinetic = (u**2 + v**2) / 2
  static = kinetic + cp * temperature
  column = (
      db * surface_pressure_tendency * static
      + dp * (u * du + v * dv + cp * temperature_tendency)
  ).sum(axis=0) + surface_pressure_tendency[0] * surface_geopotential
  energy = (dp * static).sum(axis=0) + surface_pressure[0] * surface_geopotential
  return float(grid.integrate(column)), float(grid.integrate(energy))


MOISTURE_KEYS = (
    'specific_humidity',
    'specific_cloud_liquid_water_content',
    'specific_cloud_ice_water_content',
)


def hybrid_test_state(
    coords, physics_specs, smooth_divergence=False, moist=False
):
  """A baroclinic-wave state with a mountain in ln(ps) and divergent flow.

  Args:
    coords: coordinate system.
    physics_specs: physical constants.
    smooth_divergence: if True, the added divergence is a large-scale zonally
      symmetric pattern, so that the cubic products in the energy budget are
      integrated exactly by the Gaussian quadrature; otherwise it is
      proportional to the (spectrally rich) vorticity.
    moist: if True, the state carries specific humidity and cloud tracers
      (smooth, positive, decreasing with height).

  Returns:
    A tuple (state, features) with a modal `State` whose surface pressure
    drops to ~740 hPa over a mountain at (90E, 30N).
  """
  grid = coords.horizontal
  state_fn, features = primitive_equations_states.steady_state_jw(
      coords, physics_specs
  )
  state = state_fn() + primitive_equations_states.baroclinic_perturbation_jw(
      coords, physics_specs
  )
  lon, sin_lat = grid.nodal_mesh
  lat = np.arcsin(sin_lat)
  mountain = 0.3 * np.exp(
      -((lon - np.pi / 2) ** 2 + (lat - np.pi / 6) ** 2) / 0.3**2
  )
  log_sp = grid.to_nodal(state.log_surface_pressure) - mountain
  if smooth_divergence:
    layers = coords.vertical.layers
    # mean-free (a divergence integrates to zero over the sphere), with
    # both symmetric and antisymmetric parts so that it correlates with the
    # temperature structure of the baroclinic-wave state.
    pattern = np.sin(lat) * np.cos(lat) ** 2 + (3 * np.sin(lat) ** 2 - 1) / 4
    nodal = np.stack(
        [(0.5 + k / layers) * pattern for k in range(layers)]
    )
    amplitude = physics_specs.nondimensionalize(1e-5 / scales.units.second)
    divergence = state.divergence + amplitude * grid.to_modal(nodal)
  else:
    divergence = state.divergence + 0.2 * state.vorticity
  tracers = {}
  if moist:
    layers = coords.vertical.layers
    profile = np.linspace(0.05, 1.0, layers)[:, np.newaxis, np.newaxis]
    humidity = 0.02 * profile * np.exp(-((lat / 0.5) ** 2)) * (
        1 + 0.3 * np.cos(2 * lon)
    )
    tracers = {
        'specific_humidity': grid.to_modal(humidity),
        'specific_cloud_liquid_water_content': grid.to_modal(0.1 * humidity),
        'specific_cloud_ice_water_content': grid.to_modal(0.01 * humidity),
    }
  state = state.replace(
      log_surface_pressure=grid.to_modal(log_sp),
      divergence=divergence,
      tracers=tracers,
  )
  return grid.clip_wavenumbers(state), features


def relative_error(actual, expected):
  actual, expected = np.asarray(actual), np.asarray(expected)
  return np.linalg.norm(actual - expected) / np.linalg.norm(expected)


LEVELS = dict(
    ecmwf_like=lambda: hybrid_coordinates.HybridCoordinates.ecmwf137_interpolated(
        12
    ),
    analytic=lambda: hybrid_coordinates.HybridCoordinates.analytic_levels(
        12, sigma_exponent=1.5, stretch_exponent=0.5
    ),
    sigma_like=lambda: hybrid_coordinates.HybridCoordinates.from_sigma_levels(
        sigma_coordinates.SigmaCoordinates.equidistant(12)
    ),
)


def perturbed_spatial_levels(levels, grid, amplitude=0.2):
  """Returns levels with smoothly varying relative layer thicknesses.

  Thicknesses are softmaxes at a low and a high surface pressure, which keeps
  them positive at any surface pressure in between.

  Args:
    levels: horizontally uniform levels to perturb.
    grid: horizontal grid.
    amplitude: standard deviation of the log-thickness perturbations.
  """
  low, high = 400.0, 1100.0
  p_top = levels.a_boundaries[0]

  def coefficients_fn(log_thickness_perturbation):
    def pressure_boundaries(sp):
      log_thickness = np.log(levels.layer_thickness(sp))[:, None, None]
      thickness = (sp - p_top) * jax.nn.softmax(
          log_thickness + log_thickness_perturbation, axis=0
      )
      return p_top + jnp.pad(
          jnp.cumsum(thickness, axis=0), [(1, 0), (0, 0), (0, 0)]
      )

    p_low, p_high = pressure_boundaries(low), pressure_boundaries(high)
    b = (p_high - p_low) / (high - low)
    return p_low - b * low, b

  lon, sin_lat = grid.nodal_mesh
  cos_lat = np.sqrt(1 - sin_lat**2)
  height = (np.arange(levels.layers) + 0.5)[:, None, None] / levels.layers
  perturbation = (
      np.cos(np.pi * height) * (3 * sin_lat**2 - 1) / 2
      + np.cos(2 * np.pi * height) * cos_lat**2 * np.cos(2 * lon)
      + np.sin(np.pi * height) * cos_lat * sin_lat * np.sin(lon)
  )
  modal = grid.to_modal(amplitude * perturbation / perturbation.std())
  return hybrid_coordinates.SpatialHybridLevels.from_modal_parameters(
      coefficients_fn, modal, grid
  )


class SimmonsBurridgeReferenceTest(parameterized.TestCase):

  def _equation(self, levels, moist=False, spatial=False):
    grid = spherical_harmonic.Grid.with_wavenumbers(21)
    coords = coordinate_systems.CoordinateSystem(grid, levels)
    physics_specs = units.SimUnits.from_si()
    state, features = hybrid_test_state(coords, physics_specs, moist=moist)
    moisture = (
        dict(humidity_key=MOISTURE_KEYS[0], cloud_keys=MOISTURE_KEYS[1:])
        if moist
        else {}
    )
    equation = primitive_equations.PrimitiveEquationsHybrid(
        features[xarray_utils.REF_TEMP_KEY],
        primitive_equations.truncated_modal_orography(
            features[xarray_utils.OROGRAPHY], coords
        ),
        coords,
        physics_specs,
        spatial_levels=(
            perturbed_spatial_levels(levels, grid) if spatial else None
        ),
        **moisture,
    )
    return equation, state

  @parameterized.named_parameters(
      *(dict(testcase_name=name, levels_fn=fn) for name, fn in LEVELS.items()),
      dict(
          testcase_name='ecmwf_like_moist',
          levels_fn=LEVELS['ecmwf_like'],
          moist=True,
      ),
      dict(
          testcase_name='ecmwf_like_spatial',
          levels_fn=LEVELS['ecmwf_like'],
          spatial=True,
      ),
      dict(
          testcase_name='sigma_like_spatial_moist',
          levels_fn=LEVELS['sigma_like'],
          moist=True,
          spatial=True,
      ),
  )
  def test_total_tendency_matches_reference(
      self, levels_fn, moist=False, spatial=False
  ):
    """explicit_terms + implicit_terms reproduces the S&B (1981) tendencies.

    The state has a mountain in the surface pressure (so the reference-
    pressure linearization residuals are exercised), divergent flow and a
    level-dependent reference temperature; the moist case couples humidity
    and cloud tracers to the dynamics. The spatial cases have horizontally
    varying coefficients.
    """
    equation, state = self._equation(levels_fn(), moist=moist, spatial=spatial)
    grid = equation.coords.horizontal
    expected = simmons_burridge_reference_tendencies(state, equation)
    actual = grid.clip_wavenumbers(
        equation.explicit_terms(state) + equation.implicit_terms(state)
    )
    for field in FIELDS:
      with self.subTest(field):
        self.assertLess(
            relative_error(getattr(actual, field), getattr(expected, field)),
            1e-10,
        )

  def test_implicit_terms_linearize_reference_tendency(self):
    """implicit_terms is the S&B tendency linearized about the reference state.

    About a resting atmosphere at the reference temperature and surface
    pressure, the temperature and log-surface-pressure tendencies are linear
    in the divergence up to terms quadratic in its (small) amplitude.
    """
    grid = spherical_harmonic.Grid.with_wavenumbers(21)
    levels = LEVELS['ecmwf_like']()
    coords = coordinate_systems.CoordinateSystem(grid, levels)
    physics_specs = units.SimUnits.from_si()
    reference_temperature = physics_specs.nondimensionalize(
        (220 + 60 * np.linspace(0, 1, levels.layers)) * scales.units.degK
    )
    equation = primitive_equations.PrimitiveEquationsHybrid(
        reference_temperature,
        np.zeros(grid.modal_shape),
        coords,
        physics_specs,
    )
    lon, sin_lat = grid.nodal_mesh
    pattern = np.cos(3 * lon) * (1 - sin_lat**2) * sin_lat
    nodal_divergence = np.stack(
        [(0.5 + k / levels.layers) * pattern for k in range(levels.layers)]
    )
    amplitude = 1e-6 * physics_specs.nondimensionalize(1 / scales.units.day)
    state = primitive_equations.State(
        vorticity=np.zeros(coords.modal_shape),
        divergence=amplitude * grid.to_modal(nodal_divergence),
        temperature_variation=np.zeros(coords.modal_shape),
        log_surface_pressure=grid.to_modal(
            np.full((1,) + grid.nodal_shape, np.log(equation.p_s_ref))
        ),
    )
    expected = simmons_burridge_reference_tendencies(state, equation)
    actual = equation.implicit_terms(state)
    for field in ['temperature_variation', 'log_surface_pressure']:
      with self.subTest(field):
        self.assertLess(
            relative_error(getattr(actual, field), getattr(expected, field)),
            1e-5,
        )


class VerticalMatmulMethodTest(absltest.TestCase):

  def test_sparse_matches_dense_implicit_terms(self):
    """The matrix-free ('sparse') implicit terms equal the dense ones.

    On hybrid levels the layer thickness varies with height, so the
    cumulative sums of the sparse method must weight the divergence by the
    reference layer thickness.
    """
    levels = LEVELS['ecmwf_like']()
    physics_specs = units.SimUnits.from_si()
    p_s_ref = physics_specs.nondimensionalize(1013.25 * scales.units.hPa)
    nondim_levels = hybrid_coordinates.HybridCoordinates(
        physics_specs.nondimensionalize(
            levels.a_boundaries * scales.units.hPa
        ),
        levels.b_boundaries,
    )
    reference_temperature = physics_specs.nondimensionalize(
        (220 + 60 * np.linspace(0, 1, levels.layers)) * scales.units.degK
    )
    rng = np.random.RandomState(0)
    field = rng.randn(levels.layers, 8, 4)
    with self.subTest('temperature'):
      dense, sparse = (
          primitive_equations.get_temperature_implicit_hybrid(
              field,
              nondim_levels,
              reference_temperature,
              physics_specs.kappa,
              p_s_ref,
              method=method,
          )
          for method in ('dense', 'sparse')
      )
      np.testing.assert_allclose(sparse, dense, rtol=1e-12, atol=0)
    with self.subTest('geopotential'):
      dense, sparse = (
          primitive_equations.get_geopotential_diff_hybrid(
              field, nondim_levels, physics_specs.R, p_s_ref, method=method
          )
          for method in ('dense', 'sparse')
      )
      np.testing.assert_allclose(sparse, dense, rtol=1e-12, atol=0)


class TotalEnergyConservationTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(testcase_name='sigma', levels_fn=None),
      *(dict(testcase_name='hybrid_' + name, levels_fn=fn)
        for name, fn in LEVELS.items()),
      *(dict(testcase_name='spatial_' + name, levels_fn=fn, spatial=True)
        for name, fn in LEVELS.items()),
  )
  def test_tendencies_conserve_total_energy(self, levels_fn, spatial=False):
    """The total tendencies conserve Σ_k Δp_k (K + cp T) + ps Φs.

    Both vertical discretizations (Simmons & Burridge on hybrid levels and
    the sigma-coordinate scheme) conserve this discrete total energy, and the
    spectral transform method integrates its tendency to quadrature error
    for a state whose nonlinear products are smooth, so it must nearly vanish
    (about 1e-9 per day relative to the total energy at this resolution,
    versus 1e-7 to 1e-4 for an inconsistent discretization).
    """
    grid = spherical_harmonic.Grid.with_wavenumbers(21)
    physics_specs = units.SimUnits.from_si()
    if levels_fn is None:
      coords = coordinate_systems.CoordinateSystem(
          grid, sigma_coordinates.SigmaCoordinates.equidistant(12)
      )
      equation_cls = primitive_equations.PrimitiveEquationsSigma
    else:
      coords = coordinate_systems.CoordinateSystem(grid, levels_fn())
      equation_cls = primitive_equations.PrimitiveEquationsHybrid
    state, features = hybrid_test_state(
        coords, physics_specs, smooth_divergence=True
    )
    kwargs = {}
    if spatial:
      kwargs['spatial_levels'] = perturbed_spatial_levels(
          coords.vertical, grid
      )
    equation = equation_cls(
        features[xarray_utils.REF_TEMP_KEY],
        primitive_equations.truncated_modal_orography(
            features[xarray_utils.OROGRAPHY], coords
        ),
        coords,
        physics_specs,
        **kwargs,
    )
    tendency = grid.clip_wavenumbers(
        equation.explicit_terms(state) + equation.implicit_terms(state)
    )
    energy_tendency, energy = total_energy_tendency(state, tendency, equation)
    one_day = physics_specs.nondimensionalize(1 * scales.units.day)
    self.assertLess(abs(energy_tendency) * one_day / energy, 1e-8)


class SpatialHybridLevelsTest(parameterized.TestCase):
  """Tests of the primitive equations on horizontally varying levels."""

  def setUp(self):
    super().setUp()
    self.grid = spherical_harmonic.Grid.with_wavenumbers(21)
    self.levels = LEVELS['ecmwf_like']()
    self.coords = coordinate_systems.CoordinateSystem(self.grid, self.levels)
    self.physics_specs = units.SimUnits.from_si()

  def _equation(self, features, spatial_levels=None, orography=None):
    if orography is None:
      orography = primitive_equations.truncated_modal_orography(
          features[xarray_utils.OROGRAPHY], self.coords
      )
    return primitive_equations.PrimitiveEquationsHybrid(
        features[xarray_utils.REF_TEMP_KEY],
        orography,
        self.coords,
        self.physics_specs,
        spatial_levels=spatial_levels,
    )

  def test_uniform_spatial_levels_match_hybrid_coordinates(self):
    state, features = hybrid_test_state(self.coords, self.physics_specs)
    expected = self._equation(features).explicit_terms(state)
    uniform = hybrid_coordinates.SpatialHybridLevels.from_uniform(self.levels)
    actual = self._equation(features, uniform).explicit_terms(state)
    for field in FIELDS:
      with self.subTest(field):
        self.assertLess(
            relative_error(getattr(actual, field), getattr(expected, field)),
            1e-11,
        )

  def test_resting_isothermal_atmosphere_is_steady(self):
    """Sloping levels exert no spurious pressure gradient force at rest.

    For an isothermal atmosphere over orography, the discrete geopotential and
    pressure gradient terms cancel pointwise however the levels slope.
    """
    grid, physics_specs = self.grid, self.physics_specs
    temperature = physics_specs.nondimensionalize(288 * scales.units.degK)
    lon, sin_lat = grid.nodal_mesh
    height = physics_specs.nondimensionalize(2000 * scales.units.m)
    orography = grid.to_modal(
        height * (1 - sin_lat**2) * (1 + np.cos(2 * lon)) / 2
    )
    p0 = physics_specs.nondimensionalize(1000 * scales.units.hPa)
    log_sp = (
        grid.to_modal(np.full(grid.nodal_shape, np.log(p0)))
        - physics_specs.g / (physics_specs.R * temperature) * orography
    )
    zeros = np.zeros(self.coords.modal_shape)
    state = primitive_equations.State(
        vorticity=zeros,
        divergence=zeros,
        temperature_variation=zeros,
        log_surface_pressure=log_sp[np.newaxis],
    )
    equation = self._equation(
        {
            xarray_utils.REF_TEMP_KEY: np.full(
                self.levels.layers, temperature
            )
        },
        perturbed_spatial_levels(self.levels, grid),
        orography,
    )
    tendency = grid.clip_wavenumbers(
        equation.explicit_terms(state) + equation.implicit_terms(state)
    )
    orography_tendency = np.abs(equation.orography_tendency()).max()
    np.testing.assert_allclose(
        tendency.divergence / orography_tendency, 0, atol=1e-8
    )
    for field in ('temperature_variation', 'log_surface_pressure'):
      np.testing.assert_allclose(getattr(tendency, field), 0, atol=1e-12)

  def test_gradient_with_respect_to_coefficients(self):
    """Levels can be traced, and gradients match finite differences."""
    # With the default scale, p² overflows on TPU, where float64 has the range
    # of float32, and gradients of pressure ratios are NaN.
    self.physics_specs = units.SimUnits.from_si(scale=scales.ATMOSPHERIC_SCALE)
    state, features = hybrid_test_state(self.coords, self.physics_specs)
    dt = self.physics_specs.nondimensionalize(10 * scales.units.minute)

    @jax.jit
    def loss(amplitude):
      equation = self._equation(
          features,
          perturbed_spatial_levels(self.levels, self.grid, amplitude),
      )
      step = time_integration.imex_rk_sil3(equation, dt)
      return jnp.sum(
          self.grid.to_nodal(step(state).temperature_variation) ** 2
      )

    eps = 1e-4
    expected = (loss(0.2 + eps) - loss(0.2 - eps)) / (2 * eps)
    actual = jax.grad(loss)(0.2)
    self.assertNotEqual(actual, 0)
    np.testing.assert_allclose(actual, expected, rtol=1e-5)

  def test_layer_mismatch(self):
    _, features = hybrid_test_state(self.coords, self.physics_specs)
    wrong = hybrid_coordinates.SpatialHybridLevels.from_uniform(
        hybrid_coordinates.HybridCoordinates.analytic_levels(8)
    )
    with self.assertRaisesRegex(ValueError, 'same number of layers'):
      self._equation(features, wrong)


if __name__ == '__main__':
  absltest.main()
