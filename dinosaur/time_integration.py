# Copyright 2023 Google LLC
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

"""Implicit-explicit time integration routines for ODEs."""
from __future__ import annotations

import dataclasses
import inspect
import math
from typing import Any, Callable, Optional, Sequence, TypeVar, Union

from dinosaur import filtering
from dinosaur import leapfrog_utils
from dinosaur import spherical_harmonic
from dinosaur import typing

import jax
import jax.numpy as jnp
import numpy as np
import tree_math


tree_map = jax.tree_util.tree_map


# A `State` is any object capturing the instantaneous state of a physical
# system. This is typically a `NamedTuple` or `DataClass`.
State = typing.State
StateFn = typing.StateFn
InverseFn = typing.InverseFn
StepFn = typing.StepFn
FilterFn = typing.FilterFn
PyTreeState = typing.PyTreeState
PyTreeTermsFn = typing.PyTreeTermsFn
PyTreeInverseFn = typing.PyTreeInverseFn
TimeStepFn = typing.TimeStepFn
PyTreeStepFilterFn = typing.PyTreeStepFilterFn
PostProcessFn = typing.PostProcessFn


# For consistency with commonly accepted notation, we use Greek letters within
# some of the functions below.
# pylint: disable=invalid-name,non-ascii-name


class ExplicitODE:
  """Describes a set of ODEs with only explicit terms."""

  def explicit_terms(self, state: PyTreeState) -> PyTreeState:
    """Evaluates explicit terms in the ODE."""
    raise NotImplementedError

  @classmethod
  def from_functions(
      cls,
      explicit_terms: PyTreeTermsFn,
  ) -> ExplicitODE:
    """Constructs a `ExplicitODE` instance with given methods."""
    explicit_ode = cls()
    explicit_ode.explicit_terms = explicit_terms  # pyrefly: ignore[bad-assignment]
    return explicit_ode


class ImplicitExplicitODE:
  """Describes a set of ODEs with implicit & explicit terms.

  The structure of the equation is assumed to be:

    ∂x/∂t = explicit_terms(x) + implicit_terms(x)

  `explicit_terms(x)` includes terms that should use explicit time-stepping and
  `implicit_terms(x)` includes terms that should be modeled implicitly.

  Typically the explicit terms are non-linear and the implicit terms are linear.
  This simplifies solves but isn't strictly necessary.
  """

  def explicit_terms(self, state: PyTreeState) -> PyTreeState:
    """Evaluates explicit terms in the ODE."""
    raise NotImplementedError

  def implicit_terms(self, state: PyTreeState) -> PyTreeState:
    """Evaluates implicit terms in the ODE."""
    raise NotImplementedError

  def implicit_inverse(
      self, state: PyTreeState, step_size: float,
  ) -> PyTreeState:
    """Applies `(1 - step_size * implicit_terms)⁻¹` to `state`."""
    raise NotImplementedError

  @classmethod
  def from_functions(
      cls,
      explicit_terms: PyTreeTermsFn,
      implicit_terms: PyTreeTermsFn,
      implicit_inverse: PyTreeInverseFn,
  ) -> ImplicitExplicitODE:
    """Constructs a `ImplicitExplicitODE` instance with given methods."""
    explicit_implicit_ode = cls()
    explicit_implicit_ode.explicit_terms = explicit_terms  # pyrefly: ignore[bad-assignment]
    explicit_implicit_ode.implicit_terms = implicit_terms  # pyrefly: ignore[bad-assignment]
    explicit_implicit_ode.implicit_inverse = implicit_inverse  # pyrefly: ignore[bad-assignment]
    return explicit_implicit_ode


class SemiLagrangianImplicitExplicitODE:
  """Describes a set of ODEs solved along semi-Lagrangian trajectories.

  The structure of the equation is assumed to be:

    DX/Dt = nonadvective_terms(X) + implicit_terms(X),  dr/dt = V(X)

  where D/Dt is the material derivative along trajectories moving with the
  velocities V. Unlike `ImplicitExplicitODE`, *all* advection is handled by
  remapping fields along trajectories (`semi_lagrangian_transport`), and
  the non-advective explicit forcing ("N" in the semi-Lagrangian
  literature) is exposed as `nonadvective_terms`. `implicit_terms` and
  `implicit_inverse` have the same meaning as on `ImplicitExplicitODE`,
  which is deliberately *not* a base class: a semi-Lagrangian equation is
  not usable where an Eulerian one is expected.

  `explicit_terms` raises TypeError rather than being left undefined:
  Eulerian steppers duck-type, and concrete equations also inherit an
  Eulerian `explicit_terms` from their equation base class (e.g.
  `PrimitiveEquationsSigma`), so without the explicit rejection an Eulerian
  stepper handed a semi-Lagrangian equation would silently integrate
  advection-free (or advection-doubled) dynamics.

  Any `sim_time` field passes through transport untouched and keeps its
  existing convention (`nonadvective_terms` contributes rate 1.0).
  """

  def nonadvective_terms(self, state: PyTreeState) -> PyTreeState:
    """Evaluates the non-advective explicit tendencies ("N")."""
    raise NotImplementedError

  def implicit_terms(self, state: PyTreeState) -> PyTreeState:
    """Evaluates implicit terms in the ODE."""
    raise NotImplementedError

  def implicit_inverse(
      self, state: PyTreeState, step_size: float,
  ) -> PyTreeState:
    """Applies `(1 - step_size * implicit_terms)⁻¹` to `state`."""
    raise NotImplementedError

  def explicit_terms(self, state: PyTreeState) -> PyTreeState:
    """Raises TypeError: see the class docstring."""
    raise TypeError(
        f'{type(self).__name__} is a semi-Lagrangian equation: advection is'
        ' handled by transport along trajectories, so explicit_terms is'
        ' disabled to prevent silently advection-free integration with'
        ' Eulerian time steppers. Use a semi-Lagrangian stepper (e.g.'
        ' semi_lagrangian_crank_nicolson_rk2 or semi_lagrangian_settls), or'
        ' nonadvective_terms for the non-advective forcing.'
    )

  @classmethod
  def from_functions(
      cls,
      nonadvective_terms: PyTreeTermsFn,
      implicit_terms: PyTreeTermsFn,
      implicit_inverse: PyTreeInverseFn,
      nodal_velocities: Callable[[PyTreeState], typing.Pytree],
      departure_points: Callable[..., Any],
      semi_lagrangian_transport: Callable[[PyTreeState, Any], PyTreeState],
      nonadvective_terms_and_velocities: (
          Callable[[PyTreeState], tuple[PyTreeState, typing.Pytree]] | None
      ) = None,
  ) -> SemiLagrangianImplicitExplicitODE:
    """Constructs a `SemiLagrangianImplicitExplicitODE` with given methods.

    `semi_lagrangian_transport` may take `(state, departure)` only, or also
    the keyword `predictor_stage` (see `semi_lagrangian_transport`).
    `nonadvective_terms_and_velocities` is optional: it must return what
    `nonadvective_terms` and `nodal_velocities` return, and defaults to
    calling them (see the method of that name).
    """
    ode = cls()
    ode.nonadvective_terms = nonadvective_terms
    ode.implicit_terms = implicit_terms
    ode.implicit_inverse = implicit_inverse
    ode.nodal_velocities = nodal_velocities
    ode.departure_points = departure_points
    ode.semi_lagrangian_transport = semi_lagrangian_transport
    if nonadvective_terms_and_velocities is not None:
      ode.nonadvective_terms_and_velocities = nonadvective_terms_and_velocities
    return ode

  def nodal_velocities(self, state: PyTreeState) -> typing.Pytree:
    """Computes the velocities that define trajectories.

    Args:
      state: the (modal) state.

    Returns:
      An equation-specific pytree of nodal velocities (e.g. horizontal winds
      per level, vertical velocity, and the vertically averaged wind for the
      continuity equation). Time steppers form linear combinations of these
      pytrees (e.g. averaging velocities from two states), then pass them to
      `departure_points`.
    """
    raise NotImplementedError

  def nonadvective_terms_and_velocities(
      self, state: PyTreeState
  ) -> tuple[PyTreeState, typing.Pytree]:
    """Evaluates `(nonadvective_terms(state), nodal_velocities(state))`.

    Time steppers evaluate both on the same state. Equations for which the
    two share work (e.g. one diagnostic state) override this to compute them
    together; the result must equal calling the two methods separately, so
    an override must not be inherited by a subclass that replaces either
    method without also replacing this one. The default makes the two
    calls.

    Args:
      state: the (modal) state.

    Returns:
      The pair `(nonadvective_terms(state), nodal_velocities(state))`.
    """
    return self.nonadvective_terms(state), self.nodal_velocities(state)

  def departure_points(
      self,
      velocities: typing.Pytree,
      dt: float,
      initial_guess: Any | None = None,
  ) -> Any:
    """Solves for departure points of trajectories arriving at grid points.

    Args:
      velocities: velocities as returned by `nodal_velocities`.
      dt: time step over which to integrate trajectories backwards.
      initial_guess: optional previously computed departure points (in the
        same equation-specific representation this method returns) used to
        warm-start the fixed-point iteration, e.g. a predictor stage's or
        the previous time step's solution.

    Returns:
      An equation-specific representation of departure points, passed on to
      `semi_lagrangian_transport`.
    """
    raise NotImplementedError

  def semi_lagrangian_transport(
      self,
      state: PyTreeState,
      departure: Any,
      *,
      predictor_stage: bool = False,
  ) -> PyTreeState:
    """Remaps a state-like pytree from departure to arrival points.

    Applies `T_D[state]`: interpolates the advected representation of
    `state` (the actual state, or a state-like linear combination of the
    state and weighted tendencies) at the departure points.

    Implementations need not be linear: equations that transport planetary
    momentum add an analytic `2Ω✕R` term with a fixed unit coefficient.
    Steppers must therefore only pass combinations of the form
    `state + (weighted tendencies)` — carrying the state with coefficient
    exactly one — and must not transport tendency-only combinations or
    rescale transported results.

    Args:
      state: modal state-like pytree to transport.
      departure: departure points from `departure_points`.
      predictor_stage: True when `state` is the predictor stage's bracket
        in `semi_lagrangian_crank_nicolson_rk2`, whose transported result
        is only used to evaluate `implicit_inverse`, `nonadvective_terms`
        and `nodal_velocities`. An implementation may then skip work on
        components of the result that none of those read; the default
        implementation ignores it. Time steppers pass it only to equations
        whose `semi_lagrangian_transport` declares the keyword (see
        `_accepts_predictor_stage`), so overrides written as
        `(state, departure)` keep working.

    Returns:
      The transported pytree, in the same (modal) representation.
    """
    raise NotImplementedError


def _accepts_predictor_stage(
    equation: SemiLagrangianImplicitExplicitODE,
) -> bool:
  """Returns True if `equation`'s transport takes the `predictor_stage` keyword.

  `semi_lagrangian_transport(state, departure)` is the original interface;
  `predictor_stage` was added to it afterwards, and equations written
  against the original (subclass overrides, or the plain function given to
  `from_functions`) do not declare it. Passing the keyword to them would
  raise, so the predictor-stage call is made with it only when declared.
  """
  return (
      'predictor_stage'
      in inspect.signature(equation.semi_lagrangian_transport).parameters
  )


def semi_lagrangian_crank_nicolson_rk2(
    equation: SemiLagrangianImplicitExplicitODE,
    time_step: float,
    off_centering: float = 0.0,
    warm_start_corrector: bool = True,
) -> TimeStepFn:
  """Semi-Lagrangian time stepping via Crank-Nicolson and Heun's method.

  This is the semi-Lagrangian lift of `crank_nicolson_rk2`: a two-stage,
  one-step (self-starting) scheme, second order accurate in time. Stage 1
  computes a predictor using trajectories from the current winds; stage 2
  recomputes trajectories with time-centered winds `(V(x) + V(x*)) / 2` and
  applies the trapezoidal semi-implicit semi-Lagrangian update, with
  old-time-level terms interpolated at departure points and new-time-level
  terms evaluated at arrival points:

    x* = G⁻¹(T_D1[x + β·(L(x) + N(x))] + α·N(x), α)
    x' = G⁻¹(T_D2[x + β·(L(x) + N(x))] + α·N(x*), α)

  where `T_D` denotes transport along trajectories, `G⁻¹(·, η) =
  (1 - η·L)⁻¹` is the implicit inverse, `α = (1/2 + ε)·dt` and
  `β = (1/2 - ε)·dt`.

  The predictor averages `N(x)` over the two ends of the trajectory, as the
  corrector does. Taking all of it from the departure point is also second order
  for small steps, but much less accurate if a stationary forcing, such as the
  pressure gradient over mountains, balances fast implicit terms: 12-hour runs
  from ERA5 with steps of 15 to 60 minutes differed about 6 times more from a
  run with short steps.

  With zero velocities (`T_D` the identity) and ε = 0 this reduces exactly
  to `crank_nicolson_rk2`. Unlike the extrapolation-based two-time-level
  schemes (SETTLS) used operationally, it requires no multistep memory, at
  the cost of a second evaluation of the explicit terms and trajectories.

  Args:
    equation: equation to solve.
    time_step: time step.
    off_centering: optional off-centering (decentering) parameter ε ≥ 0,
      shifting weight from the departure to the arrival side of the
      trapezoidal rule — the standard remedy for orographic resonance in
      semi-implicit semi-Lagrangian models. First-order accurate in the
      ε-weighted terms; ε = 0 (default) is fully centered and second order.
    warm_start_corrector: if True (default), the corrector stage's
      departure-point iteration starts from the predictor stage's
      departure points instead of the arrival points — the within-step
      analogue of the warm-started iteration adopted in IFS Cycle 48r1
      (see `semi_lagrangian.horizontal_departure_points`). This makes the
      equations' default single departure iteration about as accurate as
      two cold iterations; if disabled, raise `departure_iterations` to
      at least 2.

  Returns:
    Function that performs a time step.

  References:
    Diamantakis, M. The semi-Lagrangian technique in atmospheric modelling:
    current status and future challenges. ECMWF Seminar on Numerical Methods
    for Atmosphere and Ocean Modelling (2014).
    Temperton, C., Hortal, M. & Simmons, A. A two-time-level semi-Lagrangian
    global spectral model. Q. J. R. Meteorol. Soc. 127, 111-127 (2001).
  """
  step_from_first_stage = _semi_lagrangian_rk2_from_first_stage(
      equation, time_step, off_centering, warm_start_corrector
  )

  def step_fn(x0: PyTreeState) -> PyTreeState:
    n0, v0 = equation.nonadvective_terms_and_velocities(x0)
    # Stage 1 (predictor): first-order trajectories from current winds.
    departure1 = equation.departure_points(v0, time_step)
    return step_from_first_stage(x0, n0, v0, departure1)

  return step_fn


def _semi_lagrangian_rk2_from_first_stage(
    equation: SemiLagrangianImplicitExplicitODE,
    time_step: float,
    off_centering: float,
    warm_start_corrector: bool,
) -> Callable[..., PyTreeState]:
  """The step of `semi_lagrangian_crank_nicolson_rk2`, given its first terms.

  Returns a function `(x0, n0, v0, departure1) -> x1`, where `n0` and `v0`
  are the non-advective terms and nodal velocities of `x0` and `departure1`
  the departure points of the trajectories of `v0` over `time_step`: a caller
  that needs those values itself (`semi_lagrangian_settls_init`) computes
  them once.
  """
  dt = time_step
  α = (0.5 + off_centering) * dt
  β = (0.5 - off_centering) * dt
  supports_predictor_stage = _accepts_predictor_stage(equation)

  def step_fn(
      x0: PyTreeState, n0: PyTreeState, v0: typing.Pytree, departure1: Any
  ) -> PyTreeState:
    l0 = equation.implicit_terms(x0)
    bracket = tree_map(lambda x, l, n: x + β * (l + n), x0, l0, n0)
    transported1 = (
        equation.semi_lagrangian_transport(
            bracket, departure1, predictor_stage=True
        )
        if supports_predictor_stage
        else equation.semi_lagrangian_transport(bracket, departure1)
    )
    combined1 = tree_map(lambda t, n: t + α * n, transported1, n0)
    x_star = equation.implicit_inverse(combined1, α)

    # Stage 2 (corrector): time-centered trajectories and trapezoidal update.
    n_star, v_star = equation.nonadvective_terms_and_velocities(x_star)
    v_mid = tree_map(lambda a, b: 0.5 * (a + b), v0, v_star)
    guess = departure1 if warm_start_corrector else None
    departure2 = equation.departure_points(v_mid, dt, initial_guess=guess)
    transported = equation.semi_lagrangian_transport(bracket, departure2)
    combined = tree_map(lambda t, n: t + α * n, transported, n_star)
    return equation.implicit_inverse(combined, α)

  return step_fn


def semi_lagrangian_settls(
    equation: SemiLagrangianImplicitExplicitODE,
    time_step: float,
    warm_start_departures: bool = True,
    implicit_factor: float = 1.25,
) -> TimeStepFn:
  """Two-time-level SETTLS semi-Lagrangian stepper.

  The Stable Extrapolation Two-Time-Level Scheme (Hortal 2002), the
  configuration used operationally by ECMWF's IFS. Instead of recomputing
  tendencies with a predictor (as `semi_lagrangian_crank_nicolson_rk2`
  does), it carries the previous step's non-advective tendencies and
  velocities and uses the stable two-term extrapolation:

    x' = G⁻¹(T_D[x + (dt/2)·(L(x) + 2N(x) − N_prev)] + (dt/2)·N(x), dt/2)

  halving the per-step cost — one tendency evaluation, one departure solve,
  one transport, one implicit solve — at the price of multistep memory and
  the residual extrapolation sensitivity that SETTLS manages but does not
  eliminate.

  Gravity waves are only marginally stable if the implicit terms describe them
  exactly, so that small residuals make them grow. The scheme is stable if the
  implicit terms are too strong, as with a reference temperature well above the
  actual ones (Simmons & Temperton 1997; IFS uses 350 K). Hence `L` stands for
  the implicit terms times `implicit_factor` here, and `N` for the rest of the
  tendencies. Their sum and the order of accuracy do not change.

  Trajectories use the midpoint iteration of `departure_points` with winds
  extrapolated to `t + dt/2` (`(3·V(x) − V_prev)/2`, as in Temperton et al.
  2001), rather than Hortal's endpoint-form iteration, so the equation
  interface is reused verbatim.

  The step state is a tuple `(x, (N_prev, V_prev))`, or
  `(x, (N_prev, V_prev, D_prev))` with `warm_start_departures=True`; build
  the initial tuple with `semi_lagrangian_settls_init` (a self-starting RK2
  bootstrap, with a matching flag), and adapt modal filters with
  `settls_step_filter`.

  Args:
    equation: equation to solve.
    time_step: time step.
    warm_start_departures: if True (default), carry each step's departure
      points and use them to warm-start the next step's iteration — the
      approach adopted in IFS Cycle 48r1 (consecutive steps' departure
      points differ only by O(dt²); see
      `semi_lagrangian.horizontal_departure_points`). The carried
      refinement compounds across steps, making the equations' default
      single departure iteration about as accurate as two cold ones; if
      disabled, raise `departure_iterations` to at least 2.
    implicit_factor: factor that multiplies the implicit terms, compensated in
      the explicit ones. The speed of the gravity waves treated implicitly grows
      by the same factor, so the default acts like a reference temperature 1.5
      times as high. With 1, the primitive equations can be unstable.

  Returns:
    Function mapping `(x, aux)` to the next `(x, aux)`.

  References:
    Simmons, A. J. & Temperton, C. Stability of a two-time-level semi-implicit
    integration scheme for gravity wave motion. Mon. Weather Rev. 125, 600-615
    (1997).
    Hortal, M. The development and testing of a new two-time-level
    semi-Lagrangian scheme (SETTLS) in the ECMWF forecast model.
    Q. J. R. Meteorol. Soc. 128, 1671-1687 (2002).
  """
  dt = time_step

  def step_fn(carry):
    if warm_start_departures:
      x, (n_prev, v_prev, dep_prev) = carry
    else:
      x, (n_prev, v_prev) = carry
      dep_prev = None
    n, v = equation.nonadvective_terms_and_velocities(x)
    l = equation.implicit_terms(x)
    n = _subtract_implicit_excess(n, l, implicit_factor)
    v_mid = tree_map(lambda a, b: 1.5 * a - 0.5 * b, v, v_prev)
    departure = equation.departure_points(v_mid, dt, initial_guess=dep_prev)
    bracket = tree_map(
        lambda xi, li, ni, pi: xi
        + 0.5 * dt * (implicit_factor * li + 2 * ni - pi),
        x,
        l,
        n,
        n_prev,
    )
    transported = equation.semi_lagrangian_transport(bracket, departure)
    combined = tree_map(lambda t, ni: t + 0.5 * dt * ni, transported, n)
    x_next = equation.implicit_inverse(combined, 0.5 * implicit_factor * dt)
    if warm_start_departures:
      return (x_next, (n, v, departure))
    return (x_next, (n, v))

  return step_fn


def _subtract_implicit_excess(
    explicit: PyTreeState, implicit: PyTreeState, implicit_factor: float
) -> PyTreeState:
  """Explicit terms that go with `implicit_factor` times the implicit terms."""
  if implicit_factor == 1:
    return explicit
  return tree_map(
      lambda n, l: n - (implicit_factor - 1) * l, explicit, implicit
  )


def semi_lagrangian_settls_init(
    equation: SemiLagrangianImplicitExplicitODE,
    time_step: float,
    warm_start_departures: bool = True,
    implicit_factor: float = 1.25,
) -> TimeStepFn:
  """Returns a function building the initial SETTLS step state.

  Takes the first step with the self-starting
  `semi_lagrangian_crank_nicolson_rk2` while recording the initial
  tendencies and velocities, so no accuracy-degraded startup step is needed.

  The bootstrap step is unfiltered: in pipelines that wrap
  `semi_lagrangian_settls` with `step_with_filters`, apply the state filter
  to the first element of the returned tuple manually if a filtered first
  step matters.

  Args:
    equation: equation to solve.
    time_step: time step.
    warm_start_departures: must match the flag passed to
      `semi_lagrangian_settls`. If True, the step state additionally
      carries the departure points of trajectories arriving at `x1` (from
      the initial winds `V(x0)`), warm-starting the first SETTLS step.
    implicit_factor: must match the value passed to `semi_lagrangian_settls`.

  Returns:
    Function mapping an initial state `x0` to the `(x1, (N(x0), V(x0)))`
    tuple (plus carried departure points if warm-starting) consumed by
    `semi_lagrangian_settls`.
  """
  # The defaults of `semi_lagrangian_crank_nicolson_rk2`; the step reuses the
  # terms, velocities and departure points this function returns.
  rk2_step = _semi_lagrangian_rk2_from_first_stage(
      equation, time_step, off_centering=0.0, warm_start_corrector=True
  )

  def init_fn(x0):
    n0, v0 = equation.nonadvective_terms_and_velocities(x0)
    dep0 = equation.departure_points(v0, time_step)
    x1 = rk2_step(x0, n0, v0, dep0)
    if implicit_factor != 1:
      l0 = equation.implicit_terms(x0)
      n0 = _subtract_implicit_excess(n0, l0, implicit_factor)
    if warm_start_departures:
      return (x1, (n0, v0, dep0))
    return (x1, (n0, v0))

  return init_fn


def settls_step_filter(
    state_filter: PyTreeStepFilterFn,
) -> PyTreeStepFilterFn:
  """Adapts a step filter to the `(x, aux)` step state of SETTLS.

  The filter is applied to the state only; the carried tendencies and
  velocities pass through unmodified (they are consumed once, at the next
  step, and filtering them would double-filter the corresponding terms).
  """

  def _filter(u, u_next):
    x_previous, _ = u
    x, aux = u_next
    return (state_filter(x_previous, x), aux)

  return _filter


@dataclasses.dataclass
class TimeReversedSemiLagrangianODE(SemiLagrangianImplicitExplicitODE):
  """A SemiLagrangianImplicitExplicitODE reversed in time.

  In reversed time τ = -t, trajectories follow the negated velocities and
  the material derivative of any transported quantity ψ satisfies
  D̃ψ/D̃τ = -Dψ/Dt, so the reversed equation negates the non-advective and
  implicit tendencies while reusing transport unchanged. In particular,
  planetary-momentum transport (`v + 2Ω✕R`) remains correct: the analytic
  planetary term depends only on position, and its along-trajectory
  bookkeeping is the same along reversed trajectories.

  Used for digital filter initialization, which integrates both forwards
  and backwards over the filter window.
  """

  forward_eq: SemiLagrangianImplicitExplicitODE

  def nonadvective_terms(self, state: PyTreeState) -> PyTreeState:
    return tree_map(jnp.negative, self.forward_eq.nonadvective_terms(state))

  def implicit_terms(self, state: PyTreeState) -> PyTreeState:
    return tree_map(jnp.negative, self.forward_eq.implicit_terms(state))

  def implicit_inverse(
      self, state: PyTreeState, step_size: float,
  ) -> PyTreeState:
    return self.forward_eq.implicit_inverse(state, -step_size)

  def nodal_velocities(self, state: PyTreeState) -> typing.Pytree:
    return tree_map(jnp.negative, self.forward_eq.nodal_velocities(state))

  def nonadvective_terms_and_velocities(
      self, state: PyTreeState
  ) -> tuple[PyTreeState, typing.Pytree]:
    # Forwarded so that the forward equation's shared evaluation is kept.
    terms, velocities = self.forward_eq.nonadvective_terms_and_velocities(
        state
    )
    return tree_map(jnp.negative, terms), tree_map(jnp.negative, velocities)

  def departure_points(
      self,
      velocities: typing.Pytree,
      dt: float,
      initial_guess: Any | None = None,
  ) -> Any:
    return self.forward_eq.departure_points(velocities, dt, initial_guess)

  def semi_lagrangian_transport(
      self,
      state: PyTreeState,
      departure: Any,
      *,
      predictor_stage: bool = False,
  ) -> PyTreeState:
    # `predictor_stage` is not forwarded: `forward_eq` may predate the
    # keyword, and transport is unchanged by time reversal.
    del predictor_stage
    return self.forward_eq.semi_lagrangian_transport(state, departure)


@dataclasses.dataclass
class TimeReversedImExODE(ImplicitExplicitODE):
  """An ImplicitExplicitODE reversed in time.

  The reversed ODE follows the equation:

    ∂x/∂t = -explicit_terms(x) - implicit_terms(x)
  """
  forward_eq: ImplicitExplicitODE

  def explicit_terms(self, state: PyTreeState) -> PyTreeState:
    forward_term = self.forward_eq.explicit_terms(state)
    return tree_map(jnp.negative, forward_term)

  def implicit_terms(self, state: PyTreeState) -> PyTreeState:
    forward_term = self.forward_eq.implicit_terms(state)
    return tree_map(jnp.negative, forward_term)

  def implicit_inverse(
      self, state: PyTreeState, step_size: float,
  ) -> PyTreeState:
    return self.forward_eq.implicit_inverse(state, -step_size)


ImplicitExplicitODET = TypeVar(
    'ImplicitExplicitODET',
    ImplicitExplicitODE,
    SemiLagrangianImplicitExplicitODE,
)


def compose_equations(
    equations: Sequence[Union[ImplicitExplicitODET, ExplicitODE]],
) -> ImplicitExplicitODET:
  """Combines a `equations` with at-most one ImplicitExplicitODE instance.

  If the ImplicitExplicitODE instance is a SemiLagrangianImplicitExplicitODE,
  the composed equation is too, delegating trajectories and transport to it:
  the explicit terms of the other equations are treated as additional
  non-advective forcing. Those forcings are evaluated on the predictor state
  of `semi_lagrangian_crank_nicolson_rk2` and may read any of its fields, so
  the composed equation's transport does not take `predictor_stage`: the
  predictor state is always transported in full.

  All equations must return tendency pytrees with matching structure. In
  particular, forcings that construct states with empty `tracers` (e.g.
  `HeldSuarezForcingSigma`) fail loudly when composed over states carrying
  tracers.
  """
  implicit_explicit_eqs = [
      x
      for x in equations
      if isinstance(
          x, (ImplicitExplicitODE, SemiLagrangianImplicitExplicitODE)
      )
  ]
  if len(implicit_explicit_eqs) != 1:
    raise ValueError('compose_equations supports at most 1 ImplicitExplicitODE '
                     f'got {len(implicit_explicit_eqs)}')
  (implicit_explicit_equation,) = implicit_explicit_eqs

  def explicit_fn(x: PyTreeState) -> PyTreeState:
    explicit_tendencies = [fn.explicit_terms(x) for fn in equations]
    return tree_map(
        lambda *args: sum([x for x in args if x is not None]),
        *explicit_tendencies)

  if isinstance(
      implicit_explicit_equation, SemiLagrangianImplicitExplicitODE
  ):
    base = implicit_explicit_equation

    def add_forcings(base_terms: PyTreeState, x: PyTreeState) -> PyTreeState:
      tendencies = [
          base_terms if fn is base else fn.explicit_terms(x)
          for fn in equations
      ]
      return tree_map(
          lambda *args: sum([x for x in args if x is not None]), *tendencies)

    def nonadvective_fn(x: PyTreeState) -> PyTreeState:
      return add_forcings(base.nonadvective_terms(x), x)

    def nonadvective_and_velocities_fn(
        x: PyTreeState,
    ) -> tuple[PyTreeState, typing.Pytree]:
      # Keeps the work `base` shares between its terms and its velocities.
      base_terms, velocities = base.nonadvective_terms_and_velocities(x)
      return add_forcings(base_terms, x), velocities

    if len(equations) > 1:
      # `base` may leave fields that none of its own methods read
      # untransported in the predictor stage (`predictor_stage=True`). The
      # other equations' forcings are evaluated on that state and may read
      # them, so the keyword is not offered and nothing is skipped.
      def transport_fn(state: PyTreeState, departure: Any) -> PyTreeState:
        return base.semi_lagrangian_transport(state, departure)
    else:
      transport_fn = base.semi_lagrangian_transport

    return SemiLagrangianImplicitExplicitODE.from_functions(
        nonadvective_terms=nonadvective_fn,
        implicit_terms=base.implicit_terms,
        implicit_inverse=base.implicit_inverse,
        nodal_velocities=base.nodal_velocities,
        departure_points=base.departure_points,
        semi_lagrangian_transport=transport_fn,
        nonadvective_terms_and_velocities=nonadvective_and_velocities_fn,
    )

  return ImplicitExplicitODE.from_functions(
      explicit_fn, implicit_explicit_equation.implicit_terms,
      implicit_explicit_equation.implicit_inverse)  # pyrefly: ignore[bad-argument-type]


def backward_forward_euler(
    equation: ImplicitExplicitODE,
    time_step: float,
) -> TimeStepFn:
  """Time stepping via forward and backward Euler methods.

  This method is first order accurate.

  Args:
    equation: equation to solve.
    time_step: time step.

  Returns:
    Function that performs a time step.
  """
  # pylint: disable=invalid-name
  dt = time_step
  F = tree_math.unwrap(equation.explicit_terms)
  G_inv = tree_math.unwrap(equation.implicit_inverse, vector_argnums=0)

  @tree_math.wrap
  def step_fn(u0):
    g = u0 + dt * F(u0)
    u1 = G_inv(g, dt)
    return u1
  return step_fn



def crank_nicolson_rk2(
    equation: ImplicitExplicitODE,
    time_step: float,
) -> TimeStepFn:
  """Time stepping via Crank-Nicolson and 2nd order Runge-Kutta (Heun).

  This method is second order accurate.

  Args:
    equation: equation to solve.
    time_step: time step.

  Returns:
    Function that performs a time step.

  Reference:
    Chandler, G. J. & Kerswell, R. R. Invariant recurrent solutions embedded in
    a turbulent two-dimensional Kolmogorov flow. J. Fluid Mech. 722, 554–595
    (2013). https://doi.org/10.1017/jfm.2013.122 (Section 3)
  """
  dt = time_step
  F = tree_math.unwrap(equation.explicit_terms)
  G = tree_math.unwrap(equation.implicit_terms)
  G_inv = tree_math.unwrap(equation.implicit_inverse, vector_argnums=0)

  @tree_math.wrap
  def step_fn(u0):
    g = u0 + 0.5 * dt * G(u0)
    h1 = F(u0)
    u1 = G_inv(g + dt * h1, 0.5 * dt)
    h2 = 0.5 * (F(u1) + h1)
    u2 = G_inv(g + dt * h2, 0.5 * dt)
    return u2
  return step_fn


def low_storage_runge_kutta_crank_nicolson(
    alphas: Sequence[float],
    betas: Sequence[float],
    gammas: Sequence[float],
    equation: ImplicitExplicitODE,
    time_step: float,
) -> TimeStepFn:
  """Time stepping via "low-storage" Runge-Kutta and Crank-Nicolson steps.

  These scheme are second order accurate for the implicit terms, but potentially
  higher order accurate for the explicit terms. This seems to be a favorable
  tradeoff when the explicit terms dominate, e.g., for modeling turbulent
  fluids.

  Per Canuto: "[these methods] have been widely used for the time-discretization
  in applications of spectral methods."

  Args:
    alphas: alpha coefficients.
    betas: beta coefficients.
    gammas: gamma coefficients.
    equation: equation to solve.
    time_step: time step.

  Returns:
    Function that performs a time step.

  Reference:
    Canuto, C., Yousuff Hussaini, M., Quarteroni, A. & Zang, T. A.
    Spectral Methods: Evolution to Complex Geometries and Applications to
    Fluid Dynamics. (Springer Berlin Heidelberg, 2007).
    https://doi.org/10.1007/978-3-540-30728-0 (Appendix D.3)
  """
  α = alphas
  β = betas
  γ = gammas
  dt = time_step
  F = tree_math.unwrap(equation.explicit_terms)
  G = tree_math.unwrap(equation.implicit_terms)
  G_inv = tree_math.unwrap(equation.implicit_inverse, vector_argnums=0)

  if len(alphas) - 1 != len(betas) != len(gammas):
    raise ValueError('number of RK coefficients does not match')

  @tree_math.wrap
  def step_fn(u):
    h = 0
    for k in range(len(β)):
      h = F(u) + β[k] * h
      µ = 0.5 * dt * (α[k + 1] - α[k])
      u = G_inv(u + γ[k] * dt * h + µ * G(u), µ)
    return u
  return step_fn


def crank_nicolson_rk3(
    equation: ImplicitExplicitODE,
    time_step: float,
) -> TimeStepFn:
  """Time stepping via Crank-Nicolson and RK3 ('Williamson')."""
  return low_storage_runge_kutta_crank_nicolson(
      alphas=[0, 1/3, 3/4, 1],
      betas=[0, -5/9, -153/128],
      gammas=[1/3, 15/16, 8/15],
      equation=equation,
      time_step=time_step,
  )


def crank_nicolson_rk4(
    equation: ImplicitExplicitODE,
    time_step: float,
) -> TimeStepFn:
  """Time stepping via Crank-Nicolson and RK4 ('Carpenter-Kennedy')."""
  # pylint: disable=line-too-long
  return low_storage_runge_kutta_crank_nicolson(
      alphas=[0, 0.1496590219993, 0.3704009573644, 0.6222557631345, 0.9582821306748, 1],
      betas=[0, -0.4178904745, -1.192151694643, -1.697784692471, -1.514183444257],
      gammas=[0.1496590219993, 0.3792103129999, 0.8229550293869, 0.6994504559488, 0.1530572479681],
      equation=equation,
      time_step=time_step,
  )


@dataclasses.dataclass
class ImExButcherTableau:
  """Butcher Tableau for implicit-explicit Runge-Kutta methods."""
  a_ex: Sequence[Sequence[float]]
  a_im: Sequence[Sequence[float]]
  b_ex: Sequence[float]
  b_im: Sequence[float]

  def __post_init__(self):
    if len({len(self.a_ex) + 1,
            len(self.a_im) + 1,
            len(self.b_ex),
            len(self.b_im)}) > 1:
      raise ValueError('inconsistent Butcher tableau')


def imex_runge_kutta(
    tableau: ImExButcherTableau,
    equation: ImplicitExplicitODE,
    time_step: float,
) -> TimeStepFn:
  """Time stepping with Implicit-Explicit Runge-Kutta."""
  # pylint: disable=invalid-name
  dt = time_step
  F = tree_math.unwrap(equation.explicit_terms)
  G = tree_math.unwrap(equation.implicit_terms)
  G_inv = tree_math.unwrap(equation.implicit_inverse, vector_argnums=0)

  a_ex = tableau.a_ex
  a_im = tableau.a_im
  b_ex = tableau.b_ex
  b_im = tableau.b_im

  num_steps = len(b_ex)

  @tree_math.wrap
  def step_fn(y0):
    f = [None] * num_steps
    g = [None] * num_steps

    f[0] = F(y0)
    g[0] = G(y0)

    for i in range(1, num_steps):
      ex_terms = dt * sum(a_ex[i-1][j] * f[j] for j in range(i) if a_ex[i-1][j])  # pyrefly: ignore[unsupported-operation]
      im_terms = dt * sum(a_im[i-1][j] * g[j] for j in range(i) if a_im[i-1][j])  # pyrefly: ignore[unsupported-operation]
      Y_star = y0 + ex_terms + im_terms
      Y = G_inv(Y_star, dt * a_im[i-1][i])
      if any(a_ex[j][i] for j in range(i, num_steps - 1)) or b_ex[i]:
        f[i] = F(Y)
      if any(a_im[j][i] for j in range(i, num_steps - 1)) or b_im[i]:
        g[i] = G(Y)

    ex_terms = dt * sum(b_ex[j] * f[j] for j in range(num_steps) if b_ex[j])  # pyrefly: ignore[unsupported-operation]
    im_terms = dt * sum(b_im[j] * g[j] for j in range(num_steps) if b_im[j])  # pyrefly: ignore[unsupported-operation]
    y_next = y0 + ex_terms + im_terms

    return y_next

  return step_fn


def imex_rk_sil3(
    equation: ImplicitExplicitODE,
    time_step: float,
) -> TimeStepFn:
  """Time stepping with the SIL3 implicit-explicit RK scheme.

  This method is second-order accurate for the implicit terms and third-order
  accurate for the explicit terms.

  Args:
    equation: equation to solve.
    time_step: time step.

  Returns:
    Function that performs a time step.

  Reference:
    Whitaker, J. S. & Kar, S. K. Implicit-Explicit Runge-Kutta Methods for
    Fast-Slow Wave Problems. Monthly Weather Review vol. 141 3426-3434 (2013)
    http://dx.doi.org/10.1175/mwr-d-13-00132.1
  """
  return imex_runge_kutta(
      tableau=ImExButcherTableau(
          a_ex=[[1/3], [1/6, 1/2], [1/2, -1/2, 1]],
          a_im=[[1/6, 1/6], [1/3, 0, 1/3], [3/8, 0, 3/8, 1/4]],
          b_ex=[1/2, -1/2, 1, 0],
          b_im=[3/8, 0, 3/8, 1/4],
      ),
      equation=equation,
      time_step=time_step,
  )


#  =============================================================================
#  Time integration filters, for use with step_with_filters or FilteredEquation.
#  =============================================================================



def runge_kutta_step_filter(
    state_filter: PyTreeTermsFn,
) -> PyTreeStepFilterFn:
  """Convert a state filter into a Runge-Kutta time integration filter."""

  def _filter(u: PyTreeState, u_next: PyTreeState) -> PyTreeState:
    del u  # unused
    return state_filter(u_next)

  return _filter



def exponential_step_filter(
    grid: spherical_harmonic.Grid,
    dt: float,
    tau: float = 0.010938,
    order: int = 18,
    cutoff: float = 0,
):
  """Returns an exponential step filter.

  This filter simulates dampening on modes according to:

    (∂u_k / ∂t) ≈ -(u_k / 𝜏) * ((k - cutoff) / (1 - cutoff)) ** (2 * order)

  For more details see `filtering.exponential_filter`.

  Args:
    grid: the `spherical_harmonic.Grid` to use for the computation.
    dt: size of the time step to be used for each filter application.
    tau: timescale over which modes are reduced by the corresponding exponential
      factors determined by the wavenumbers, `order` and `cutoff`. Default value
      represents attenuation of `16` for a time step of 20 minutes.
    order: controls the polynomial order of the exponential filter.
    cutoff: a hard threshold with which to start attenuation.

  Returns:
    A function that accepts a state and returns a filtered state.
  """
  filter_fn = filtering.exponential_filter(grid, dt / tau, order, cutoff)
  return runge_kutta_step_filter(filter_fn)



def horizontal_diffusion_step_filter(
    grid: spherical_harmonic.Grid,
    dt: float,
    tau: float,
    order: int = 1,
):
  """Returns a horizontal diffusion step filter.

  This filter simulates dampening on modes according to:

    (∂u_k / ∂t) ≈ -(u_k / 𝜏) * (((k * (k + 1)) / (L * (L + 1))) ** order)

  Where L is the maximum total wavenumber. For more details see
  `filtering.horizontal_diffusion_filter`.

  Args:
    grid: the `spherical_harmonic.Grid` to use for the computation.
    dt: size of the time step to be used for each filter application.
    tau: timescale over which the top mode decreases by a factor of `e ** (-1)`.
    order: controls the polynomial order of the exponential filter.

  Returns:
    A function that accepts a state and returns a filtered state.
  """
  eigenvalues = grid.laplacian_eigenvalues
  scale = dt / (tau * abs(eigenvalues[-1]) ** order)
  filter_fn = filtering.horizontal_diffusion_filter(grid, scale, order)
  return runge_kutta_step_filter(filter_fn)


#  =============================================================================
#  Utility functions for deriving trajectories and steps.
#  =============================================================================


def step_with_filters(
    step_fn: TimeStepFn,
    filters: Sequence[PyTreeStepFilterFn],
) -> TimeStepFn:
  """Returns a step function with `filters` sequentially applied to outputs."""
  def _step_fn(u: PyTreeState) -> PyTreeState:
    u_next = step_fn(u)
    for filter_fn in filters:
      u_next = filter_fn(u, u_next)
    return u_next

  return _step_fn


def repeated(
    fn: TimeStepFn,
    steps: int,
    scan_fn: typing.ScanFn = jax.lax.scan
) -> TimeStepFn:
  """Returns a version of fn() that is repeatedly applied `steps` times."""
  if steps == 1:
    return fn
  def f_repeated(x_initial: PyTreeState) -> PyTreeState:
    g = lambda x, _: (fn(x), None)
    x_final, _ = scan_fn(g, x_initial, xs=None, length=steps)
    return x_final
  return f_repeated


def trajectory_from_step(
    step_fn: TimeStepFn,
    outer_steps: int,
    inner_steps: int,
    *,
    start_with_input: bool = False,
    post_process_fn: PostProcessFn = lambda x: x,
    outer_scan_fn: typing.ScanFn = jax.lax.scan,
    inner_scan_fn: typing.ScanFn = jax.lax.scan,
) -> Callable[[PyTreeState], tuple[PyTreeState, Any]]:
  """Returns a function that accumulates repeated applications of `step_fn`.

  Compute a trajectory by repeatedly calling `step_fn()`
  `outer_steps * inner_steps` times.

  Args:
    step_fn: function that takes a state and returns state after one time step.
    outer_steps: number of steps to save in the generated trajectory.
    inner_steps: number of repeated calls to step_fn() between saved steps.
    start_with_input: if True, output the trajectory at steps [0, ..., steps-1]
      instead of steps [1, ..., steps].
    post_process_fn: function to apply to trajectory outputs.
    outer_scan_fn: scan function to use for outer (saved) steps.
    inner_scan_fn: scan function to use for inner (unsaved) steps.

  Returns:
    A function that takes an initial state and returns a tuple consisting of:
      (1) the final frame of the trajectory.
      (2) trajectory of length `outer_steps` representing time evolution.
  """
  if inner_steps != 1:
    step_fn = repeated(step_fn, inner_steps, inner_scan_fn)

  def step(carry_in, _):
    carry_out = step_fn(carry_in)
    frame = carry_in if start_with_input else carry_out
    return carry_out, post_process_fn(frame)

  def multistep(x):
    return outer_scan_fn(step, x, xs=None, length=outer_steps)

  return multistep


Carry = TypeVar('Carry')
Input = TypeVar('Input')
Output = TypeVar('Output')
Func = TypeVar('Func', bound=Callable)


def nested_checkpoint_scan(
    f: Callable[[Carry, Input], tuple[Carry, Output]],
    init: Carry,
    xs: Input,
    length: Optional[int] = None,
    *,
    nested_lengths: Sequence[int],
    scan_fn: typing.ScanFn = jax.lax.scan,
    checkpoint_fn: Callable[[Func], Func] = jax.checkpoint,
) -> tuple[Carry, Output]:
  """A version of lax.scan that supports recursive gradient checkpointing.

  The interface of `nested_checkpoint_scan` exactly matches lax.scan, except for
  the required `nested_lengths` argument.

  The key feature of `nested_checkpoint_scan` is that gradient calculations
  require O(max(nested_lengths)) memory, vs O(prod(nested_lengths)) for unnested
  scans, which it achieves by re-evaluating the forward pass
  `len(nested_lengths) - 1` times.

  `nested_checkpoint_scan` reduces to `lax.scan` when `nested_lengths` has a
  single element.

  Args:
    f: function to scan over.
    init: initial value.
    xs: scanned over values.
    length: leading length of all dimensions
    nested_lengths: required list of lengths to scan over for each level of
      checkpointing. The product of nested_lengths must match length (if
      provided) and the size of the leading axis for all arrays in ``xs``.
    scan_fn: function matching the API of lax.scan
    checkpoint_fn: function matching the API of jax.checkpoint.

  Returns:
    Carry and output values.
  """
  # TODO(shoyer): consider upstreaming into JAX in some form:
  # https://github.com/google/jax/issues/2139

  if length is not None and length != math.prod(nested_lengths):
    raise ValueError(f'inconsistent {length=} and {nested_lengths=}')

  def nested_reshape(x):
    x = jnp.asarray(x)
    new_shape = tuple(nested_lengths) + x.shape[1:]
    return x.reshape(new_shape)

  sub_xs = tree_map(nested_reshape, xs)
  return _inner_nested_scan(f, init, sub_xs, nested_lengths, scan_fn,
                            checkpoint_fn)


def _inner_nested_scan(f, init, xs, lengths, scan_fn, checkpoint_fn):
  """Recursively applied scan function."""
  if len(lengths) == 1:
    return scan_fn(f, init, xs, lengths[0])

  @checkpoint_fn
  def sub_scans(carry, xs):
    return _inner_nested_scan(f, carry, xs, lengths[1:], scan_fn, checkpoint_fn)

  carry, out = scan_fn(sub_scans, init, xs, lengths[0])
  stacked_out = tree_map(jnp.concatenate, out)
  return carry, stacked_out


#  =============================================================================
#  Utilities for digital filter initialization.
#  =============================================================================


def accumulate_repeated(
    step_fn: StateFn,
    weights: jnp.ndarray,
    state: State,
    scan_fn: typing.ScanFn = jax.lax.scan,
) -> State:
  """Accumulate the weighted average of a repeatedly applying a function."""
  def f(carry, weight):
    state, averaged = carry
    state = step_fn(state)
    averaged = tree_map(lambda s, a: a + weight * s, state, averaged)
    return (state, averaged), None

  zeros = tree_map(jnp.zeros_like, state)
  init = (state, zeros)
  (_, averaged), _ = scan_fn(f, init, weights)
  return averaged


def _dfi_lanczos_weights(
    time_span: float, cutoff_period: float, dt: float,
) -> np.ndarray:
  """Calculate Lanczos weights for digital filter initialization."""
  N = round(time_span / (2 * dt))
  n = np.arange(1, N + 1)
  w = np.sinc(n / (N + 1)) * np.sinc(n * time_span / (cutoff_period * N))
  return w


def digital_filter_initialization(
    equation: Union[ImplicitExplicitODE, SemiLagrangianImplicitExplicitODE],
    ode_solver: Callable[[ImplicitExplicitODE, float], StateFn],
    filters: Sequence[PyTreeStepFilterFn],
    time_span: float,
    cutoff_period: float,
    dt: float,
) -> StateFn:
  """Create a function to perform digital filter initialization.

  Args:
    equation: equation to solve for forward dynamics. This equation must be
      reversible (i.e., it should only include dynamics). Semi-Lagrangian
      equations are supported (pass a semi-Lagrangian `ode_solver`, e.g.
      `semi_lagrangian_crank_nicolson_rk2`).
    ode_solver: ODE solver to use for time-stepping.
    filters: sequence of filters to apply after each ODE step forward or
      backwards.
    time_span: the ODE is solved over the time interval
      [-time_span/2, time_span/2]. Typically 6 hours.
    cutoff_period: cutoff period for the Lanczos filter. Typically matches
      time_span.
    dt: time step size.

  Returns:
    Function that can be applied to an initial state to filter it.

  Reference:
    Lynch, P. & Huang, X.-Y. Initialization of the HIRLAM Model Using a
    Digital Filter. Mon. Weather Rev. 120, 1019–1034 (1992)
    https://doi.org/10.1175/1520-0493(1992)120<1019:IOTHMU>2.0.CO;2
  """
  def f(state):
    if isinstance(equation, SemiLagrangianImplicitExplicitODE):
      reversed_equation = TimeReversedSemiLagrangianODE(equation)
    else:
      reversed_equation = TimeReversedImExODE(equation)
    forward_step = step_with_filters(ode_solver(equation, dt), filters)
    backward_step = step_with_filters(
        ode_solver(reversed_equation, dt), filters)
    # for times [1, ..., N] and [-1, ..., -N]
    weights = _dfi_lanczos_weights(time_span, cutoff_period, dt)
    init_weight = 1.0  # for time=0
    total_weight = init_weight + 2 * weights.sum()
    # normalize
    init_weight /= total_weight
    weights /= total_weight
    # add up the weighted contributions.
    init_term = tree_map(lambda x: x * init_weight, state)
    forward_term = accumulate_repeated(forward_step, weights, state)
    backward_term = accumulate_repeated(backward_step, weights, state)
    return tree_map(lambda *xs: sum(xs), init_term, forward_term, backward_term)
  return f


def maybe_fix_sim_time_roundoff(
    state: typing.PyTreeState,
    dt: float,
) ->typing.PyTreeState:
  """Returns `state` with sim_time rounded to an integer value of `dt`."""
  if hasattr(state, 'sim_time') and state.sim_time is not None:
    state.sim_time = dt * jnp.round(state.sim_time / dt)  # pyrefly: ignore[missing-attribute]
  return state


#  =============================================================================
#  Leapfrog aliases for backwards compatibility.
#  =============================================================================

semi_implicit_leapfrog = leapfrog_utils.semi_implicit_leapfrog
robert_asselin_leapfrog_filter = leapfrog_utils.robert_asselin_leapfrog_filter
leapfrog_step_filter = leapfrog_utils.leapfrog_step_filter
exponential_leapfrog_step_filter = (
    leapfrog_utils.exponential_leapfrog_step_filter
)
