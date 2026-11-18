# State protocol examples and benchmark figures

The examples below use a custom system with typed field updates. The maintained
API, method catalog and run guide describe the supported entry points.
[API](../docs/api.md) · [Catalog](../docs/catalog.md) · [Run guide](../docs/runs.md)

## Quick Start

For a complete script, run [examples/harmonic_oscillator.py](../../examples/harmonic_oscillator.py).
The five tutorial steps below execute in order, with their published imports.

### 1. Define Your State

Create a state class that inherits from `BaseState` and annotate fields with their integration behavior:

[example:run quickstart]: #
```python
from dataclasses import dataclass
import torch
from warpSPHIntegrators.state import BaseState, integrated, constant

@dataclass
class MyState(BaseState):
    # Fields that evolve over time
    position: torch.Tensor = integrated('dx_dt', tags=('position',))
    velocity: torch.Tensor = integrated('dv_dt', tags=('velocity',))

    # Constant parameters (don't change during integration)
    mass: torch.Tensor = constant(tags=('mass',))
    spring_constant: torch.Tensor = constant(tags=('spring_constant',))
```

**Field Behavior Options:**

| Behavior | `initializeNewState()` | End of step | For |
|---|---|---|---|
| `integrated('dfield', ...)` | cloned | advanced by the scheme | position, velocity, energy |
| `constant(...)` | cloned | unchanged | mass, material parameters |
| `copied(...)` | nulled | **taken from the last stage** | quantities recomputed per stage: summation density, pressure, smoothing length |
| `ephemeral(...)` | nulled | stays null | stage-local scratch, neighbour lists |
| `custom(...)` | nulled | your responsibility | anything the generic paths must not touch |

A field with no behavior declared is treated as `constant`. That is the conservative
default: it survives both `clone()` and `initializeNewState()`, so a forgotten decorator
cannot silently turn a tensor into `None` halfway through a step.

**Field value types.** Cloning is dispatched on the value's type, not hard-coded to
`torch.Tensor`. Out of the box: torch tensors, `wp.array` (detected without importing
warp), and lists / tuples / dicts recursed into. Immutable scalars are shared, which is
safe. Anything else is shared **by reference** and warns once — that would mean every
stage writing into the same object — so register a handler for it:

[example:skip Provide your own mylib.Buffer implementation]: #
```python
from warpSPHIntegrators.state import register_clone_handler

register_clone_handler(
    'mylib.Buffer',
    matches=lambda v: isinstance(v, mylib.Buffer),
    clone=lambda v, detach: v.copy(),
    to_device=lambda v, device: v.to(device),   # optional, drives BaseState.to()
)
```

### 2. Define Your Update Structure

Create a dataclass that holds all derivatives and auxiliary values:

[example:run quickstart]: #
```python
from dataclasses import dataclass
from warpSPHIntegrators.state import tagged

@dataclass
class MyUpdate:
    dx_dt: torch.Tensor = tagged(tags=('position_derivative',))
    dv_dt: torch.Tensor = tagged(tags=('velocity_derivative',))
```

### 3. Implement the Integration System Protocol

Create an `IntegrationSystem` that knows how to apply updates to your state:

[example:run quickstart]: #
```python
from warpSPHIntegrators.state import BaseIntegrationSystem, PositionUpdateSpec, ComponentUpdateSpec, reference_state, get_reference_state
from warpSPHIntegrators.state.fields import update_position, update_component
from dataclasses import dataclass

@dataclass
class MySystem(BaseIntegrationSystem):
    state: MyState = reference_state(tags=('my_state',))
    t: float = 0.0  # Current time

    def initializeNewState(self, *args, **kwargs):
        """Create a fresh state copy for the next integration step."""
        current_state = get_reference_state(self)
        return MySystem(
            state=current_state.initializeNewState(),
            t=self.t
        )

    def apply_position_update(self, update: MyUpdate, spec: PositionUpdateSpec, **kwargs):
        """Apply a position update using velocity (semi-implicit or explicit)."""
        # Implementation handles velocity drift and derivative steps
        return update_position(self, update, spec,
                             'position', 'position_derivative',
                             'velocity', 'velocity_derivative')

    def apply_velocity_update(self, update: MyUpdate, spec: ComponentUpdateSpec, **kwargs):
        """Apply a velocity update."""
        return update_component(self, update, spec, 'velocity', 'velocity_derivative')

    def apply_state_update(self, update: MyUpdate, spec: ComponentUpdateSpec, **kwargs):
        """Apply all state updates in sequence."""
        # Note: DO NOT advance self.t here. Time is managed by the integrator.
        position_spec = PositionUpdateSpec(derivative_dt=spec.derivative_dt, blend=spec.blend)
        self.apply_position_update(update, position_spec, **kwargs)
        self.apply_velocity_update(update, spec, **kwargs)
        return self
```

**Protocol Methods:**
- `initializeNewState()` — Create a fresh state for the next step
- `apply_position_update()` — Position update (often semi-implicit with velocity)
- `apply_velocity_update()` — Velocity update
- `apply_quantity_update()` — Other field updates
- `apply_state_update()` — General state update (calls the above in sequence)

### 4. Define Your Right-Hand Side (RHS) Function

The RHS function receives the current system and returns an update structure plus optional auxiliary values:

[example:run quickstart]: #
```python
def my_rhs(system: MySystem, dt: float, verbose: bool = False) -> tuple:
    """
    Compute derivatives and auxiliary values.

    Returns:
        (update: MyUpdate, aux: tuple)
    """
    state = get_reference_state(system)

    # Compute derivatives
    dx_dt = state.velocity
    dv_dt = -(state.spring_constant / state.mass) * state.position

    # Auxiliary values (optional, for logging/analysis)
    kinetic_energy = 0.5 * state.mass * state.velocity**2
    potential_energy = 0.5 * state.spring_constant * state.position**2

    return (
        MyUpdate(dx_dt=dx_dt, dv_dt=dv_dt),
        (kinetic_energy, potential_energy)
    )
```

This plain callable is all most schemes need. Split methods take a
**structured RHS** instead: `IMEXRHS(explicit=, implicit=)` for the additive
split `f = f_E + f_I` (IMEX Euler, ARK3/ARK4, SBDF2/3, CNAB2), or `SemilinearRHS(linear=,
nonlinear=)` for the semilinear split `f = L·y + N`. Both remain callable as
the combined `f`, so a scheme that only needs the full right-hand side treats
the split as fully implicit; a scheme that needs a split the RHS does not
declare fails before the solve with an error naming the missing capability.
See [structured RHS options](../docs/options.md).

### 5. Choose an Integration Scheme and Integrate

[example:run quickstart]: #
```python
from warpSPHIntegrators import get_scheme
from warpSPHIntegrators.schemes import IntegrationSchemeType

# Create initial system
initial_state = MyState(
    position=torch.tensor([1.0]),
    velocity=torch.tensor([0.0]),
    mass=torch.tensor([1.0]),
    spring_constant=torch.tensor([5.0])
)
system = MySystem(state=initial_state, t=0.0)

# Get an integrator
integrator = get_scheme(IntegrationSchemeType.rungeKutta4)

# Integrate one step
dt = 0.01
result = integrator.function(
    system,
    dt=dt,
    f=my_rhs,
    verbose=False
)

# Access results
next_system = result.state  # IntegrationResult.state
last_stage = result.stages[-1]  # Last StageResult
aux_values = last_stage.aux  # Auxiliary output from RHS
rhs = my_rhs  # Used by the examples below
n_steps = 6
```

## Return Type: `IntegrationResult`

All integrator functions return an `IntegrationResult` frozen dataclass:

[example:run quickstart]: #
```python
from warpSPHIntegrators.state import IntegrationResult, StageResult

result: IntegrationResult = integrator(system, dt=0.01, f=my_rhs)

# Fields:
result.state        # The new system state after integration
result.stages       # List[StageResult] — all intermediate stages

# Each stage:
stage: StageResult = result.stages[-1]
stage.aux           # Auxiliary values returned from RHS
stage.update        # The k-value (derivative) used at this stage
```

`result.error`, `result.history` and `result.solver_diagnostics` hold optional
estimate, history and solve information. There is no `result.rhs_evaluations`;
solver work is recorded in each diagnostic.

This replaces the older tuple return format and provides a clear, self-documenting API.

## Advanced Usage

### Multi-Stage Systems

For systems with multiple coupled components, use multiple field types:

[example:run quickstart]: #
```python
from warpSPHIntegrators.state import copied

@dataclass
class ComplexState(BaseState):
    # Position-velocity pair
    position: torch.Tensor = integrated('dp_dt', tags=('position',))
    velocity: torch.Tensor = integrated('dv_dt', tags=('velocity',))

    # Additional quantities
    energy: torch.Tensor = integrated('de_dt', tags=('energy',))
    temperature: torch.Tensor = constant(tags=('temperature',))

    # Metadata
    particle_id: int = copied()
```

### Custom Update Logic

`custom()` marks a field outside generic integration updates. `clone()` preserves
it through clone dispatch, while `initializeNewState()` clears it. Your system's
initialization/finalization hooks restore or recompute its value.
There is no `apply_fn` hook — the field is handled by your own `apply_*_update` methods
and lifecycle hooks.

[example:skip Supply your custom field lifecycle rule]: #
```python
@dataclass
class MyState(BaseState):
    custom_field: Any = custom(default=None)

@dataclass
class MySystem(BaseIntegrationSystem):
    state: MyState = reference_state()
    t: float = 0.0

    def initializeNewState(self, *args, **kwargs):
        fresh = get_reference_state(self).initializeNewState()
        fresh.custom_field = my_own_rule(get_reference_state(self).custom_field)
        return MySystem(state=fresh, t=self.t)
```

If what you need is "recomputed every stage, and the final state should keep the last
stage's value" — summation density, pressure, a smoothing length — use `copied()`
instead. The integrator carries those over for you when the step is finalized.

### Passing Extra Arguments to RHS

[example:run quickstart]: #
```python
def advanced_rhs(system, dt, config: dict, verbose: bool = False):
    """RHS with extra parameters."""
    state = get_reference_state(system)
    update = MyUpdate(dx_dt=state.velocity,
                      dv_dt=-config['param'] * state.position)
    return update, None

# Call with extra kwargs
result = integrator.function(
    system,
    dt=0.01,
    f=advanced_rhs,
    config={'param': 42},
    verbose=True
)
```

### Implementing Custom State Behaviors

There are exactly four dispatch points — `apply_position_update`, `apply_velocity_update`,
`apply_quantity_update`, `apply_state_update`. There is no dispatch on arbitrary tag
names, so an extra field is routed through one of those four (`apply_quantity_update`
is the usual home) rather than through a method named after its tag:

[example:skip Custom quantity sketch requires its corresponding update type]: #
```python
@dataclass
class MyState(BaseState):
    energy:  torch.Tensor = integrated('dedt', tags=('quantity',))
    entropy: torch.Tensor = integrated('dsdt', tags=('entropy',))

class MySystem(BaseIntegrationSystem):
    def apply_quantity_update(self, update, spec, **kwargs):
        update_component(self, update, spec, 'quantity', 'quantity_derivative')
        update_component(self, update, spec, 'entropy', 'entropy_derivative')
        return self
```

Tags select *which field* `update_component` reads and writes; they do not select which
method runs.

## Example: Damped Harmonic Oscillator with Feedback

See [integrators.ipynb](../../examples/notebooks/integrators.ipynb) for the complete interactive example. This example demonstrates:

- Custom state with multiple field types
- Energy-dependent feedback (spring constant varies with stored energy)
- Comparison of three integration schemes (RK4, RK2, Forward Euler)
- Visualization of phase plot, energy evolution, and trajectories

**Example Output:**

![Integration schemes comparison: Phase plot and energy evolution](../assets/example.png)

The visualization shows:
- **Phase Plot (top-left)**: How position and velocity evolve together
- **Energy (top-right & bottom-right)**: Kinetic, potential, and total energy over time
- **Position/Velocity Trajectories**: Individual component evolution for each scheme

## Integrator Image Gallery

| Order | Modified Harmonic Oscillator | Integrator Comparison |
|------:|-------------------------------|-----------------------|
| 1 | ![Modified harmonic oscillator: order 1 integrators](../assets/modified_harmonic_oscillator_order_1_integrators.png) | ![Integrator comparison for order 1](../assets/integrator_comparison_order_1.png) |
| 2 | ![Modified harmonic oscillator: order 2 integrators](../assets/modified_harmonic_oscillator_order_2_integrators.png) | ![Integrator comparison for order 2](../assets/integrator_comparison_order_2.png) |
| 3 | ![Modified harmonic oscillator: order 3 integrators](../assets/modified_harmonic_oscillator_order_3_integrators.png) | ![Integrator comparison for order 3](../assets/integrator_comparison_order_3.png) |
| 4 | ![Modified harmonic oscillator: order 4 integrators](../assets/modified_harmonic_oscillator_order_4_integrators.png) | ![Integrator comparison for order 4](../assets/integrator_comparison_order_4.png) |
| 5 | ![Modified harmonic oscillator: order 5 integrators](../assets/modified_harmonic_oscillator_order_5_integrators.png) | ![Integrator comparison for order 5](../assets/integrator_comparison_order_5.png) |

### Newmark demo figures for the default oscillator case

These match the gallery style used for the drift / phase plots of the other schemes, but specifically highlight the second-order Newmark family on the repo’s default oscillator demo.

| Plot | Figure |
|------|--------|
| Modified oscillator with the second-order family | ![Newmark family on the default oscillator demo](../assets/newmark_modified_harmonic_oscillator_order_2_integrators.png) |
| Difference from the reference 5th-order solver | ![Newmark difference plot against the reference Nystrom 5th-order scheme](../assets/newmark_integrator_comparison_order_2.png) |

### Implicit schemes in the default oscillator comparison

![Phase, position, hidden-energy, and reference-energy comparison for the plotted implicit schemes](../assets/all_implicit_schemes_default_demo.png)

## Stability Regions and Stiff Problems

For the Dahlquist test equation $y' = \lambda y$, a stability region is the set of
$z = dt\lambda$ for which the numerical solution stays bounded. The green region in
the tableau plot and the orange region in the BDF plot are the computed regions for
the methods' propagated solutions; they serve as a regression check on the registered
tableaus and BDF coefficients.

![Dahlquist stability regions for implemented explicit and diagonally implicit tableau methods](../assets/dahlquist_stability_tableau_methods.png)

![Dahlquist stability regions for BDF1 through BDF5](../assets/dahlquist_stability_bdf_methods.png)

Run `conda run -n warp python benchmarks/stability_gallery.py` to regenerate these
figures. Newmark and the Verlet family are second-order oscillator methods, so their
relevant stability domain is parameterized by $dt^2\omega^2$, not scalar Dahlquist
$z$. IMEX methods likewise have a two-parameter region $z_{explicit}, z_{implicit}$
that depends on the caller's chosen split; plotting either as a one-parameter region
would be misleading.

![Two-parameter IMEX stability slices: IMEX Euler, ARK3(2)4L[2]SA, ARK4(3)6L[2]SA over $z_{implicit}$ slices in the $z_{explicit}$ plane](../assets/imex_stability_slices.png)

![Undamped oscillator amplification stability for Newmark and Verlet-family methods](../assets/oscillator_stability_newmark_verlet.png)

The plot uses the spectral radius of the linear oscillator amplification matrix in
the dimensionless variable $dt\omega$. Leap Frog, Velocity Verlet, and Symplectic
Euler are bounded through $dt\omega=2$; average-acceleration Newmark is unconditionally
bounded for this undamped linear problem, while linear-acceleration Newmark is bounded
through $dt\omega=\sqrt{12}$.

With damping, the amplification matrix gains the dimensionless damping
$c = 2\zeta\,dt\omega$ and the stability domain is two-parameter. The gallery below
shows $\log_{10}\rho(h\omega, \zeta)$ for $h\omega \in [0, 8]$ and $\zeta \in [0, 1]$
with the $\rho = 1$ boundary contoured (the same closed-form matrices as the test
suite's one-step cross-checks, in `warpSPHIntegrators.analysis.stability`). Damping extends
velocity Verlet's region — at $h\omega = 2.5$ the stable window is
$0.5055 < \zeta < 0.8$ — but it cannot rescue Leap Frog: its damping term is
evaluated at the *old* velocity, so it is itself an explicit update unstable for
$c > 2$. Newmark (average acceleration) is neutrally stable undamped for every
$h\omega$ and asymptotically stable for any $\zeta > 0$.

![Damped oscillator stability: log10 spectral radius over (dt*omega, zeta) for Newmark and the Verlet family, rho = 1 boundary contoured](../assets/oscillator_stability_damped_newmark_verlet.png)

Run `conda run -n warp python benchmarks/oscillator_stability_gallery.py` to
regenerate both figures.

### Nonlinear and stiff benchmarks

The benchmark suite uses these problem factories from `warpSPHIntegrators.testing`.

- `stiff_relaxation_problem(rate, forcing, sign)` — Prothero–Robinson with a
  configurable smooth target; `sign=-1` is the *unstable* variant (positive
  eigenvalue) whose exact solution is still the target.
- `stiff_damped_oscillator_problem(omega, c)` — separates high-frequency stiffness
  from true dissipative stiffness; closed-form exact solution in all three damping
  regimes.
- `van_der_pol_problem(mu)`, `robertson_problem()`, `diffusion_problem(n)` — limit
  cycle, stiff chemistry (invariants: mass conservation, positivity, monotone
  $y_3$, quasi-steady $y_2$), and spectral-stiffness diffusion on Laplacian
  eigenvectors, respectively.

`conda run -n warp python benchmarks/stiff_benchmark_suite.py` regenerates the
accuracy/cost figure below (all parameters and the JFNK settings are stated in the
script's docstring): error vs $dt$ on the four stiff benchmarks, with the explicit
methods' walls marked where the step restriction is actually active, per-step
RHS-evaluation and GMRES-iteration panels, and the van der Pol energy evolution
(settling orbits fill a bounded band; the diverging ones leave the axis).

![Phase 8 stiff benchmark suite: error vs dt on Prothero-Robinson, diffusion, van der Pol, and Robertson kinetics, per-step RHS and GMRES cost, and van der Pol energy vs time](../assets/stiff_benchmark_suite.png)

Two behaviors in the plotted configurations:

- **Robertson needs a bootstrap.** The initial quasi-steady layer (width $\sim10^{-3}$)
  is not crossable from $y(0) = (1,0,0)$ at $dt \ge 0.02$; ten $dt = 0.001$ steps
  put the solution on the quasi-steady manifold first. Backward Euler at
  $dt \ge 2$ then converges each nonlinear solve to an unstable discrete fixed
  point of the stiff quadratic and diverges — BE inaccuracy above the fast scale
  (fast eigenvalue $\sim 2.2\times10^{3}$), not a solver failure.
- **ESDIRK6's stability function has a pole at $z = 1$** (the stiffly-accurate
  $\gamma = 1$ stage), so it diverges on the *unstable* Prothero–Robinson variant
  at $z = +5$ even though it is A-stable. On that problem only BE/BDF-type methods
  track the solution, and there the explicit wall is the point: DP5 amplifies the
  unstable mode by $R(+5) = 117$ per step.

### Solver and stabilized methods comparisons

![RKC and RKL compared with implicit baselines](../assets/rkc_benchmark.png)

![JFNK preconditioner size sweep](../assets/jfnk_preconditioner_benchmark.png)

![Coupled Runge–Kutta benchmark](../assets/blockrk_benchmark.png)

[Stabilized comparison](../../benchmarks/rkc_benchmark.py) · [JFNK benchmark](../../benchmarks/jfnk_preconditioner_benchmark.py) · [Coupled RK benchmark](../../benchmarks/blockrk_benchmark.py)
