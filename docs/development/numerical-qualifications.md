# Numerical qualifications

These notes record source transformations, supported numerical contracts and
reproduction entry points. The method ledger owns candidate dispositions and
source identities. Local run receipts and timings belong under ignored `.tmp/`.
The original validation reports are available at the 0.7.1 Git checkpoint.
[Method ledger](../plans/method-dispositions.md) · [Historical reports](https://github.com/wi-re/warpSPHIntegrators/tree/33df9b9418fdf2a9baf50ff4203d32f60bd971a1/docs/development)

## BDF startup and spatial preconditioning

BDF2 defaults to DP5 startup and accepts `startup='implicit'` for TR-BDF2.
BDF3–5 use order-matched implicit RK starters on the default path. The stiff
startup benchmark distinguishes the starter's decay from the warm BDF map.
Stage-block diagonal coupling helps reaction problems. Mesh-refined diffusion
requires an operator-aware preconditioner in the recorded scale case. A shifted
spatial ILU passed that one-dimensional test against direct sparse LU, with the
original true-residual, work and memory limits. General SPH spatial assembly and
performance belong to the application. The recorded warm-start comparisons
showed no consistent reduction in solve work.
[Startup benchmark](../../benchmarks/stiff_startup.py) · [Spatial scale benchmark](../../benchmarks/implicit_scale.py)

## Registered three-stage collocation

Gauss-Legendre 3 advances at order six with a same-node order-two companion and
exponent three. Radau IIA s=3 advances at order five. Its order-three solution
companion uses `(-1, b - e @ A)` with one null-stage evaluation and exponent
four. The source applies a shifted-Jacobian filter to its increment-based
defect. The library uses the derived unsmoothed solution weights. The tests
check the actual nonlinear main and companion orders and finite-difference
gradients, including stage-block preconditioning.
[Source oracle](../../scripts/coefficients/wave9/oracle.json) · [Registered regressions](../../tests/test_firk_wave9.py)

## Parameterized collocation

The shifted Legendre basis supports Gauss and Radau stages 2–9. Collocation
and quadrature identities establish the high orders when the float64 solve
floor prevents a useful slope fit. Gauss uses a same-node companion of order
s−1. Radau adds a null stage and extrapolation weights for an unsmoothed
companion of order s. The real Schur preconditioner supports coupled 2×2
blocks and upper couplings. The spatial gate checks true residuals and
agreement with a direct reference solve.
[Independent coefficients and steps](../../scripts/coefficients/wave9/higher_stages.json) · [Factory and Schur regressions](../../tests/test_collocation_factory.py)

## Physical splitting

Yoshida uses the published fourth-order triple-jump coefficients and applies
its negative dissipative substeps to a static exact linear flow under a
configurable norm bound. Lie–Trotter and Strang use one-step child methods.
Component clocks and grouped finalizer inputs belong to the wrapper contract.
The oscillator and linear Burgers controls qualify those specific consumers.
[Design and activation conditions](operator-splitting-design.md) · [Splitting regressions](../../tests/test_operator_splitting.py)

## Generalized-alpha

Carry accepted **algorithmic acceleration** in history. Refreshing it from
the physical RHS at every step reduces the order of damped variants in the
resolved two-mass control. The rho-infinity=1 Newmark parity check uses a
linear force. The implementation follows Chung–Hulbert and uses old-state
alpha weights, the complements of PETSc's new-state weights. The pinned
OrdinaryDiffEq Newmark 2.4.0 audit found a different beta expression
`(1/2 + alpha_f - alpha_m)^2 / 4` instead of the classical
`(1 + alpha_f - alpha_m)^2 / 4`, plus a gamma guard that excludes rho=0.
[Structural example](../docs/structural-demo.md) · [Regression tests](../../tests/test_generalized_alpha.py) · [Historical source audit](https://github.com/wi-re/warpSPHIntegrators/blob/33df9b9418fdf2a9baf50ff4203d32f60bd971a1/docs/development/structural-demo-validation.md#source-audit-why-a-consumer-matters)

## Variable-step Adams

The independent divided differences match the Lagrange-integrated predictor,
corrector and defect weights on uniform and irregular grids. AB uses exponent
p and variable ABM uses p+1. The package's ABM error has the opposite sign to
the source raw difference. During DP5 startup the estimate compares against
the predictor supported by available history, so its exponent ramps. Fixed
ABM5 uses classical AB5/AM5 PECE with a DP5 starter and no embedded estimate.
[Source oracle](../../scripts/coefficients/wave10/variable_adams.json) · [Regression tests](../../tests/test_variable_adams.py)

## Adaptive Adams

The oracle executes source mature accepted-order selection and divided
differences. Package target orders are 3–5. The upper defect uses the actual
corrected endpoint derivative and an extra history rate. Startup uses the
available-history comparison. Promotion waits for warm accepted history, then
changes order by at most one and holds the step after a change. The source's full
1–12 controller, startup, FSAL transfer and rejection restoration remain separate.
[Source oracle](../../scripts/coefficients/wave10/adaptive_adams.json) · [Regression tests](../../tests/test_adaptive_adams.py)

## NDF

The fixed-target factory supports orders 1–5 with the source QNDF warm
kernel, defect and R×U history transform. NDF5's constant-step main map equals
BDF5. Alternating ratios 5/3 and 3/5 can amplify an NDF5 computational mode even
though both ratios are below two. The package holds blocks of equal steps and
restarts history after rapid changes. This bounds the tested control.
[Warm-kernel oracle](../../scripts/coefficients/wave10/ndf.json) · [Regression tests](../../tests/test_ndf.py)

## Adaptive NDF

The oracle checks mature order and step proposals. The package waits for p+2
equal accepted steps, changes order by at most one and holds the step afterward.
Zero main defect does not trigger promotion. The runner owns rejection and
rollback. Upstream QNDF retry-order and derivative-discontinuity policies are
outside the implemented controller.
[Controller oracle](../../scripts/coefficients/wave10/ndf_controller.json) · [Regression tests](../../tests/test_adaptive_ndf.py)

## MEBDF2 and CNLF2

MEBDF2 is a three-stage, order-two, L-stable SDIRK map with a stage at t+2h.
CNLF2 needs accepted history after its IMEX-Euler starter to recover order two.
The implicit leapfrog map has a parasitic mode and lacks L-stability. Repeated
cold calls measure startup, so the historical TVD result for CNLF2 does not
characterize its warm map.
[Step oracle](../../scripts/coefficients/wave10/implicit_extensions.json) · [Regression tests](../../tests/test_implicit_extensions.py)

## Relaxed Chebyshev clocks

Fixed RKC/RKL stage times follow the recurrence's first-order consistency nodes.
Equally spaced clocks reduced RKC2 and RKL2 to first order on nonautonomous
controls. Reverse propagation of the recurrence yields finalizer weights.
Copied fields still come from the last evaluated stage, with no extra endpoint
evaluation. The before/after script compares actual historical and current
implementations.
[Clock audit](../../benchmarks/rkc_clock_audit.py) · [Regression tests](../../tests/test_rkc.py)

## Stabilized Legendre and Gegenbauer

RKL1/2 and RKG1/2 support supplied negative-real spectral bounds. Gegenbauer
sizing uses half the full polynomial interval. The unscaled main-minus-Euler
estimate has exponent two. Endpoint refresh costs one additional RHS evaluation
and the retained stages and graphs still grow with stage count.
[Source oracle](../../scripts/coefficients/wave11/stabilized.json) · [Regression tests](../../tests/test_stabilized_backend.py)

## Orthogonal stabilized methods

ROCK4 source counts 133 and 152 have unstable interior bands near z=−8 and are
excluded. The package limits the ROCK4 and SERK2 radius selectors with margins
of 0.95 and 0.9 respectively. ROCK2 and RKMC use a conservative inverse with s−1.
These limits apply to supplied negative-real spectra. Critical-point checks are
needed alongside sampling for the table-driven polynomials.
[Source oracle](../../scripts/coefficients/wave11/orthogonal_stabilized.json) · [Spectral screen](../../benchmarks/orthogonal_stability.py) · [Regression tests](../../tests/test_orthogonal.py)

## Nyström

The qualified generalized Nyström maps have separate component
quadratures. RKN4 stays excluded because the velocity map misses its claimed
order. Velocity-independent methods require an acceleration independent of
velocity. The coefficient generator checks the shipped data against the
independent source cases.
[Source oracle](../../scripts/coefficients/wave12/nystrom.json) · [Regression tests](../../tests/test_nystrom.py)

## Improved Nyström

IRKN3/4 use the source warm recurrences with a corrected initial history.
The fourth-order starter supplies physical endpoint accelerations and evaluates
old substages at their own locations and times. Reusing a force at an old
position with a shifted time breaks the nonautonomous startup. Exact Taylor-jet
residuals check consistency independently of the trajectory tests.
[Original source audit](irkn-source-audit.md) · [Corrected oracle](../../scripts/coefficients/wave12/irkn_corrected.json) · [Taylor-jet checks](../../scripts/coefficients/wave12/irkn_order.json)

## Parallel DIRK

PDIRK44 executes serially. The first two stages are independent and the second
pair depends on the first. Source output weights are reordered to match stage
order. For real x, denominator magnitude squared minus numerator magnitude
squared of R(ix) is x⁶(16x²+119), with poles at 2 and 3/2. Together with
R(infinity)=0 this establishes A- and L-stability. Copied fields use an endpoint
refresh because the last stage is at c=1/3.
[Source oracle](../../scripts/coefficients/wave12/pdirk.json) · [Regression tests](../../tests/test_parallel_dirk.py)

## Linearized Rosenbrock

The pinned Rosenbrock pair's third-stage time term requires h×gamma×f_t.
Autonomous time augmentation identifies the missing factor and the forced
oracle retains both original and corrected maps. W6S4OS uses the pinned
coefficients. The full-JVP family differentiates the frozen Jacobian's
dependence on the base state, including the Hessian terms the legacy ROS3P
adjoint omits.
[Source oracle](../../scripts/coefficients/wave11/rosenbrock.json) · [Regression tests](../../tests/test_linearized.py)

## Exponential operators

ETDRK2 has the same main map as ETD2RK. The qualified HochOst4 map uses the
cached branch because the pinned Krylov branch loses order. EPIRK5s3 remains
excluded after failing the augmented order control. Full-Jacobian methods
augment time to recover nonautonomous order. Formal source traces supply
operator coefficients and the independent dense oracle checks actual maps.
[Source oracle](../../scripts/coefficients/wave11/exponential.json) · [Operator traces](../../scripts/coefficients/wave11/exponential_programs.json) · [Regression tests](../../tests/test_exponential_rk.py)

## Extrapolation

Euler uses Romberg subdivisions and even midpoint uses harmonic subdivisions.
The comparison drops the coarsest column, with Euler as the order-two midpoint
comparison. The exponents are p for Euler, p−1 for midpoint above order two
and 2 at order two. Both order-two main maps equal explicit midpoint. The
fixed-target factory retains full-stage data and uses a shared initial rate.
Upstream adaptive-order selection and threaded columns remain separate.
[Source oracle](../../scripts/coefficients/wave13/extrapolation.json) · [Regression tests](../../tests/test_extrapolation.py)

## Algorithm switching

The selector receives an owned state probe and the last accepted zero-based
index. Changes cold-start the selected child. Rejection preserves accepted
choice and history, and the runner delegates accepted control to the selected
child. FSAL reuse is disabled. The upstream CompositeAlgorithm cache-transfer
controller is outside this contract.
[Switching contract](../docs/algorithm-switching.md) · [Regression tests](../../tests/test_algorithm_switch.py)

## Expanded Runge-Kutta

The pinned low-storage recurrences are expanded to ordinary full-stage RK.
Formal order, source clocks and nonlinear maps qualify 54 main maps and 19
companions. The screen lists failed consistency/order controls and its
binary64 qualification limits. Native low-storage execution has a separate
state, finalization and AD contract.
[Screening results](../../scripts/coefficients/wave16/screen.json) · [Source oracle](../../scripts/coefficients/wave16/oracle.json) · [Regression tests](../../tests/test_expanded_rk.py)

## SSP and explicit source qualifications

SSP coefficients require a suitable forward-Euler monotonicity bound. The
periodic upwind-advection TVD screen measures a particular discretization and
its tested profiles. Use the SSP guarantee and the measured model bound for
their respective purposes. SSPRK932 has a qualified fixed-step main map. Its
source comparison fails the embedded-weight checks. SSPRKMSVS32/43 require
constant-step accepted history. The low-storage SSP source maps retain stages
for the full-state finalizer and gradient contracts.
[TVD regression](../../tests/test_tvd.py) · [SSP history regressions](../../tests/test_multistep.py)

BS5 uses the source's normalized `bhat` comparison. Alshina3 and SIR54 ship
without an embedded estimate because their source control weights do not
describe normalized comparison solutions. DP8 and Feagin methods also ship
without embedded estimates. RKO65's first derivative has zero direct weight
and its one-stage paths into the weighted update cancel. The reuse analysis
checks the resulting full-order reuse on a forced trajectory.
[Explicit coefficients](../../src/warpSPHIntegrators/schemes/coefficients/explicit.py) · [Explicit convergence](../../tests/test_convergence.py) · [Reuse regression](../../tests/test_step_reuse.py) · [Independent wave 7 steps](../../scripts/coefficients/wave7/onestep_wave7_out.txt)

## DIRK source qualifications

The expansion uses the pinned pure implicit tableaux. Stage clocks use row
sums for Kvaerno3/4/5, ESDIRK5(4)7L[2]SA2 and SSPSDIRK2, correcting the
source's inconsistent stored nodes. Cash4 and SFSDIRK4 also use consistent
row-sum clocks. Embedded solution weights use `b - btilde` when the source
stores error weights. ARS222 and ARS232 keep distinct public identifiers
with the same implicit tableau. The pinned SDIRK22 algorithm constructor
returns Trapezoid, so its unused tableau does not establish an executable
source method.

Kvaerno4 and SSPSDIRK2 are A-stable with nonzero stiff limits. SFSDIRK4–8
have order four and a bounded stability region. Some stage clocks fall
outside the step interval. Fine-grid ESDIRK6(5)9L[2]SA errors can hit the
roundoff floor, so its convergence checks use resolved refinement grids.
[Source reconstruction and comparisons](../../scripts/coefficients/wave8/exact_values.py) · [DIRK regression](../../tests/test_dirk.py) · [Stiff stability regressions](../../tests/test_stiff.py)
