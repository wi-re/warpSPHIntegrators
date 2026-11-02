"""`priorStep` reuse must deliver exactly the order the library predicts.

The prediction lives in `integrators.reuse` and is derived from the Butcher tableau
(or recorded by hand for the schemes that have none). These tests are what makes that
prediction trustworthy: for every scheme, the order measured *with* reuse has to match
`scheme.reuse_order`, on both an autonomous and a non-autonomous problem.

They also pin the contract around the feature: schemes that cannot reuse must warn and
ignore rather than silently produce garbage, and the warning must fire when -- and only
when -- reuse actually costs order.
"""

import warnings

import pytest
import numpy as np

from warpSPHIntegrators.solvers import JFNKSolver
from warpSPHIntegrators import get_scheme
from warpSPHIntegrators.analysis import is_fsal, step_reuse_order, supports_step_reuse
import warpSPHIntegrators.testing as testing
from warpSPHIntegrators.analysis import step_reuse_analysis

from conftest import ORDER_TOLERANCE, dts_for, order_of, problem


#: The FSAL tableaus. Reuse on these is exact, not merely harmless: the reused stage
#: is f(t^{n+1}, y^{n+1}). The 24 DIRK entries are stiffly accurate with an explicit
#: first stage, so the implicit analogue of FSAL holds for them too. The
#: difference for those is exact only up to the JFNK solve's last-bit sensitivity
#: (~1e-11: the reused stage perturbs the next implicit stage's initial guess by a
#: roundoff, and the nonlinear solve lands on a different last-bit iterate), rather
#: than the ~1e-14 the all-explicit FSAL pairs reach -- hence the exactness tolerance
#: in `test_fsal_reuse_is_free` is sized for the JFNK level.
FSAL_SCHEMES = ['Bogacki-Shampine 3(2)', 'Dormand-Prince 5(4)',
                # The wave-6 ODE tableaus (docs/development/plan-reconciliation-2026-10-23.md, 2026-10-13):
                # the six embedded pairs are FSAL (c_s == 1, a[-1] == b_main),
                # and so are the three fixed-step MSRK5/MSRK6/SIR54 (their last
                # row IS the weight vector).
                'Tsit5 5(4)', 'OwrenZen3 3(2)', 'OwrenZen4 4(3)', 'OwrenZen5 5(4)',
                'BS5 5(4)', 'Stepanov5 5(4)',
                'MSRK5', 'MSRK6', 'SIR54',
                # Wave 7 (docs/development/plan-reconciliation-2026-10-23.md, 2026-10-13): of the eleven new
                # high-order tableaus only Vern6 6(5) is FSAL (c_s == 1 and its
                # last row IS the main weight vector); the other Verner pairs,
                # TsitPap8 and the plain DP8/Feagin tableaus are not.
                'Vern6 6(5)',
                'Trapezoidal (Crank-Nicolson)', 'TR-BDF2',
                'ESDIRK3(2)4L[2]SA', 'ESDIRK4(3)6L[2]SA']

# Wave 8: the 20 explicit-first-stage, stiffly accurate DIRKs.
FSAL_SCHEMES += [
    'Kvaerno3', 'Kvaerno4', 'Kvaerno5', 'KenCarp3', 'KenCarp4', 'KenCarp47',
    'KenCarp5', 'KenCarp58', 'ESDIRK3(2)5L[2]SA', 'ESDIRK4(3)6L[2]SA2',
    'ESDIRK4(3)7L[2]SA', 'ESDIRK5(4)7L[2]SA2', 'ESDIRK5(4)I8L[2]SA',
    'ESDIRK6(5)9L[2]SA', 'ARS222', 'ARS232', 'ARS343', 'ARS443', 'BHR553',
    'CFNLIRK3',
]


@pytest.mark.parametrize('name', FSAL_SCHEMES)
def test_fsal_tableaus_have_matching_endpoint_and_explicit_first_stage(name):
    s = get_scheme(name)
    fn = s.function
    tab = getattr(fn, 'dirkTableau', None)
    if tab is None:
        tab = fn.butcherTableau
    b = tab.b[0] if isinstance(tab.b, tuple) else tab.b
    assert np.allclose(tab.a[0], 0.0, atol=1e-13, rtol=0)
    assert tab.c[0] == pytest.approx(0.0, abs=1e-13)
    assert tab.c[-1] == pytest.approx(1.0, abs=1e-13)
    assert np.allclose(tab.a[-1], b, atol=1e-13, rtol=0)


#: On the linear autonomous oscillator, SSPRK(10,4)'s a[-1] weights satisfy the
#: stability-polynomial third-order condition w . (a . c) = 1/6 exactly (they fail
#: only the node-value condition w . c^2 = 11/36 != 1/3), so the stale k0 sits
#: O(dt^5) away from f(t^{n+1}, y^{n+1}) there and reuse measures a full 4.00 --
#: one above the (guaranteed) prediction of 3. The prediction is sharp where the
#: node-value defect is visible: 3.00 on the forced non-autonomous problem and
#: 2.98 on Kepler, so the degrading-reuse warning is not needless.
REUSE_EXACT_ON_LINEAR_AUTONOMOUS = {'SSPRK(10,4)'}

#: Wave 7 (docs/development/plan-reconciliation-2026-10-23.md, 2026-10-13): reuse orders that are pre-asymptotic
#: on every grid affordable in double precision. The reuse recurrence's leading
#: error term is one degree below the nominal order, so at the finest usable dt
#: pair the measured slope sits up to ~0.5 below the asymptotic prediction
#: (Vern9 9(8) measures 5.49-5.54 against a prediction of 6 on both problems, and
#: the same pair is the same on any grid -- the floor, not the grid, sets the
#: finest point). The standard `pred - 0.15` lower band therefore cannot hold for
#: these four; they get a relaxed one-sided band instead: measured >= pred - 0.6
#: (no order lost beyond the pre-asymptotic sag) and measured < order + 1 - 0.15
#: (nothing above the nominal order, so the warning threshold is still honest).
HIGH_ORDER_REUSE = {'Vern9 9(8)', 'DP8', 'Feagin10', 'Feagin12'}


@pytest.mark.parametrize('problem_name', ['oscillator', 'forced'])
def test_measured_reuse_order_matches_prediction(scheme, problem_name, step_sizes):
    if scheme.reuse_order is None:
        pytest.skip(f'{scheme.name} does not implement reuse')
    if is_fsal(scheme):
        pytest.skip(f'{scheme.name} is FSAL: reuse is bitwise exact, pinned by '
                    'test_fsal_reuse_is_free and the main-order tests')
    # The reuse order is asymptotic only on the standard grid for the oscillator
    # (Vern8 8(7) measures 4.34 on the coarser forced-style grid but 4.92 on the
    # standard one); forced uses the per-problem grid, where the standard grid
    # floors out for the high-order wave-7 tableaus.
    grid = step_sizes if problem_name == 'oscillator' \
        else dts_for(scheme.name, problem_name, step_sizes)
    order, errors = order_of(scheme, problem_name, grid, reuse=True)
    assert order is not None, f'{scheme.name} produced no usable errors: {errors}'
    lower = scheme.reuse_order - 0.6 if scheme.name in HIGH_ORDER_REUSE \
        else scheme.reuse_order - ORDER_TOLERANCE
    assert order >= lower, (
        f'{scheme.name} on {problem_name} with reuse: predicted order {scheme.reuse_order}, '
        f'measured {order:.2f}. The prediction in integrators.reuse is optimistic.'
    )


@pytest.mark.parametrize('problem_name', ['oscillator', 'forced'])
def test_reuse_prediction_is_not_pessimistic(scheme, problem_name, step_sizes):
    """A prediction below the truth would warn users off a reuse that is actually free."""
    if scheme.reuse_order is None or scheme.reuse_order >= scheme.order:
        pytest.skip(f'{scheme.name} loses no order under reuse')
    if scheme.name in REUSE_EXACT_ON_LINEAR_AUTONOMOUS and problem_name == 'oscillator':
        pytest.skip(f'{scheme.name} reuses losslessly on the linear autonomous problem '
                    '(see REUSE_EXACT_ON_LINEAR_AUTONOMOUS)')
    # Same grid choice as test_measured_reuse_order_matches_prediction: the reuse
    # order is asymptotic only on the standard grid for the oscillator.
    grid = step_sizes if problem_name == 'oscillator' \
        else dts_for(scheme.name, problem_name, step_sizes)
    order, _ = order_of(scheme, problem_name, grid, reuse=True)
    # The HIGH_ORDER_REUSE schemes are pre-asymptotic on the low side (their
    # measured slope sags below the prediction, see above), and on the coarse
    # grids the floor forces can still run the measured slope lands up to ~1
    # ABOVE the prediction (Feagin12 measures 7.04 against a prediction of 6 on
    # forced). So the pessimism check for them is "nothing above the nominal
    # order", not "nothing above the prediction".
    upper = scheme.order + 1 - ORDER_TOLERANCE if scheme.name in HIGH_ORDER_REUSE \
        else scheme.reuse_order + 1 - ORDER_TOLERANCE
    assert order < upper, (
        f'{scheme.name} on {problem_name}: predicted {scheme.reuse_order} under reuse but '
        f'measured {order:.2f}. The prediction is too pessimistic; it will warn needlessly.'
    )


@pytest.mark.parametrize('name', FSAL_SCHEMES)
@pytest.mark.parametrize('problem_name', ['oscillator', 'forced'])
def test_fsal_reuse_is_free(name, problem_name, step_sizes):
    """An FSAL pair must lose neither order nor accuracy when reuse is switched on."""
    s = get_scheme(name)
    assert is_fsal(s), f'{name} should be detected as FSAL from its tableau'
    assert supports_step_reuse(s)

    dts = dts_for(name, problem_name, step_sizes)
    # Exact FSAL equivalence is a property of converged implicit stages.
    # Default-solve noise reaches 1.2e-10 for the new high-order pairs;
    # use a strict solve instead of relaxing the equality tolerance. The
    # default-solve reuse orders remain covered by test_dirk.py.
    opts = {}
    if hasattr(s.function, 'dirkTableau'):
        opts['solver'] = JFNKSolver(tol=1e-12, gmres_tol=1e-12, newton_tol=1e-12,
                                   fd_eps=1e-6)
    order_off, errors_off = order_of(s, problem_name, dts, **opts)
    order_on, errors_on = order_of(s, problem_name, dts, reuse=True, **opts)
    assert order_on is not None, f'{name} on {problem_name}: no usable errors with reuse: {errors_on}'
    assert order_on >= order_off - ORDER_TOLERANCE

    # Not just the same order: with c_s == 1 and a[-1] == b the reused stage is the
    # same derivative that would have been recomputed, so the errors agree to
    # roundoff rather than merely scaling alike. The all-explicit FSAL pairs agree to
    # ~1e-14; the DIRK ones only to ~1e-11 (JFNK last-bit sensitivity), so the
    # tolerance is sized for the looser of the two. A genuinely broken reuse (wrong
    # stage, stale time) would move the error by O(dt) or worse, far beyond this.
    for e_off, e_on in zip(errors_off, errors_on):
        assert e_on == pytest.approx(e_off, rel=1e-5, abs=1e-11), (
            f'{name}: reuse changed the answer ({e_off:.6e} -> {e_on:.6e}); it should be exact'
        )


def test_non_fsal_schemes_are_not_claimed_as_fsal(scheme):
    """FSAL is `c_s == 1 and a[-1] == b`; nothing else may claim it."""
    if scheme.name in FSAL_SCHEMES:
        assert scheme.fsal
    else:
        assert not scheme.fsal, f'{scheme.name} is marked FSAL but is not one of {FSAL_SCHEMES}'


def test_supports_step_reuse_agrees_with_registry(scheme):
    assert supports_step_reuse(scheme) == scheme.supports_reuse
    assert step_reuse_order(scheme) == scheme.reuse_order


def test_single_stage_schemes_refuse_reuse():
    """Forward Euler under reuse becomes y^{n+1} = y^n + dt f(y^{n-1}) -- unstable.

    Consistency analysis alone would call it first order; it is not, because the
    two-step method it degenerates into has no stability region on the imaginary axis.
    The library must refuse rather than report an order.
    """
    s = get_scheme('Forward Euler')
    assert s.reuse_order is None
    assert not supports_step_reuse(s)
    assert 'stability' in step_reuse_analysis(s).reason

    # And the instability is real: reuse does not converge at all.
    order, _ = order_of(s, 'oscillator', testing.default_step_sizes(), reuse=True)
    assert order < 0.5, f'expected no convergence under reuse, measured order {order:.2f}'


@pytest.mark.parametrize('name', ['TVD RK3', 'TVD RK2', 'PEFRL', 'VEFRL',
                                  'Semi-Implicit Euler', 'Explicit Euler'])
def test_schemes_without_reuse_warn_and_ignore(name, step_sizes):
    """These four used to leak `priorStep` into the user's right-hand side (NOTES 2.9)."""
    s = get_scheme(name)
    assert s.reuse_order is None

    prob = problem('oscillator')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = s(prob.initial(), dt=0.05, f=prob.rhs, priorStep=('bogus', 'prior'))
    assert any(issubclass(w.category, RuntimeWarning) for w in caught), \
        f'{name} accepted a priorStep without warning'
    assert result.state is not None

    # Ignoring means ignoring: the answer must match the no-reuse run exactly.
    order_on, errors_on = order_of(s, 'oscillator', step_sizes, reuse=True)
    order_off, errors_off = order_of(s, 'oscillator', step_sizes)
    assert errors_on == pytest.approx(errors_off, rel=1e-12)


@pytest.mark.parametrize('name', ['TVD RK3', 'TVD RK2', 'PEFRL', 'VEFRL'])
def test_prior_step_does_not_leak_into_the_rhs(name):
    """`priorStep` must be popped, not forwarded into f / preprocess / postprocess."""
    seen = []
    prob = problem('oscillator')

    def strict_rhs(system, dt, **kwargs):
        seen.append(sorted(kwargs))
        assert 'priorStep' not in kwargs, f'{name} leaked priorStep into the RHS'
        return prob.rhs(system, dt)

    s = get_scheme(name)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        s(prob.initial(), dt=0.05, f=strict_rhs, priorStep=('bogus', 'prior'))
    assert seen, 'the right-hand side was never called'


def test_degrading_reuse_warns_once():
    """The warning names the order actually achieved, and does not repeat per step."""
    import warpSPHIntegrators.schemes.model as integration

    s = get_scheme('SSP RK3')
    assert s.reuse_order == 1 and s.order == 3
    integration._warned_reuse.discard(s.name)

    prob = problem('oscillator')
    system = prob.initial()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        prior = None
        for _ in range(5):
            result = s(system, dt=0.05, f=prob.rhs, priorStep=prior)
            system, prior = result.state, result.stages[-1]

    reuse_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert len(reuse_warnings) == 1, f'expected exactly one warning, got {len(reuse_warnings)}'
    message = str(reuse_warnings[0].message)
    assert 'from 3 to 1' in message, message
    assert 'Dormand-Prince' in message, 'the warning should point at the lossless alternative'


def test_lossless_reuse_does_not_warn():
    """Midpoint keeps its order under reuse, so opting in must be silent."""
    import warpSPHIntegrators.schemes.model as integration

    s = get_scheme('Midpoint')
    assert s.supports_reuse
    integration._warned_reuse.discard(s.name)

    prob = problem('oscillator')
    system = prob.initial()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        prior = None
        for _ in range(3):
            result = s(system, dt=0.05, f=prob.rhs, priorStep=prior)
            system, prior = result.state, result.stages[-1]
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]


@pytest.mark.parametrize("legacy_tuple", [False, True])
def test_quiet_prior_unpack_does_not_format_retained_particle_data(legacy_tuple):
    from warpSPHIntegrators.state import StageResult
    from warpSPHIntegrators.state.lifecycle import unpack_prior_step

    class QuietValue:
        def __repr__(self):
            raise AssertionError("quiet reuse must not format tensors or auxiliary state")

    update, aux = QuietValue(), QuietValue()
    prior = (update, aux) if legacy_tuple else StageResult(update=update, aux=aux)
    result = unpack_prior_step(prior, verbose=False)
    assert result[0] is update and result[1] is aux


@pytest.mark.parametrize("legacy_tuple", [False, True])
def test_verbose_prior_unpack_still_reports_reuse(legacy_tuple, capsys):
    from warpSPHIntegrators.state import StageResult
    from warpSPHIntegrators.state.lifecycle import unpack_prior_step

    prior = ("derivative", "auxiliary") if legacy_tuple else StageResult(update="derivative", aux="auxiliary")
    assert unpack_prior_step(prior, verbose=True) == ("derivative", "auxiliary")
    assert "Reusing prior stage" in capsys.readouterr().out
