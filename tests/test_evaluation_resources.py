"""Resource-sensitive oracles for stage, probe and continuation ownership."""
from contextlib import contextmanager

import pytest
import torch

from warpSPHIntegrators import TensorState, get_scheme, solve, tensor_rhs
from warpSPHIntegrators.adapters import RHS, SemilinearRHS, resolve
from warpSPHIntegrators.runtime import Continuation, Event
from warpSPHIntegrators.solvers import JFNKSolver, fd_matvec, jvp_matvec
from warpSPHIntegrators.state import (
    HistoryEntry, ResourceInvalidated, StageResult, StepHistory,
    current_evaluation, evaluation_resources, flatten_integrated, resource_scope,
)
from warpSPHIntegrators.state.evaluation import evaluate_in_scope
from warpSPHIntegrators.testing import ParticleState, ParticleSystem, ParticleUpdate


class Resources:
    def __init__(self, coefficient=.25):
        self.coefficient = coefficient
        self.entries = []
        self.active = []
        self.frozen = []

    @contextmanager
    def scope(self, request):
        # Handles are immutable snapshots; probe scratch is private to this entry.
        handle = (len(self.entries), self.coefficient)
        self.entries.append((request.kind, request.purpose, request.stage_path, handle))
        self.active.append(handle)
        try:
            yield handle
        finally:
            assert self.active.pop() == handle

    def freeze(self):
        frozen = Resources(self.coefficient)
        self.frozen.append(frozen)
        return frozen


def tensor(values, *, grad=False):
    return TensorState(torch.tensor(values, dtype=torch.float64, requires_grad=grad))


def particles():
    x = torch.tensor([1., 3., 2.], dtype=torch.float64)
    return ParticleSystem(ParticleState(x, x*.1, x*.2, x.new_tensor([.5, 1., 1.5])))


def particle_rhs(system, dt):
    s = system.state
    context = current_evaluation()
    # Deliberately compute in a different private order, return in input order.
    p = torch.tensor([2, 0, 1])
    q = torch.argsort(p)
    update = ParticleUpdate(*[-s.m[p]*getattr(s, name)[p] for name in ('x', 'u', 'e')])
    update = ParticleUpdate(*(getattr(update, name)[q] for name in ('dxdt', 'dudt', 'dedt')))
    aux = dict(ids=s.m.clone(), purpose=context.purpose if context else None,
               stage=context.stage_path if context else ())
    return update, aux


def test_nested_scopes_restore_context_after_failure_and_nested_sessions():
    assert current_evaluation() is None
    resources = Resources()
    with evaluation_resources(resources):
        with resource_scope('stage', key=3) as outer:
            with pytest.raises(ResourceInvalidated):
                with resource_scope('fd_probe'):
                    assert current_evaluation().stage_path == (3,)
                    raise ResourceInvalidated('coverage')
            assert current_evaluation() is outer
            with evaluation_resources(None):
                assert current_evaluation() is None
            assert current_evaluation() is outer
    assert current_evaluation() is None and resources.active == []


def test_rk_private_compute_order_preserves_input_updates_and_stage_identity():
    base = get_scheme('RK4')(particles(), .1, particle_rhs)
    resources = Resources()
    with evaluation_resources(resources):
        result = get_scheme('RK4')(particles(), .1, particle_rhs)
    torch.testing.assert_close(flatten_integrated(result.state), flatten_integrated(base.state), rtol=0, atol=0)
    assert [stage.aux[0]['stage'] for stage in result.stages] == [(0,), (1,), (2,), (3,)]
    for stage in result.stages:
        torch.testing.assert_close(stage.aux[0]['ids'], particles().state.m)


@pytest.mark.parametrize('kind', ['fd', 'jvp'])
def test_probe_actions_match_an_independent_dense_jacobian_and_leave_base_intact(kind):
    resources = Resources()
    state = tensor([.7, -.2])
    matrix = torch.tensor([[.2, -.1], [.3, .15]], dtype=torch.float64)
    calls = []
    def step(y):
        c = current_evaluation()
        calls.append((c.purpose, c.find('linearization').resource))
        return TensorState(matrix@y.y + .5)
    with evaluation_resources(resources), resource_scope('linearization', state=state) as linearization:
        initial = state.y.clone()
        G = initial - evaluate_in_scope('residual', step, state).y
        action = fd_matvec(step, state, initial, G) if kind == 'fd' else jvp_matvec(step, state)
        for v in (initial.new_tensor([1., 2.]), initial.new_tensor([-3., 1.])):
            expected = (torch.eye(2, dtype=v.dtype)-matrix)@v
            torch.testing.assert_close(action(v), expected, rtol=1e-7, atol=1e-8)
        repeated = evaluate_in_scope('residual', step, state).y
        torch.testing.assert_close(initial-repeated, G, rtol=0, atol=0)
        assert all(handle == linearization.resource for _, handle in calls)
        assert f'{kind}_probe' in [purpose for purpose, _ in calls]
        torch.testing.assert_close(state.y, initial, rtol=0, atol=0)


@pytest.mark.parametrize('kind', ['fd', 'jvp'])
def test_jfnk_preconditioner_uses_the_same_linearization_as_probes(kind):
    resources = Resources()
    base_handles, probe_handles, prec_handles = [], [], []
    def step(y):
        c = current_evaluation()
        handle = c.find('linearization').resource
        (probe_handles if c.purpose.endswith('_probe') else base_handles).append(handle)
        return TensorState(.2*y.y + y.y.new_tensor([1., 2.]))
    def preconditioner(v, state, context):
        c = current_evaluation()
        assert c.purpose == 'preconditioner'
        assert context['evaluation_context'].resource == c.find('linearization').resource
        prec_handles.append(c.find('linearization').resource)
        return v/.8
    with evaluation_resources(resources):
        result = JFNKSolver(matvec=kind, tol=1e-11, preconditioner=preconditioner).solve(step, tensor([0., 0.]))
    torch.testing.assert_close(result.y.y, torch.tensor([1.25, 2.5], dtype=torch.float64), rtol=1e-8, atol=1e-8)
    assert result.converged and probe_handles and prec_handles
    assert set(probe_handles+prec_handles).issubset(set(base_handles))
    assert resources.active == []


def test_line_search_trials_are_speculative_and_distinguishable():
    resources = Resources()
    calls = []
    def step(y):
        calls.append(current_evaluation().purpose)
        return TensorState(y.y-(y.y**3-1))
    with evaluation_resources(resources):
        result = JFNKSolver(line_search=True, tol=1e-10, max_iterations=20).solve(step, tensor([.1]))
    assert result.converged and result.diagnostics.line_search_backtracks > 0
    assert 'line_search' in calls and 'fd_probe' in calls
    assert float(result.y.y[0]) == pytest.approx(1., abs=1e-8)


def test_invalidated_probe_unwinds_solve_and_requires_fresh_retry():
    resources = Resources()
    def invalid(y):
        if current_evaluation().purpose == 'fd_probe':
            raise ResourceInvalidated('coverage renewal required')
        return TensorState(.2*y.y+1.)
    original = tensor([0.])
    with evaluation_resources(resources), pytest.raises(ResourceInvalidated, match='coverage'):
        JFNKSolver().solve(invalid, original)
    assert resources.active == [] and current_evaluation() is None
    assert original.y.item() == 0.
    # The application renews its coverage and restarts a complete solve; no old
    # Arnoldi vectors or preconditioner are reused after invalidation.
    with evaluation_resources(resources):
        result = JFNKSolver().solve(lambda y:TensorState(.2*y.y+1.), original)
    assert result.y.y.item() == pytest.approx(1.25, abs=1e-8)


def test_iteration_limit_residual_also_has_an_owned_resource_context():
    resources = Resources()
    def step(y):
        assert current_evaluation().find('linearization') is not None
        return TensorState(y.y-(y.y**3-1))
    with evaluation_resources(resources):
        result = JFNKSolver(max_iterations=1,tol=1e-12).solve(step,tensor([.5]))
    assert not result.converged and result.diagnostics.termination == 'max_iterations'
    assert resources.active == []


@pytest.mark.parametrize('name', ['Backward Euler (implicit)', 'Gauss-Legendre 2'])
@pytest.mark.parametrize('matvec', ['fd', 'jvp'])
def test_implicit_stages_materialize_the_converged_context_not_the_last_probe(name, matvec):
    resources = Resources()
    with evaluation_resources(resources):
        result = get_scheme(name)(particles(), .05, particle_rhs,
                                  solver=JFNKSolver(matvec=matvec, tol=1e-12))
    assert result.step_status.successful
    for i, stage in enumerate(result.stages):
        assert stage.aux[0]['purpose'] == 'materialize'
        assert stage.aux[0]['stage'] == (i,)
    purposes = {entry[1] for entry in resources.entries}
    assert f'{matvec}_probe' in purposes
    assert resources.active == []


def test_linear_action_never_masquerades_as_physical_state_preparation():
    resources = Resources()
    def linear(state, dt):
        assert current_evaluation().purpose == 'linear_action'
        # The input is an arbitrary vector, deliberately unsuitable as geometry.
        assert state.y.min() < -100
        return tensor_rhs(lambda t,y:2*y)(state, dt)
    rhs = SemilinearRHS(linear)
    with evaluation_resources(resources), resource_scope('linearization'):
        resolved = resolve(rhs, scheme_name='test', need_linear=True)
        update, _ = resolved.linear(tensor([-999., 1000.]), .1)
    torch.testing.assert_close(update.dy, torch.tensor([-1998., 2000.], dtype=torch.float64))


def test_implicit_gradient_uses_frozen_resources_after_live_manager_changes():
    resources = Resources(.25)
    parameter = torch.tensor([1.], dtype=torch.float64, requires_grad=True)
    def step(y):
        coefficient = current_evaluation().resource[1]
        return TensorState(parameter + coefficient*y.y)
    with evaluation_resources(resources):
        result = JFNKSolver(tol=1e-12).solve(step, TensorState(parameter))
    assert len(resources.frozen) == 1
    resources.coefficient = .5
    with evaluation_resources(resources):
        later = JFNKSolver(tol=1e-12).solve(step,tensor([0.]))
    assert later.y.y.item() == pytest.approx(2.,abs=1e-9)
    result.y.y.sum().backward()
    assert parameter.grad.item() == pytest.approx(1/.75, abs=1e-9)
    assert resources.frozen[0].coefficient == .25
    assert resources.active == resources.frozen[0].active == []


def test_resource_manager_must_supply_freeze_for_implicit_differentiation():
    class NoFreeze:
        @contextmanager
        def scope(self, request):
            yield None
    with evaluation_resources(NoFreeze()), pytest.raises(TypeError, match='freeze'):
        JFNKSolver().solve(lambda y:TensorState(.2*y.y+1), tensor([0.], grad=True))


def permute_memory(memory):
    p = torch.tensor([2, 0, 1])
    def state(s):
        return ParticleSystem(ParticleState(*(getattr(s.state, n)[p] for n in ('x','u','e','m'))), s.t)
    def update(u):
        return None if u is None else ParticleUpdate(*(getattr(u, n)[p] for n in ('dxdt','dudt','dedt')))
    def aux(a):
        if a is None:return None
        return tuple(dict(value, ids=value['ids'][p]) for value in a)
    entries = [HistoryEntry(e.t,e.dt,update(e.update),aux(e.aux),None if e.state is None else state(e.state))
               for e in memory.history]
    history = StepHistory(memory.history.maxlen, entries, context=memory.history.context)
    prior = memory.prior_step
    prior = None if prior is None else StageResult(aux(prior.aux),update(prior.update))
    return Continuation(state(memory.state), history, prior)


def canonical(s):
    return s.state.x[torch.argsort(s.state.m)]


@pytest.mark.parametrize('name', ['RK4', 'Dormand-Prince 5(4)', 'Adams-Bashforth 3', 'BDF2'])
def test_accepted_continuation_transforms_real_state_history_and_reuse_without_changing_outputs(name):
    options = dict(dt=.05, allow_stagnation=True,
                   sample_times=([.025,.075,.125] if name.startswith('Dormand') else ()))
    baseline = solve(name, particles(), .3, particle_rhs, **options)
    calls, records = [], []
    def continuation(memory):
        calls.append(memory.state.t)
        return permute_memory(memory)
    result = solve(name, particles(), .3, particle_rhs, continuation=continuation,
                   callback=lambda r:records.append(r), **options)
    # Reordering the global Krylov vector can change floating reduction order.
    tolerance = dict(rtol=5e-13,atol=2e-14) if name == 'BDF2' else dict(rtol=0,atol=0)
    torch.testing.assert_close(canonical(result.state), canonical(baseline.state), **tolerance)
    assert len(calls) == result.accepted_steps
    for a, b in zip(result.samples,baseline.samples):
        torch.testing.assert_close(canonical(a.state),canonical(b.state),**tolerance)
    assert not torch.equal(result.state.state.m, records[-1].result.state.state.m)
    # Saved checkpoint memory really has the adopted order, including reuse aux.
    torch.testing.assert_close(result.prior_step.aux[0]['ids'], result.state.state.m)
    for entry in result.history:
        torch.testing.assert_close(entry.aux[0]['ids'], result.state.state.m)


def test_rejected_attempts_never_run_continuation_and_adapter_cannot_change_time():
    calls = []
    def continue_(memory):
        calls.append(memory.state.t)
        return memory
    result = solve('Dormand-Prince 5(4)', tensor([1.]), 1., tensor_rhs(lambda t,y:-3*y),
                   dt=1., adaptive=True, rtol=1e-8,atol=1e-10,continuation=continue_)
    assert result.rejected_steps > 0 and len(calls) == result.accepted_steps
    def wrong_time(memory):
        memory.state.t += 1.
        return memory
    with pytest.raises(ValueError,match='accepted time'):
        solve('RK4',tensor([1.]),.1,tensor_rhs(lambda t,y:-y),dt=.1,continuation=wrong_time)


def test_event_truncation_and_dense_outputs_finish_before_continuation_adoption():
    event = Event(lambda t,s:float(canonical(s)[0]-.9), terminal=True)
    options = dict(dt=.2,events=[event],sample_times=[.025,.075,.125])
    baseline = solve('Dormand-Prince 5(4)',particles(),.5,particle_rhs,**options)
    calls = []
    def continuation(memory):
        calls.append(memory.state.t)
        return permute_memory(memory)
    result = solve('Dormand-Prince 5(4)',particles(),.5,particle_rhs,
                   continuation=continuation,**options)
    assert result.termination == 'event' and result.rejected_steps > 0
    assert len(calls) == result.accepted_steps
    assert result.state.t == baseline.state.t
    torch.testing.assert_close(canonical(result.state),canonical(baseline.state),rtol=0,atol=0)
    for a,b in zip(result.samples,baseline.samples):
        torch.testing.assert_close(canonical(a.state),canonical(b.state),rtol=0,atol=0)
    assert canonical(result.events[-1].state)[0].item() == pytest.approx(.9,abs=1e-9)


def test_checkpoint_continues_adopted_state_and_fsal_memory():
    # Binary-exact times keep the checkpoint boundary from changing a clipped dt.
    options = dict(dt=.0625,continuation=permute_memory)
    first = solve('Dormand-Prince 5(4)',particles(),.25,particle_rhs,**options)
    resumed = solve('Dormand-Prince 5(4)',None,.5,particle_rhs,
                    restart=first.checkpoint,continuation=permute_memory)
    whole = solve('Dormand-Prince 5(4)',particles(),.5,particle_rhs,**options)
    torch.testing.assert_close(canonical(resumed.state),canonical(whole.state),rtol=0,atol=0)
    torch.testing.assert_close(resumed.prior_step.aux[0]['ids'],resumed.state.state.m)


def test_continuation_permutations_preserve_trajectory_gradients():
    initial = particles()
    initial.state.x.requires_grad_(True)
    result = solve('RK4',initial,.15,particle_rhs,dt=.01,continuation=permute_memory)
    gradient, = torch.autograd.grad(result.state.state.x.sum(),initial.state.x)
    torch.testing.assert_close(gradient,torch.exp(-.15*initial.state.m),rtol=2e-10,atol=1e-12)


def test_resource_invalidation_rolls_back_runtime_effects_and_never_adopts_memory():
    class Transaction:
        def __init__(self):self.effects=[];self.commits=0;self.rollbacks=0
        def begin(self,state):return len(self.effects)
        def rollback(self,token):del self.effects[token:];self.rollbacks+=1
        def commit(self,token,result):self.commits+=1
    tx = Transaction()
    resources = Resources()
    def rhs(t,y):
        tx.effects.append(t)
        if current_evaluation().purpose == 'fd_probe':
            raise ResourceInvalidated('renew before restarting')
        return -y
    def no_adoption(memory):
        pytest.fail('an invalidated attempt must not adopt continuation')
    with evaluation_resources(resources),pytest.raises(ResourceInvalidated):
        solve('Backward Euler (implicit)',tensor([1.]),.1,tensor_rhs(rhs),dt=.1,
              transaction=tx,continuation=no_adoption)
    assert tx.effects == [] and tx.rollbacks == 1 and tx.commits == 0
    assert resources.active == []


def test_ark_splits_carry_stage_identity_and_implicit_materialization():
    from warpSPHIntegrators.adapters import IMEXRHS
    resources = Resources()
    stages = []
    def explicit(t,y):
        stages.append(('explicit',current_evaluation().stage_path,current_evaluation().purpose))
        return -.3*y
    def implicit(t,y):
        stages.append(('implicit',current_evaluation().stage_path,current_evaluation().purpose))
        return -.7*y
    rhs = tensor_rhs(IMEXRHS(explicit,implicit))
    with evaluation_resources(resources):
        result = get_scheme('ARK3(2)4L[2]SA')(tensor([1.]),.1,rhs,solver=JFNKSolver(matvec='jvp'))
    assert result.step_status.successful
    assert all(path for _,path,_ in stages)
    assert any(part == 'implicit' and purpose == 'materialize' for part,_,purpose in stages)


@pytest.mark.parametrize('bad', ['type','history','shape','nonfinite'])
def test_continuation_rejects_incompatible_memory_before_next_step(bad):
    calls = []
    def adapter(memory):
        calls.append(memory.state.t)
        if bad == 'type':return memory.state
        if bad == 'history':return Continuation(memory.state,None)
        if bad == 'shape':memory.state.state.y = memory.state.y[:1]
        if bad == 'nonfinite':memory.state.state.y.fill_(float('nan'))
        return memory
    original = tensor([1.,2.])
    with pytest.raises((TypeError,ValueError)):
        solve('RK4',original,.2,tensor_rhs(lambda t,y:-y),dt=.1,continuation=adapter)
    assert calls == [.1]
    torch.testing.assert_close(original.y,torch.tensor([1.,2.],dtype=torch.float64))


def pickleable_operator(state, dt):
    return state


def test_disabled_resources_preserve_callback_identity_and_pickle():
    import pickle
    for manager in (None, Resources()):
        with evaluation_resources(manager):
            rhs = RHS(combined=pickleable_operator, linear=pickleable_operator, nonlinear=pickleable_operator)
            assert rhs._linear is pickleable_operator
            assert rhs._combined is pickleable_operator
            restored = pickle.loads(pickle.dumps(rhs))
            assert restored._linear is pickleable_operator
    resolved = resolve(rhs, scheme_name='test', need_linear=True)
    assert resolved.linear is pickleable_operator
    assert pickle.loads(pickle.dumps(resolved)).linear is pickleable_operator


def test_semilinear_internal_calls_get_linear_action_scope():
    seen = []
    def linear(state, dt):
        seen.append(current_evaluation().purpose)
        return tensor_rhs(lambda t, y: y)(state, dt)
    # Construct both forms before activating resources.
    summed = SemilinearRHS(linear)
    remainder = SemilinearRHS(linear, combined=tensor_rhs(lambda t, y: 2*y))
    with evaluation_resources(Resources()):
        summed(tensor([1.]), .1)
        resolve(remainder, scheme_name='test').nonlinear(tensor([1.]), .1)
    assert seen == ['linear_action', 'linear_action']
