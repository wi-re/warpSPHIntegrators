"""Executed outside the checkout by validate_wheel; imports only the installed wheel."""

from contextlib import nullcontext
from pathlib import Path
import importlib
import importlib.metadata
import json
import math
import pkgutil
import sys
import tempfile
from types import SimpleNamespace

import torch
import warpSPHIntegrators as package
from warpSPHIntegrators import TensorState, tensor_rhs, get_scheme, solve
from warpSPHIntegrators.schemes import ExplicitRK
from warpSPHIntegrators.schemes import ConservedLagrangian, ProjectedStep
from warpSPHIntegrators.schemes import filter_schemes, GeneralizedAlpha, Collocation, VariableAdams, StabilizedRK, Nystrom, NDF, AdaptiveNDF, AdaptiveAdams, Extrapolation, FunctionMap, ExpandedRK, ImprovedNystrom, ParallelDIRK, Rosenbrock, OrthogonalRK, ExponentialRK
from warpSPHIntegrators.state import StepHistory, current_evaluation, evaluation_resources, get_reference_state
from warpSPHIntegrators.adapters import SemilinearRHS, tensor_map
import warpSPHIntegrators.testing as testing
from warpSPHIntegrators.runtime import Event, save_checkpoint, load_checkpoint
from warpSPHIntegrators.solvers import stage_block_preconditioner, stage_shifted_preconditioner
from warpSPHIntegrators.wrappers import ConservativeDissipativeRHS, Strang, Yoshida4, LinearExponentialFlow, AlgorithmSwitch
from warpSPHIntegrators.schemes.families.nystrom import NystromWeights
from warpSPHIntegrators.schemes.families.extrapolation import ExtrapolationQuadrature
from warpSPHIntegrators.schemes.families.function_map import MapTransition
from warpSPHIntegrators.schemes.coefficients.expanded import expanded_rk_methods


prefix = Path(sys.prefix).resolve()
assert Path(package.__file__).resolve().is_relative_to(prefix), package.__file__
assert package.__version__ == importlib.metadata.version('warpSPHIntegrators') == sys.argv[1]
assert (Path(package.__file__).parent / 'py.typed').is_file()
for module in pkgutil.walk_packages(package.__path__, package.__name__ + '.'):
    imported = importlib.import_module(module.name)
    assert Path(imported.__file__).resolve().is_relative_to(prefix), imported.__file__
assert all(hasattr(package, name) for name in package.__all__)
expected = json.loads(Path(sys.argv[2]).read_text())
assert {s.identifier.name for s in filter_schemes()} == {s['identifier'] for s in expected['schemes']}
assert get_scheme(ExplicitRK.rungeKutta4) is get_scheme('RK4')
for consumer in (ConservedLagrangian(), ProjectedStep()):
    assert get_scheme(consumer) is consumer
    assert consumer.order is None and not consumer.has_error_estimate
y = torch.tensor([1., 2.], dtype=torch.float64)
for scheme in filter_schemes(state_kind='tensor'):
    state = TensorState(y)
    f = tensor_rhs(SemilinearRHS(lambda t, y: -y))
    options = {'s':3} if scheme.metadata.required_options else {}
    history = StepHistory(maxlen=5)
    for _ in range(6):
        result = scheme(state, .001, f, history=history, **options)
        state, history = result.state, result.history or history
    assert torch.allclose(state.y, y * math.exp(-.006), atol=2e-5, rtol=2e-5), scheme.name
# Keep the advanced protocol consumer in the installed-package gate too.
problem = testing.oscillator_problem()
result = get_scheme('RK4')(problem.initial(), .01, problem.rhs)
assert torch.isfinite(get_reference_state(result.state).x).all()
# The installed runner, dense/event path and portable restart must work together.
rhs = tensor_rhs(lambda t, y: -y)
attempts = []
accepted_times = []


def scoped_decay(t, value):
    context = current_evaluation()
    assert context.purpose == 'rhs' and context.stage_path
    attempts.append(context.find('attempt').key)
    return -value


def accept(memory):
    assert current_evaluation().kind == 'continuation'
    accepted_times.append(memory.state.t)
    return memory


dp = 'Dormand-Prince 5(4)'
scoped_rhs = tensor_rhs(scoped_decay)
with evaluation_resources(SimpleNamespace(scope=lambda request: nullcontext())):
    run = solve(dp, TensorState(y), 1., scoped_rhs, dt=.3, adaptive=True,
                rtol=1e-8, atol=1e-10, sample_times=[.25,.75], continuation=accept)
    assert current_evaluation() is None
    assert run.rejected_steps > 0 and len(set(attempts)) == run.attempts
    assert len(accepted_times) == run.accepted_steps and accepted_times[-1] == run.state.t
    end = 1. + run.last_dt
    attempts.clear()
    reused = solve(dp, None, end, scoped_rhs, restart=run.checkpoint, dt=run.last_dt)
    reused_calls = len(attempts)
    attempts.clear()
    cold = solve(dp, None, end, scoped_rhs, restart=run.checkpoint, dt=run.last_dt, reuse=False)
    assert reused.accepted_steps == cold.accepted_steps == 1
    assert reused_calls + 1 == len(attempts) and torch.equal(reused.state.y, cold.state.y)
assert run.state.t == 1. and torch.allclose(run.state.y,y*math.exp(-1),rtol=3e-8)
with tempfile.TemporaryDirectory() as directory:
    path = Path(directory) / 'restart.pt'
    save_checkpoint(run.checkpoint,path)
    resumed = solve('Dormand-Prince 5(4)',None,2.,rhs,restart=load_checkpoint(path),
                    events=[Event(lambda t,s:s.y[0].item()-.2,terminal=True)])
assert resumed.termination == 'event' and abs(resumed.state.t-math.log(5)) < 1e-7
stiff = solve('BDF5',TensorState(torch.ones(1,dtype=torch.float64)),1.,
              tensor_rhs(lambda t,y:-100*y),dt=.1,
              solver_opts={'matvec':'jvp','tol':1e-12,'newton_tol':1e-9})
assert stiff.successful and abs(stiff.state.y.item()) < .001
rates = torch.logspace(0,4,32,dtype=torch.float64)
block = get_scheme('Radau IIA s=2')(TensorState(torch.ones_like(rates)),.01,
            tensor_rhs(lambda t,y:-rates*y),solver_opts={'matvec':'jvp',
            'tol':1e-10,'newton_tol':1e-7,'preconditioner':stage_block_preconditioner(-rates)})
assert block.step_status.tolerance_converged
shifted = get_scheme('Radau IIA s=2')(TensorState(torch.ones_like(rates)),.01,
            tensor_rhs(lambda t,y:-rates*y),solver_opts={'matvec':'jvp',
            'tol':1e-10,'newton_tol':1e-7,'preconditioner':stage_shifted_preconditioner(
                lambda state,context:lambda shift,v:v/(1+shift*rates))})
assert shifted.step_status.tolerance_converged and torch.allclose(shifted.state.y,block.state.y,atol=1e-9)
physical = tensor_rhs(ConservativeDissipativeRHS(lambda t,y:y,
                SemilinearRHS(linear=lambda t,y:-2*y)))
split = solve(Strang('RK4',LinearExponentialFlow(torch.tensor([[-2.]],dtype=torch.float64))),
              TensorState(torch.ones(1,dtype=torch.float64)),.5,physical,dt=.05)
assert split.successful and abs(split.state.y.item()-math.exp(-.5))<1e-6
fourth = solve(Yoshida4('Implicit Midpoint',LinearExponentialFlow(torch.tensor([[-2.]],dtype=torch.float64))),
               TensorState(torch.ones(1,dtype=torch.float64)),.5,physical,dt=.05,
               solver_opts={'matvec':'jvp','tol':1e-12,'newton_tol':1e-9})
assert fourth.successful and abs(fourth.state.y.item()-math.exp(-.5))<1e-6
mechanics = testing.oscillator_problem()
improved=solve(ImprovedNystrom(4,'declared'),mechanics.initial(),.5,mechanics.rhs,dt=.03125)
assert improved.successful and abs(improved.state.state.x.item()-mechanics.exact(.5)[0][0])<1e-6
parallel=solve(ParallelDIRK(),TensorState(torch.ones(1,dtype=torch.float64)),.25,
    tensor_rhs(lambda t,y:-y),dt=.0625,solver_opts={'matvec':'jvp','tol':1e-13,'newton_tol':1e-8})
assert parallel.successful and abs(parallel.state.y.item()-math.exp(-.25))<1e-6
linearized=solve(Rosenbrock('Rosenbrock32'),TensorState(torch.ones(1,dtype=torch.float64)),.5,
    tensor_rhs(lambda t,y:-y+.2*y*y-.2*math.exp(-2*t)),dt=.125,adaptive=True,
    rtol=1e-7,atol=1e-9,solver_opts={'gmres_tol':1e-13})
assert linearized.successful and abs(linearized.state.y.item()-math.exp(-.5))<2e-6
orthogonal=solve(OrthogonalRK('ROCK4',lambda_max=100.),TensorState(torch.ones(1,dtype=torch.float64)),.5,
    tensor_rhs(lambda t,y:-y),dt=.125)
assert orthogonal.successful and abs(orthogonal.state.y.item()-math.exp(-.5))<1e-6
timed_rkc=solve('RKC2',TensorState(torch.zeros(1,dtype=torch.float64)),.5,
    tensor_rhs(lambda t,y:torch.full_like(y,t)),dt=.125,s=5)
assert timed_rkc.successful and abs(timed_rkc.state.y.item()-.125)<1e-14
alpha = solve(GeneralizedAlpha(.5),mechanics.initial(),.2,mechanics.rhs,dt=.01,
              solver_opts={'matvec':'jvp','tol':1e-12,'newton_tol':1e-7})
continued = solve(GeneralizedAlpha(.5),None,.35,mechanics.rhs,restart=alpha.checkpoint,
                  solver_opts={'matvec':'jvp','tol':1e-12,'newton_tol':1e-7})
assert continued.successful and continued.history.latest.state.t == .35
assert abs(continued.state.state.x.item()-mechanics.exact(.35)[0][0])<2e-4
collocation=solve(Collocation('radau',5),TensorState(torch.ones(1,dtype=torch.float64)),.5,
                  tensor_rhs(lambda t,y:-2*y),dt=.1,
                  solver_opts={'matvec':'jvp','tol':1e-12,'newton_tol':1e-9})
assert collocation.successful and abs(collocation.state.y.item()-math.exp(-1))<1e-10
adams=solve(VariableAdams(4,'abm'),TensorState(torch.ones(1,dtype=torch.float64)),.3,
            tensor_rhs(lambda t,y:-y),dt=.025)
with tempfile.TemporaryDirectory() as directory:
    path=Path(directory)/'adams.pt';save_checkpoint(adams.checkpoint,path)
    restored=solve(VariableAdams(4,'abm'),None,.6,tensor_rhs(lambda t,y:-y),restart=load_checkpoint(path))
assert restored.successful and abs(restored.state.y.item()-math.exp(-.6))<1e-6
cnlf=solve('cnlf2',TensorState(torch.ones(1,dtype=torch.float64)),.2,rhs,dt=.025)
with tempfile.TemporaryDirectory() as directory:
    path=Path(directory)/'cnlf.pt';save_checkpoint(cnlf.checkpoint,path)
    restored=solve('cnlf2',None,.4,rhs,restart=load_checkpoint(path))
assert restored.successful and abs(restored.state.y.item()-math.exp(-.4))<1e-4
stabilized=solve(StabilizedRK('rkg2',lambda_max=100.),TensorState(torch.ones(3,dtype=torch.float64)),.4,
    rhs,dt=.1,adaptive=True,rtol=1e-6,atol=1e-9)
assert stabilized.successful and torch.allclose(stabilized.state.y,torch.full((3,),math.exp(-.4),dtype=torch.float64),atol=2e-6)
quadratures=[]
rkn=solve(Nystrom('FineRKN5'),mechanics.initial(),.2,mechanics.rhs,dt=.025,
    callback=lambda record:quadratures.append(record.result.quadrature))
rkn=solve(Nystrom('FineRKN5'),None,.4,mechanics.rhs,restart=rkn.checkpoint)
assert rkn.successful and isinstance(quadratures[-1],NystromWeights)
assert abs(rkn.state.state.x.item()-mechanics.exact(.4)[0][0])<1e-8
ndf=solve(NDF(3),TensorState(torch.ones(1,dtype=torch.float64)),.3,rhs,dt=.025)
assert ndf.history.latest.update is None and ndf.history.context['phase']=='warm'
with tempfile.TemporaryDirectory() as directory:
    path=Path(directory)/'ndf.pt';save_checkpoint(ndf.checkpoint,path)
    restored=solve(NDF(3),None,.6,rhs,restart=load_checkpoint(path))
assert restored.successful and abs(restored.state.y.item()-math.exp(-.6))<1e-5
adaptive_ndf=solve(AdaptiveNDF(),TensorState(torch.ones(1,dtype=torch.float64)),1.,rhs,
    dt=.001,adaptive=True,rtol=1e-7,atol=1e-9)
assert adaptive_ndf.successful and adaptive_ndf.history.context['order']>=3
with tempfile.TemporaryDirectory() as directory:
    path=Path(directory)/'adaptive-ndf.pt';save_checkpoint(adaptive_ndf.checkpoint,path)
    resumed_ndf=solve(AdaptiveNDF(),None,2.,rhs,restart=load_checkpoint(path))
assert resumed_ndf.successful and abs(resumed_ndf.state.y.item()-math.exp(-2))<2e-6
adaptive_adams=solve(AdaptiveAdams(),TensorState(torch.ones(1,dtype=torch.float64)),4.,rhs,
    dt=.01,adaptive=True,rtol=1e-8,atol=1e-10)
assert adaptive_adams.successful and adaptive_adams.history.context['order']==5
assert abs(adaptive_adams.state.y.item()-math.exp(-4))<2e-7
extrapolation_records=[]
extrapolated=solve(Extrapolation('midpoint',6),TensorState(torch.ones(1,dtype=torch.float64)),1.,rhs,
    dt=.2,adaptive=True,rtol=1e-8,atol=1e-10,callback=extrapolation_records.append)
assert extrapolated.successful and abs(extrapolated.state.y.item()-math.exp(-1))<2e-8
assert isinstance(extrapolation_records[-1].result.quadrature,ExtrapolationQuadrature)
switch=AlgorithmSwitch(('dormandPrince',NDF(3)),lambda s,p:0 if s.t<.1 else 1,'wheel-switch-v1')
switched=solve(switch,TensorState(torch.ones(1,dtype=torch.float64)),.3,rhs,dt=.01,
    adaptive=True,rtol=1e-6,atol=1e-9)
with tempfile.TemporaryDirectory() as directory:
    path=Path(directory)/'switch.pt';save_checkpoint(switched.checkpoint,path)
    switched=solve(switch,None,.6,rhs,restart=load_checkpoint(path))
assert switched.successful and abs(switched.state.y.item()-math.exp(-.6))<1e-5
map_records=[]
mapped=solve(FunctionMap(),TensorState(torch.ones(1,dtype=torch.float64)),.3,
    tensor_map(lambda t,y,h:y*math.exp(-h)),dt=.1,callback=map_records.append)
assert isinstance(map_records[-1].result.transition,MapTransition) and map_records[-1].result.quadrature is None
with tempfile.TemporaryDirectory() as directory:
    path=Path(directory)/'map.pt';save_checkpoint(mapped.checkpoint,path)
    mapped=solve(FunctionMap(),None,.6,tensor_map(lambda t,y,h:y*math.exp(-h)),restart=load_checkpoint(path))
assert mapped.successful and abs(mapped.state.y.item()-math.exp(-.6))<1e-14
assert len(expanded_rk_methods())==54
expanded_records=[]
expanded=solve(ExpandedRK('RDPK3SpFSAL510'),TensorState(torch.ones(1,dtype=torch.float64)),1.,rhs,
    dt=.2,adaptive=True,rtol=1e-8,atol=1e-10,callback=expanded_records.append)
assert expanded.successful and abs(expanded.state.y.item()-math.exp(-1))<2e-8
assert expanded_records[-1].result.estimate_order==5
exponential=solve(ExponentialRK('Exprb43'),TensorState(torch.ones(1,dtype=torch.float64)),.5,
    tensor_rhs(lambda t,y:-y+.2*y*y-.2*math.exp(-2*t)),dt=.125)
assert exponential.successful and abs(exponential.state.y.item()-math.exp(-.5))<1e-6
from warpSPHIntegrators.experiments import taylor_step
assert abs(taylor_step(lambda t,y:-y,0.,torch.ones(1,dtype=torch.float64),.01,4).item()-math.exp(-.01))<1e-12
print(f'Installed wheel {package.__version__}: all modules/exports, py.typed, '
      f'{len(filter_schemes(state_kind="tensor"))} tensor drivers, advanced state protocol, '
      'resource-scoped retry and reuse, adaptive sampling/events, portable restart, '
      'stiff bootstrap, stage preconditioning, physical splitting and generalized-alpha continuation pass')

if len(sys.argv) > 3:
    Path(sys.argv[3]).write_text(json.dumps({
        'version': package.__version__,
        'import_origin': str(Path(package.__file__).resolve()),
        'venv_prefix': str(prefix),
    }))
