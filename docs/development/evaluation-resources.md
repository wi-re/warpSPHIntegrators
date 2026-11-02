# Evaluation resources and accepted continuation

User-authorized work, 2 November 2026; branch
`codex/integrator-resource-lifecycle`, base `1fea2a3`.
Current queue: [REPOSITORY_PLAN.md](../../REPOSITORY_PLAN.md).

## Objective

Define and qualify generic resource lifetimes before downstream particle sorting.
Numerical state/derivatives retain the caller's coordinate order during a time
step. An application may compute in a private order with explicit mappings.
Neighbor coverage, adaptive support and physical equations remain stage-specific.

The contract must distinguish physical residual evaluations, finite-difference
and exact-JVP probes, rejected line-search trials, arbitrary-vector operator
actions, retained stage data and backward differentiation. An auxiliary result
from the last probe is not an accepted stage. Finalize is not time-step acceptance.

## Implementation gates

1. Optional generic resource scopes, compatible with ordinary callables, with
   explicit nesting/ownership and synthetic resource-sensitive evaluations.
2. JFNK linearization/base/probe/trial scopes, explicit invalidation and
   derivative snapshot ownership. Keep vector layout fixed during solves.
3. Stage/block identities and a real accepted-continuation transformation,
   respecting history, reuse, error, event and dense-output lifetimes.
4. Regression gates against current explicit/implicit/multistep/AD behavior.

No frontend SPH code, production particle sorting, emitter/outlet implementation,
package publication or remote push is part of this worktree.

## Status

The first generic implementation and synthetic qualification checkpoint are complete.
Application-specific spatial integration remains a later gate. No method coefficients, numerical tolerances, solver defaults or
additional RHS evaluations were introduced. Unmanaged calls use a no-op scope
and do not clone or inspect resource tensors.

## Optional evaluation resources

Use `evaluation_resources(manager)` from `warpSPHIntegrators.state` around a
direct stepper call or the runtime `solve`. Ordinary callables remain supported.
The manager follows `EvaluationResources`: `scope(request)` is a context manager
yielding an application-defined handle. The library supplies nesting and scope
purposes; the application supplies resource construction, scratch isolation,
coverage checks and compute-to-input conversion.

Callbacks inspect `current_evaluation()`. `EvaluationContext.kind` identifies
the current scope; `purpose` inherits the nearest enclosing numerical purpose;
`stage_path` identifies explicitly instrumented stages. `find(kind)` accesses an
enclosing handle, including the current JFNK linearization. Contexts are immutable
descriptors, but their `state` reference is not a state snapshot. Managers must
not modify integrated input fields or publish physical effects from these hooks.

| Scope/purpose | Meaning |
|---|---|
| `attempt` | Numerical driver invocation in runtime solve; it can still be rejected afterward. |
| `stage` | Stage identity, including repeated evaluations of the same implicit/block stage. |
| `rhs` | Preprocess, callback and postprocess evaluation in the central lifecycle adapter. |
| `nonlinear_solve` | A complete JFNK solve, with fixed input coordinates. |
| `linearization` | One Newton base residual, associated FD/JVP/GMRES actions, preconditioning and line-search trials. |
| `residual`, `fd_probe`, `jvp_probe`, `line_search` | Distinguish base evaluations and speculative numerical probes. |
| `preconditioner` | An arbitrary vector action associated with a captured linearization context. |
| `linear_action` | A declared structured-RHS linear operator; input fields can be arbitrary vectors rather than physical positions. |
| `materialize` | Re-evaluation of a converged DIRK/ARK/coupled stage; this is not time-step acceptance. |
| `adjoint` | Reattachment evaluations using a frozen manager for implicit differentiation. |
| `continuation` | Pure transformation of owned next-step memory after accepted-step consumers finish. |

Closing a scope releases its private scratch; it must not invalidate handles
still retained by stage aux or autograd graphs. In particular, normal scope exit
does not mean a stage or time step was accepted. Do not cache solely by stage
time or by an empty stage path. A cache can be shared only when coverage and
numerical identity remain valid. The manager, not this generic module, interprets
layout identity and handles same-count membership/order changes.

Structured RHS construction retains its original callbacks. Drivers resolve
accessors inside the enabled resource session: linear accessors are scoped there,
and semilinear synthesis scopes internal operator calls at invocation. Outside
resource management, resolved linear callbacks retain identity and pickle behavior.
A resolved accessor retained from before the session remains the original callback;
resolve it again inside the session when operator scoping is required. Stage keys/materialization are instrumented in
Butcher RK, DIRK, coupled fully implicit RK and ARK. Other drivers that call
`updateStep` receive RHS scopes; custom drivers can add stage/operation scopes
using `resource_scope`. JFNK helpers mark probes regardless of their caller.
Do not infer a physical state or a stage identity that a caller has not supplied.

### Coverage invalidation

Raise `ResourceInvalidated` when coverage cannot serve a probe under the current
resource policy. The exception unwinds the linearization/solve; runtime external
transactions roll back the failed attempt. The application may renew coverage
and retry a complete solve from owned input. This checkpoint deliberately does
not choose an automatic retry budget or resume a partially built Arnoldi basis.
Line-search trial handles must not overwrite base handles. The application is
responsible for keeping any preconditioner linear and fixed within GMRES.

Supports/distances/other numerical fields still follow each physical residual
or derivative probe. Freezing candidate coverage does not freeze those fields.
An exact-JVP application must propagate support derivatives where its residual
depends on support; the library does not add an SPH support derivative or silently
switch to a lagged approximation.

### Implicit differentiation

For a differentiable implicit solve, the manager additionally implements
`freeze()`, returning a manager isolated from later changes to the live one.
The library uses this manager while constructing both implicit parameter and
VJP paths, restoring stage identity. Missing freeze support raises clearly.
Saved graph tensors/handles must stay valid until backward finishes.

Callbacks must obtain resources from the supplied evaluation context. Freezing
does not rewrite Python closures that directly access live mutable caches. It
also does not deep-copy arbitrary GPU arrays; the application's snapshot policy
must use immutable handles, explicit retention or owned copies as appropriate.

## Accepted continuation

`solve(..., continuation=adapter)` supplies an isolated
`warpSPHIntegrators.runtime.Continuation(state, history, prior_step)` and requires
the same type back. The actual continuation memory is replaced with that return,
not a snapshot-only notification. The adapter must transform all retained
particle-valued memory and aux consistently, including warm history and FSAL.

Ordering is: error assessment and acceptance, event localization/truncation,
controller/external transaction commit, old-coordinate dense samples and output
callback, then continuation adoption. Dense samples and callback records retain
the evaluated coordinates; next input, final state and checkpoint use adopted
coordinates. An endpoint snapshot created afterward may use adopted order. Each snapshot
must remain self-describing through application identity fields.

The adapter is a pure operation on owned memory. It preserves physical state,
time and integrated field shapes/dtypes/devices. Physical jumps, changing
populations and event-value resets require their own later policy. Adapter
failures raise after numerical acceptance and do not replay that accepted step.
The runtime validates the returned memory type, history capacity, time, field
layout and finite values, but cannot infer an application's identity remapping.
An external transaction remains responsible for physical side effects.

On checkpoint resume, supply the application's continuation adapter again; Python
callbacks/resource-manager implementations are not portable checkpoint payloads.
System `finalize` stays responsible for numerical finalization in input order.

## Qualification

`tests/test_evaluation_resources.py` provides independent matrix/Jacobian,
particle-identity and analytic-gradient checks. Coverage includes input-order
derivatives, FD/JVP actions, preconditioner association, rejected line searches,
converged-stage aux, arbitrary-vector linear actions, coverage invalidation and
runtime rollback, frozen-resource gradients, reordered Adams/BDF history and
FSAL, dense/event output, checkpoint resume and exactly-once adoption.

The checkpoint does not implement a production SPH resource manager, live-list
sorting, automatic coverage-renewal retries, every specialized driver's stage
identity, or GPU graph capture. Those remain downstream/extension qualification
gates. Test results for this checkpoint are recorded below.


## Results — 2 November 2026

- Source imports resolve explicitly to this isolated worktree; the shared
  integrator checkout remains clean on main at `1fea2a3`. No push/publication.
- Broad CPU selection: **2,986 passed, 471 skipped**, zero failures, 145.79s.
  Covers DIRK/coupled/collocation, JFNK/preconditioning, ARK, state/copied fields,
  runtime/dense outputs, BDF/Adams, reuse, gradients, RHS golden checks and API
  boundaries. Four pytest workers, single-threaded numerical libraries, CUDA
  hidden. This is a selected regression gate, not the complete package suite.
- Final targeted gate after the final residual-scope/validation changes:
  **143 passed**, zero failures, 6.13s; includes **30 new synthetic cases**.
- Installed wheel: existing smoke covers all modules and 135 tensor drivers;
  **47 installed consumer tests passed**, including all 30 new resource cases.
  A fresh isolated venv reused numerical dependencies offline. Global installs
  were not changed.
- Persistent-path recheck: **30 passed** after moving the worktree.
- Repository validation: 1,884 import bindings, 133 Markdown documents, three
  notebooks, 1,112 local links and 142 registered dispositions; whitespace clean.

Retained local evidence is under `.tmp/evaluation-resources/`: JUnit XML for
the broad/final/moved checks, the installed-wheel log/report, and import/source
provenance. The broad run preceded the final additional scope/negative tests;
the final targeted and wheel gates cover those final changes. Expected skips
retain the existing family/capability qualifications. No SPH flow, CUDA graph,
production neighbor manager, automatic renewal/retry policy or performance
claim was qualified here.


## Default compatibility follow-up — 2 November 2026

User direction: apply callback identity/pickle and disabled-path overhead fixes,
then proceed up the application stack. RHS construction no longer inserts a local
wrapper into the stored linear callback. Previously pickleable RHS/resolved
objects retain standard pickle and identity without resources, including RHS
construction inside a session. Ordinary RHS/stage calls bypass the additional
scope context manager. Semilinear resolution avoids duplicate operator scopes.

Real CompSPH inputs exposed a pre-existing residual bug: inactive optional
integrated fields are `None`, already excluded from flattening/norms, but
subtraction attempted `None - None`. Matching inactive fields now remain `None`;
asymmetric activation raises a field-specific layout error. Active tensor
arithmetic is unchanged. Raw-state/block tests exercise the layout invariant;
the downstream real-SPH backward-Euler/coupled fixtures now run FD-JFNK.

Qualification after these changes (overlapping selections, not additive totals):

- Explicit/implicit/RHS/runtime resource selection: **599 passed**, 311.87s,
  before the optional-field follow-up. No failures.
- Final state/resources/RHS/JFNK selection: **922 passed, 44 skipped**, 9.65s.
  Includes 32 resource cases and three new optional-field subtraction cases.
- Rebuilt isolated wheel: all module/135-driver smoke and **49 installed consumer
  tests passed**. Existing runtime dependencies reused offline; no global install.
- Repository validator: 1,892 import bindings, 133 Markdown documents, three
  notebooks, 1,112 local links and 142 dispositions. Whitespace clean.

CPU overhead against clean `1fea2a3`: Core Ultra 9 285K, Python 3.13.14,
Torch 2.13.0+cu130, numerical libraries single-threaded, CUDA hidden. Three
interleaved process pairs; each process took nine samples. Full RK4 (180 calls
per sample) and FD-JFNK (60 calls per sample), float64, 16 and 4,096 values:

| Fixture | Baseline µs | Fixed µs | Change |
|---|---:|---:|---:|
| RK4 / 16 | 172.86 | 172.24 | −0.36% |
| JFNK / 16 | 223.34 | 224.10 | +0.34% |
| RK4 / 4096 | 190.43 | 188.46 | −1.04% |
| JFNK / 4096 | 260.62 | 256.50 | −1.58% |

No resolved disabled-path slowdown is established for these small CPU cases.
This is not a speedup claim or GPU qualification. The benchmark uses identical
inputs and matching numerical checksums. Raw timings, benchmark source, final
JUnit, wheel report and source provenance are retained under
`.tmp/evaluation-resources/default-compatibility/`.

The downstream warpSPH work now contains a separate CompSPH/CRKSPH stage-preparation
seam and optional eager fixed-layout FD-JFNK spatial manager. It rejects unsupported
implicit compatible energy, exact-JVP/implicit-AD support preparation and graph
lists. Application renewal policy, sorting and accepted frontend layout adoption
remain separate gates; no SPH data-management code is added to these integrator
numerical formulas.


## 2026-11-02 frontend continuation follow-up: quiet reuse cost

The frontend UID/FSAL adapter CPU profile found that `unpack_prior_step` built
the full prior-stage representation before `verbosePrint(False, ...)` discarded
it. This formats retained tensors/auxiliary particle state in quiet runs, adding
several milliseconds for small untruncated particle tensors and potentially
forcing device reads. Guard formatting itself with `if verbose` for both
`StageResult` and legacy `(update, aux)` inputs. Numerical values, argument
unpacking and verbose output remain unchanged.

Regression checks use objects whose repr raises in quiet mode, plus both verbose
forms. Isolated worktree validation: test_step_reuse.py, test_groundwork.py and
test_evaluation_resources.py: **759 passed / 415 skipped**, 161.84 s, including
four new checks. Frontend continuation qualification and paired CPU timings are
recorded in warpSPH/docs/particle_layout/CONTINUATION_ADAPTERS_2026-11-02.md.
