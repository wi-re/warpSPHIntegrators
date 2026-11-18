# Evaluation resources and accepted continuation

Numerical state and derivatives retain the caller's coordinate order during a
time step. Applications may compute in a private order and map results back to
the input layout. The resource scopes distinguish residuals, probes, line
searches, operator actions, retained stages and backward differentiation.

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

The installed-wheel gate also exercises scoped adaptive rejection, accepted
continuation and reuse after restart. Spatial resource management, renewal policy,
sorting and accepted frontend layout adoption belong to the application.
