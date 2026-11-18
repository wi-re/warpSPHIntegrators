# Repository execution plan

Updated 18 November 2026. This is the sole current task list. Maintained design
and numerical references are listed in the [developer index](docs/development/README.md).

Push commits only when explicitly authorized. The 23 October cleanup handoff
authorizes committing, pushing and observing the resulting GitHub Actions runs.
Package publication is separate.

## Current baseline

The 0.7.1 source supplies 142 registered schemes, parameterized backends and a
browser laboratory. The coordinated frontend, core and integrator GitHub
checkpoint is recorded at `33df9b9`. Preserve the current runtime contracts
and numerical qualifications in future work.

## Current execution queue

### Cleanup and maintenance

- [ ] **Finish suite-wide CPU timing before editing CI shards.** Compare 1, 2, 4
  and 8 workers across the full suite on a fixed machine and numerical thread
  configuration. Preserve exactly-once coverage and keep timing receipts locally.

### Evaluation resources and accepted continuation

The [resource and continuation contracts](docs/development/evaluation-resources.md)
cover stage and solver scopes, rollback, frozen implicit-gradient resources and
accepted memory. Application renewal, sorting and implicit support AD belong
with the downstream CompSPH/CRK adapter. Keep SPH search and sorting out of
integrator formulas.

### Establish a backend performance baseline

Profile realistic field/vector sizes on CPU and available CUDA, separating RHS,
clone/update traffic, Krylov work, synchronization and gradient memory. Retain
hardware, versions, sizes, tolerances and reproducible artifacts. Use measurements
to select a buffer-backed RK or native Warp prototype; specify buffer aliasing,
finalizer stage data, lifecycle and gradient ownership first. Evaluate fixed-
iteration graph capture separately. Completion requires measured speed/memory
benefit and numerical/state/gradient parity, with device/dtype checks.

## Deferred projects and downstream ownership

The [method ledger](docs/plans/method-dispositions.md) and
[backend decisions](docs/development/backend-decisions.md) retain source
controller, fitted-method, operator, multirate, Taylor and low-storage revisit
conditions. Candidate review completion does not schedule every upstream port.
BDF6, Lobatto, HHT-alpha and startup-gradient cost proposals retain explicit
[activation conditions](docs/development/plan-reconciliation-2026-10-23.md#implicit-roadmap-dispositions).

Production SPH splitting/PESPH, pressure-force JVP, mDBC, surface treatment and
application scaling belong to warpSPH/warpSPHCore. Verify their status in their
own repositories before scheduling; package work needs a specific integration
requirement. Backend projects do not depend on frontend availability.
