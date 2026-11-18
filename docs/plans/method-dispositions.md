# Method dispositions and coefficient provenance

Original audit at `5eb45e0`, expanded through the completed Phase 8 candidate
review and reconciled on 23 October 2026. The [JSON ledger](method-dispositions.json)
records all 142 registered identifiers plus standalone, equivalent, deferred and
screening candidates. It includes implementation/source constructors, modifications,
test files, numerical evidence and intended consumers. Method implementation and
primary-source verification are separate fields: legacy methods remain implemented
even where their original primary-source revision is not yet pinned.

Parameterized physical splitting factories and the dense linear flow added in
execution Phase 7 are outside the fixed registration ledger. Their contracts,
Yoshida coefficient source and toy validation are recorded in
[the Phase 7 record](../development/numerical-qualifications.md#physical-splitting).
The Phase 8 `GeneralizedAlpha(rho_inf)` factory is also outside that fixed ledger;
its classical parameter source, accepted acceleration, structural consumer and
numerical/work gates are recorded in [the driver validation](../development/numerical-qualifications.md#generalized-alpha).
The `Collocation(family, stages)` factory extends Gauss/Radau stages 2–9 outside
the fixed ledger. Its pinned coefficient/step oracle and Schur spatial backend
are recorded in [the higher-stage validation](../development/numerical-qualifications.md#parameterized-collocation).
`VariableAdams` supplies order-3/4/5 AB/ABM outside the fixed catalog, with
[variable-history evidence](../development/numerical-qualifications.md#variable-step-adams).
Fixed classical AB5/AM5 PECE, MEBDF2 and CNLF2 are registered wave-10 additions.
`StabilizedRK` binds RKL1/2 and RKG1/2 outside the fixed catalog, with
[source/time/scale and lifecycle evidence](../development/numerical-qualifications.md#stabilized-legendre-and-gegenbauer).
`Nystrom` supplies fourteen qualified mechanics configurations with component
quadratures and [source/order/thermal evidence](../development/numerical-qualifications.md#nyström).
The pinned RKN4 candidate is excluded for its velocity-order limitation and
restricted equivalence. ImprovedNystrom supplies corrected startup and owned
warm history with [source and numerical qualifications](../development/numerical-qualifications.md#improved-nyström).

`NDF` supplies fixed target orders 1–5 with [difference-state/source/consumer evidence](../development/numerical-qualifications.md#ndf). Its fifth-order constant-step main map equals BDF5; its variable history and policy are distinct. `AdaptiveNDF` adds [accepted-order selection](../development/numerical-qualifications.md#adaptive-ndf) with explicit package policies. Full upstream QNDF rejection/discontinuity semantics remain separate.

`Extrapolation` supplies twelve fixed-target Euler/midpoint configurations with [source/quantity/work evidence](../development/numerical-qualifications.md#extrapolation). Both order-two main maps equal explicit midpoint and remain outside fixed registration.

`AlgorithmSwitch` supplies [owned history and accepted-control selection](../development/numerical-qualifications.md#algorithm-switching), with cold transitions and explicit differences from upstream cache transfer.

`FunctionMap` supplies [explicit complete-state transitions](../docs/function-maps.md#source-qualification); the source scaled convention is an explicit map wrapper, with no overloaded rate/map flag.

## Source pin and transformations

The [source candidate inventory](../development/source-candidate-inventory.md)
retains all 59 awaiting-verification ExplicitTableaus constructors and the
PFRK87 runtime-fitted contract. The [plan reconciliation](../development/plan-reconciliation-2026-10-23.md)
assigns residual scope and triggers without changing source-method statuses.
Nonregistered implementation/test/evidence paths and Markdown anchors now join
registered entries in repository validation; historical source paths are citations,
not current implementation locations.

Expansion waves use OrdinaryDiffEq **7.8.1**, metapackage git tree
`bae9b8e5f1d00e51c554648e5094e215164a19f8`. The
[Julia manifest](../../scripts/coefficients/julia/Manifest.toml) pins subpackage
versions and git trees. [Promoted extraction/oracle tools](../../scripts/coefficients/README.md)
preserve source dumps and independent results. Baseline implementations retain
their primary citations in source/family pages; unknown primary revisions are
explicitly marked awaiting verification, not assigned the expansion source pin.

- Source error differences are converted to companion solution weights where
  valid (`b_embed = b_main - btilde`); the estimate exponent is separately cataloged.
- SSPRK932 ships fixed-step: its source companion failed normalization/rate checks.
  PSRK names do not certify embedded pairs. DP8 and Feagin10/12/14 ship without
  estimates; their source estimators need supported constructions, not guessed weights.
- Wave 8 uses pure implicit tableaus. Kvaerno node corrections, row-sum abscissae,
  low-precision source coefficients, Cash4/SFSDIRK weight adjustments and embedded
  conventions are detailed in [section 3.28](../development/numerical-qualifications.md#dirk-source-qualifications).
- Working/FSAL/companion stages are retained on the ordinary driver; low-storage
  source provenance does not imply reduced allocations here.
- ARS222 and ARS232 share an implicit map; their identifiers remain public.
  KenCarp3 shares the propagated ESDIRK324L2SA core, with a distinct companion.
  SSPSDIRK2 is a symplectic two-midpoint composition with `R(infinity)=+1`.

## Registered methods

| Method | Wave | Local callable/source | Evidence |
|---|---:|---|---|
| Forward Euler | baseline | [`forwardEuler`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| Midpoint | baseline | [`midpoint`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| Heun's Method (2nd order) | baseline | [`heunsMethod`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| Ralston's Method (2nd order) | baseline | [`ralston`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| RK3 | baseline | [`RK3`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| Heun's Method (3rd order) | baseline | [`Heun3`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| Ralston's Method (3rd order) | baseline | [`ralston3`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| Wray's Method (3rd order) | baseline | [`Wray3`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| SSP RK3 | baseline | [`SSPRK3`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| SSPRK(10,4) | baseline | [`SSPRK104`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| SSPRK53 | 1 | [`SSPRK53`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_tvd.py) |
| SSPRK63 | 1 | [`SSPRK63`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_tvd.py) |
| SSPRK73 | 1 | [`SSPRK73`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_tvd.py) |
| SSPRK83 | 1 | [`SSPRK83`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_tvd.py) |
| SSPRK54 | 1 | [`SSPRK54`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_tvd.py) |
| KYKSSPRK42 | 1 | [`KYKSSPRK42`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_tvd.py) |
| KYK2014DGSSPRK_3S2 | 1 | [`KYK2014DGSSPRK_3S2`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_tvd.py) |
| SSPRK43 | 2 | [`SSPRK43`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_embedded.py) |
| SSPRK432 | 2 | [`SSPRK432`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_embedded.py) |
| SSPRK932 | 2 | [`SSPRK932`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_embedded.py) |
| SSPRK53_2N1 | 5 | [`SSPRK53_2N1`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_tvd.py) |
| SSPRK53_2N2 | 5 | [`SSPRK53_2N2`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_tvd.py) |
| SSPRK53_H | 5 | [`SSPRK53_H`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_tvd.py) |
| RK4 | baseline | [`RK4`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| RK4 (alternative) | baseline | [`RK4alt`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| Nystrom 5th order | baseline | [`Nystrom5`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| Bogacki-Shampine 3(2) | baseline | [`BogackiShampine`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| Dormand-Prince 5(4) | baseline | [`DormandPrince`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| Cash-Karp 5(4) | baseline | [`CashKarp`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| Tsit5 5(4) | 6 | [`Tsit5`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave6/extract_out.txt) |
| OwrenZen3 3(2) | 6 | [`OwrenZen3`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave6/extract_out.txt) |
| OwrenZen4 4(3) | 6 | [`OwrenZen4`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave6/extract_out.txt) |
| OwrenZen5 5(4) | 6 | [`OwrenZen5`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave6/extract_out.txt) |
| BS5 5(4) | 6 | [`BS5`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave6/extract_out.txt) |
| Stepanov5 5(4) | 6 | [`Stepanov5`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave6/extract_out.txt) |
| Alshina2 2(1) | 6 | [`Alshina2`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave6/extract_out.txt) |
| Alshina3 | 6 | [`Alshina3`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave6/extract_out.txt) |
| Alshina6 | 6 | [`Alshina6`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave6/extract_out.txt) |
| MSRK5 | 6 | [`MSRK5`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave6/extract_out.txt) |
| MSRK6 | 6 | [`MSRK6`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave6/extract_out.txt) |
| SIR54 | 6 | [`SIR54`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave6/extract_out.txt) |
| Ralston4 | 6 | [`Ralston4`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave6/extract_out.txt) |
| RKO65 | 6 | [`RKO65`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave6/extract_out.txt) |
| RKM | 6 | [`RKM`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave6/extract_out.txt) |
| PSRK4p7q6 | 6 | [`PSRK4p7q6`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave6/extract_out.txt) |
| PSRK3p6q5 | 6 | [`PSRK3p6q5`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave6/extract_out.txt) |
| PSRK3p5q4 | 6 | [`PSRK3p5q4`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave6/extract_out.txt) |
| Vern6 6(5) | 7 | [`Vern6`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave7/onestep_wave7_out.txt) |
| Vern7 7(6) | 7 | [`Vern7`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave7/onestep_wave7_out.txt) |
| Vern8 8(7) | 7 | [`Vern8`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave7/onestep_wave7_out.txt) |
| Vern9 9(8) | 7 | [`Vern9`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave7/onestep_wave7_out.txt) |
| RKV76IIa 7(6) | 7 | [`RKV76IIa`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave7/onestep_wave7_out.txt) |
| TanYam7 7(6) | 7 | [`TanYam7`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave7/onestep_wave7_out.txt) |
| TsitPap8 8(7) | 7 | [`TsitPap8`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave7/onestep_wave7_out.txt) |
| DP8 | 7 | [`DP8`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave7/onestep_wave7_out.txt) |
| Feagin10 | 7 | [`Feagin10`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave7/onestep_wave7_out.txt) |
| Feagin12 | 7 | [`Feagin12`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave7/onestep_wave7_out.txt) |
| Feagin14 | 7 | [`Feagin14`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave7/onestep_wave7_out.txt) |
| Leap Frog | baseline | [`leapFrog`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| Symplectic Euler | baseline | [`symplecticEuler`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| Velocity Verlet | baseline | [`velocityVerlet`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| PEFRL | baseline | [`PEFRL`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| VEFRL | baseline | [`VEFRL`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| EPEC | baseline | [`midpoint`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| EPEC Modified | baseline | [`heunsMethod`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| TVD RK3 | baseline | [`TVDRK3`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| TVD RK2 | baseline | [`TVDRK2`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| Semi-Implicit Euler | baseline | [`<lambda>`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| Explicit Euler | baseline | [`<lambda>`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| Backward Euler (implicit) | baseline | [`backwardEuler`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| Implicit Midpoint | baseline | [`implicitMidpoint`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| Trapezoidal (Crank-Nicolson) | baseline | [`trapezoidal`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| SDIRK2 | baseline | [`SDIRK2`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| TR-BDF2 | baseline | [`TRBDF2`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| ESDIRK3(2)4L[2]SA | baseline | [`ESDIRK324L2SA`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| ESDIRK4(3)6L[2]SA | baseline | [`ESDIRK436L2SA`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| Kvaerno3 | 8 | [`Kvaerno3`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave8/exact_values.py) |
| Kvaerno4 | 8 | [`Kvaerno4`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave8/exact_values.py) |
| Kvaerno5 | 8 | [`Kvaerno5`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave8/exact_values.py) |
| KenCarp3 | 8 | [`KenCarp3`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave8/exact_values.py) |
| KenCarp4 | 8 | [`KenCarp4`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave8/exact_values.py) |
| KenCarp47 | 8 | [`KenCarp47`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave8/exact_values.py) |
| KenCarp5 | 8 | [`KenCarp5`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave8/exact_values.py) |
| KenCarp58 | 8 | [`KenCarp58`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave8/exact_values.py) |
| ESDIRK3(2)5L[2]SA | 8 | [`ESDIRK325L2SA`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave8/exact_values.py) |
| ESDIRK4(3)6L[2]SA2 | 8 | [`ESDIRK436L2SA2`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave8/exact_values.py) |
| ESDIRK4(3)7L[2]SA | 8 | [`ESDIRK437L2SA`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave8/exact_values.py) |
| ESDIRK5(4)7L[2]SA2 | 8 | [`ESDIRK547L2SA2`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave8/exact_values.py) |
| ESDIRK5(4)I8L[2]SA | 8 | [`ESDIRK54I8L2SA`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave8/exact_values.py) |
| ESDIRK6(5)9L[2]SA | 8 | [`ESDIRK659L2SA`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave8/exact_values.py) |
| SSPSDIRK2 | 8 | [`SSPSDIRK2`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave8/exact_values.py) |
| ARS222 | 8 | [`ARS222`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave8/exact_values.py) |
| ARS232 | 8 | [`ARS232`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave8/exact_values.py) |
| ARS343 | 8 | [`ARS343`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave8/exact_values.py) |
| ARS443 | 8 | [`ARS443`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave8/exact_values.py) |
| BHR553 | 8 | [`BHR553`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave8/exact_values.py) |
| Cash4 | 8 | [`Cash4`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave8/exact_values.py) |
| CFNLIRK3 | 8 | [`CFNLIRK3`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave8/exact_values.py) |
| Hairer4 | 8 | [`Hairer4`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave8/exact_values.py) |
| Hairer42 | 8 | [`Hairer42`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave8/exact_values.py) |
| SFSDIRK4 | 8 | [`SFSDIRK4`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave8/exact_values.py) |
| SFSDIRK5 | 8 | [`SFSDIRK5`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave8/exact_values.py) |
| SFSDIRK6 | 8 | [`SFSDIRK6`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave8/exact_values.py) |
| SFSDIRK7 | 8 | [`SFSDIRK7`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave8/exact_values.py) |
| SFSDIRK8 | 8 | [`SFSDIRK8`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../scripts/coefficients/wave8/exact_values.py) |
| Gauss-Legendre 2 | baseline | [`gaussLegendre2`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| Radau IIA s=2 | baseline | [`radauIia2`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| Gauss-Legendre 3 | 9 (first batch) | [`gaussLegendre3`](../../src/warpSPHIntegrators/drivers/implicit/coupled.py) | [validation](../development/numerical-qualifications.md#registered-three-stage-collocation) |
| Radau IIA s=3 | 9 (first batch) | [`radauIia3`](../../src/warpSPHIntegrators/drivers/implicit/coupled.py) | [validation](../development/numerical-qualifications.md#registered-three-stage-collocation) |
| ARK3(2)4L[2]SA | baseline | [`ARK324L2SA`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| ARK4(3)6L[2]SA | baseline | [`ARK436L2SA`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| Newmark | baseline | [`newmark`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| BDF1 | baseline | [`BDF1`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| BDF2 | baseline | [`BDF2`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| BDF3 | baseline | [`BDF3`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| BDF4 | baseline | [`BDF4`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| BDF5 | baseline | [`BDF5`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| IMEX Euler | baseline | [`IMEXEuler`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| SBDF2 | baseline | [`SBDF2`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| SBDF3 | baseline | [`SBDF3`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| CNAB2 | baseline | [`CNAB2`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| CNLF2 | 10 | [`CNLF2`](../../src/warpSPHIntegrators/drivers/history/imex.py) | [validation](../development/numerical-qualifications.md#mebdf2-and-cnlf2) |
| MEBDF2 | 10 | [`MEBDF2`](../../src/warpSPHIntegrators/schemes/definitions/dirk.py) | [validation](../development/numerical-qualifications.md#mebdf2-and-cnlf2) |
| Adams-Bashforth 2 | baseline | [`AB2`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| Adams-Bashforth 3 | baseline | [`AB3`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| Adams-Bashforth 4 | baseline | [`AB4`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| Adams-Bashforth 5 | baseline | [`AB5`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| Adams-Bashforth-Moulton 2 (PECE) | baseline | [`ABM2`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| Adams-Bashforth-Moulton 3 (PECE) | baseline | [`ABM3`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| Adams-Bashforth-Moulton 4 (PECE) | baseline | [`ABM4`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| Adams-Bashforth-Moulton 5 (PECE) | 10 | [`ABM5`](../../src/warpSPHIntegrators/drivers/history/adams.py) | [validation](../development/numerical-qualifications.md#variable-step-adams) |
| SSPRKMSVS32 | 3 | [`SSPRKMSVS32`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_multistep.py) |
| SSPRKMSVS43 | 3 | [`SSPRKMSVS43`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_multistep.py) |
| Adams-Moulton 2 (implicit) | baseline | [`AM2`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| Adams-Moulton 3 (implicit) | baseline | [`AM3`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| Adams-Moulton 4 (implicit) | baseline | [`AM4`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| RKC1 | baseline | [`RKC1`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| RKC2 | baseline | [`RKC2`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| RKL2 | baseline | [`RKL2`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| ROS3P | baseline | [`integrateROS3P`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| ETD2RK | baseline | [`integrateETD2RK`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |
| EXPRB32 | baseline | [`integrateEXPRB32`](../../src/warpSPHIntegrators/schemes/registry.py) | [record](../../tests/test_convergence.py) |

## Other dispositions

| Candidate | Status | Reason |
|---|---|---|
| pRRK22 / pRRK33 / pRRK54 | implemented | Standalone drivers depend on kappa and dt; no fixed registry entry |
| SplitEuler | equivalent | Forward Euler on combined `f1+f2`; old Symplectic Euler equivalence corrected by source inspection |
| ARS232 implicit side | equivalent | Stored implicit tableau equals ARS222; both public registrations retained; upstream additive pairs differ |
| Anas5 / FRK65 | deferred | Parameter-dependent fitted tableaus need a runtime parameter/step contract |
| PFRK87 | deferred | perform_step! computes nu=omega*dt and runtime coefficients; fixed cache alone does not define the phase-fitted map |
| SDIRK22 | excluded | Algorithm constructor returns Trapezoid; compact tableau exists but no trustworthy algorithm oracle |
| ExplicitTableaus.DormandPrince | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.RKF5 | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.RungeFirst5 | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.Cassity5 | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.Lawson5 | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.LutherKonen5 | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.LutherKonen52 | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.LutherKonen53 | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.PapakostasPapaGeorgiou5 | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.PapakostasPapaGeorgiou52 | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.Tsitouras5 | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.BogakiShampine5 | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.SharpSmart5 | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.BogakiShampine3 | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.CashKarp | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.RKF4 | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.Butcher63 | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.Butcher6 | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.Butcher62 | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.Verner6 | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.DormandPrince6 | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.SharpVerner6 | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.Verner9162 | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.Verner916 | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.VernerRobust6 | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.VernerEfficient6 | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.Verner7 | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.Verner8 | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.Papakostas6 | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.Lawson6 | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.TsitourasPapakostas6 | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.DormandLockyerMcCorriganPrince6 | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.TanakaKasugaYamashitaYazaki6D | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.TanakaKasugaYamashitaYazaki6C | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.TanakaKasugaYamashitaYazaki6B | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.TanakaKasugaYamashitaYazaki6A | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.MikkawyEisa | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.Chummund6 | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.Chummund62 | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.Huta62 | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.Huta6 | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.EnrightVerner7 | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.VernerRobust7 | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.VernerEfficient7 | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.SharpVerner7 | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.SharpSmart7 | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.TanakaYamashitaEfficient7 | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.TanakaYamashitaStable7 | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.CooperVerner8 | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.CooperVerner82 | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.Curtis8 | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.EnrightVerner8 | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.dverk78 | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.TsitourasPapakostas8 | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.VernerRobust9 | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.VernerEfficient9 | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.Sharp9 | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.Tsitouras9 | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |
| ExplicitTableaus.Tsitouras92 | awaiting verification | Enumerated primary-source candidate; map equivalence, source estimator and a useful niche have not been established |

All four planned ExplicitTableaus files have now been enumerated. Similar names
are not proof of map equivalence; each candidate remains awaiting verification
until algebraic/numerical screening and a consumer justify a disposition.
PFRK87 is deferred because the inspected `perform_step!` evaluates `nu=omega*dt`
and constructs phase-fitted coefficients at runtime. It needs a parameter/step
contract and small-phase limit tests, like Anas5/FRK65, before registration.
The [current execution plan](../../REPOSITORY_PLAN.md) owns scheduling.

The Phase 6 three-stage scale limitation was resolved by the spatial backend;
the s=3 methods are registered and higher stages 2–9 are supplied by a factory.
See [the first registration](../development/numerical-qualifications.md#registered-three-stage-collocation) and
[higher-stage validation](../development/numerical-qualifications.md#parameterized-collocation).

`ExpandedRK` supplies 54 screened main maps and 19 companions from LowStorageRK, outside fixed registration. [The screening record](../development/numerical-qualifications.md#expanded-runge-kutta) distinguishes six omitted main methods and one omitted companion from low-storage execution work.

`AdaptiveAdams` supplies bounded accepted PECE target orders 3–5, with [source defects, policy and consumer evidence](../development/numerical-qualifications.md#adaptive-adams). Full source order-1–12/FSAL/startup semantics remain distinct.

[The improved-IRKN audit](../development/irkn-source-audit.md) distinguishes broken/missing constant-cache source paths from usable autonomous mutable recurrences with nonautonomous startup limitations. Corrected-history controls are diagnostics, not package implementations.
