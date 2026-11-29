# Prospective ten-method benchmark: scope and limitations

The prospective study was closed with declared limitations on 2026-11-29. It is not a completion or reproduction of the original P9 protocol. The historical allocation identifiers were not recovered, and EVAL was opened for the reported observations. See [qualification](../docs/QUALIFICATION.md).

## Observed coverage

- Planned: 337 allocations and ten methods, or **3,370 main slots**; **2,626 frozen** and **744 not frozen**. Initial 2,480 slots: 2,436 frozen and 44 grouped split/OOF failures, retained without retries that weaken group constraints.
- On 38 chronological allocations without declared lag, **190 vendor** models were frozen; the **190 corresponding MorphTree-family slots** were not run because forward-only internal OOF was not qualified.
- On 17 lagged-feature allocations, **170 slots** were not run without a feature availability-at-prediction-time contract.
- On 34 allocations, **340 slots** lacked admitted input (nine decoder/recipe issues and 25 group/class/data-support issues requiring source reinspection).
- **14 FIT-only grouped split/OOF allocation layouts** were judged infeasible under fixed group/class support by the subsequent audit. That does not authorize changing the original FIT partitions or claiming the 44 historical attempts passed.
- Of 674 conditional autonomous slots, **240 A parity checks** and **72 B retrainings** succeeded. The remaining conditional slots were not automatically eligible.
- EVAL metrics were recorded on **285 eligible allocations**; **234** had all ten methods, while one case contained a class unseen in FIT and lacked a valid closed-set metric.

## Results and limitations

On the 234 common complete allocations, CatBoost had mean rank **3.855**, MorphTree 2.2.0 **5.389**, prior 2.2.0 and 2.1.0 **5.374**, static parent **5.353**, blind control **5.400**. Against prior 2.2.0 MorphTree had 20 wins, 194 ties and 20 losses; against static parent 57 wins, 125 ties and 57 losses (239 paired allocations). These descriptive numbers **do not demonstrate systematic benefit from structural introspection**. Allocations share sources; the blind control changes mutation order but not every adaptive mechanism. Vendor-only chronological cases cannot be pooled with ten-method comparisons.

The original P9 is **not complete or reproduced**, and the 744 non-frozen slots have **not** become PASS. Missing historical indices, input admission, forward-only OOF, lag availability, unseen-class scoring and dependence among repeated allocations limit the interpretation of the observed results. Exposed EVAL data are not independent confirmation for a protocol adapted to these observations.

## Provenance and custody

The public [summary](results/p9_prospective_summary_20261129.json) and [ranks](results/p9_prospective_ranks_20261129.csv) are descriptive derivatives of the private Phase 1 and closure receipts. The original receipts are retained privately and referenced by SHA-256 in the [release evidence](../docs/FINAL_RELEASE_RECONCILIATION_20261129.md). Public sources exclude raw target labels, dataset caches, predictions, fitted models and credentials. No new model fits or EVAL label reads were performed in the final documentation reconciliation.
