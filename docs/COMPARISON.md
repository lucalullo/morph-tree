> **2.2.0 preparation:** the corrected source has a completed exploratory direct comparison in [BENCHMARKS.md](../BENCHMARKS.md). Final editorial artifact review remains open. Historical 2.1.0 results below apply to their original artifacts and environments. See [current qualification](QUALIFICATION.md).

# Measured comparisons and limits
The scalar-conversion engineering change in the frozen native engine produced
1.55–2.23× inference speedups in recorded profiles. This is not a universal
training or inference speedup. Historical native whole-fit comparisons remain
scoped to their datasets/environments; no new RC timing is implied by a rebuild.

Stellar VALIDATION:2round BA0.879211;8round BA0.920422,log-loss0.144333,
STARrecall85.03%,STARinM48.11%. Equal-capacity static/evolutionary packets were
identical; all four proposals rolled back. HGB reference BA0.947921,log-loss
0.289208. Metrics rank models differently. More capacity is not a mutation gain;
no general competitiveness claim or fresh independent realTEST confirmation.

OBSERVATION112:two OOFfits/48trees,exact old per-row loss,21.609/21.344s fit;
worker peakWS496.96MiB. This isolated acquisition is not a whole-fit benchmark.
STARmean probability inM matches prevalence closely despite poor recall; this
does not prove full calibration or irreducibility. Feature interactions remain
hypotheses; diagnostic/planner/local mutation prototypes are not distributed.
