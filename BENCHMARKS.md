# Measured comparisons and limits

The repository includes [36 authentic preliminary reference results](benchmarks/results/README.md),
[JSON with uncertainty and economic comparisons](benchmarks/results/preliminary_reference_20261127.json),
[CSV](benchmarks/results/preliminary_reference_20261127.csv) and the
[frozen configurations/provenance](benchmarks/protocol.json).

## Scope

Four real bundled datasets cover regression (Diabetes), binary classification
(Breast Cancer) and multiclass classification (Iris, Wine). Nine methods are
retained: MorphTree 2.2 reference, MorphTree 2.1, static parent, fixed-order blind,
XGBoost, LightGBM, CatBoost, Random Forest and HistGradientBoosting. The seed is
20261127; one worker is used. Exact duplicate feature records are grouped by the
recorded protocol. The JSON retains group/row/protocol hashes and constructor
settings. Dataset helpers and competitor packages are optional benchmark tools,
not the MorphTree learner or its mandatory runtime dependencies.

These fits measure the **previous qualified reference source**, not the new
assembled engine. Evaluation is previously exposed and exploratory. No new target
reads or scoring were performed to create this public view. The source bundle
hash and each original result/model/closure hash are retained without private
filesystem paths. Original receipts and models remain preserved outside the
public repository.

The evaluation runner has two recorded versions. The original produced 33 results.
The three XGBoost classification results used a version that also handles bounded
float32 probability roundoff. Both use the same loss definitions, class order and
held-out rows. Each dataset records the runner digest for each method in
`evaluation_protocol_sha256_by_method` in the [protocol](benchmarks/protocol.json).

Methods use their frozen operational configurations, not a universal exhaustive
hyperparameter search or equal-tree-count budget. MorphTree's full fit includes
screening, diagnosis, mutations, numerical selection and refit. Report both its
search investment and the cost/quality of later autonomous reuse. Unknown costs
are not zeros or hypothetical training times.

## Results

![Predictive loss](benchmarks/results/predictive_loss.svg)

![Complete worker wall time](benchmarks/results/worker_wall_time.svg)

![Observed private commit](benchmarks/results/private_commit.svg)

For regression the primary loss is MSE; classification uses log-loss. Rankings
are point rankings under those metrics, not statistically established universal
wins. The pointwise paired block-bootstrap intervals in the JSON are conditional
on the recorded groups, exploratory and not multiplicity-corrected. Preserve
wins, losses, ties and inconclusive results.

Worker wall/CPU includes its recorded full scope; fit-only cost is separate.
Inference tables retain the actual batch size and API-call count. Windows Job
private commit and sampled owned-process working sets are not aggregate RSS.
Model sizes are the actual saved artifacts. Native/autonomous quality and time
comparisons are retained, including worse predictive outcomes after reuse.
The previous 2.2/2.1 predictor ties are not hidden.

## Current assembled engine

Three public fits completed in the earlier assembled-engine benchmark. The
subsequent integrated Wine check completed two structural acceptances, both
post-freeze numerical trials, full refit on 106 SOURCE rows, persistence and
exports. SEARCH log-loss was 0.239278 for P0, 0.207830 for Frontier2, 0.187053
for Frontier3 and 0.112189 for the selected numerical trial. These are internal
selection measurements, not held-out predictive results. The residual execution
reused five components and trained two new components, so its measured time is
not a cold full-fit benchmark. No EVAL targets were opened.
[Wine evidence](docs/WINE_QUALIFICATION.json).

## Current engine: direct comparison without external tuning (2026-11-29)

The corrected 2.2.0 source was compared with five established libraries on
248 outer FIT/SEARCH allocations from 127 source identifiers. All 1,488
planned method slots reached a terminal status; 1,462 yielded a score.
MorphTree completed 222/248; each comparator completed 248/248. The shared
comparison set therefore contains 222 allocations (92 regression, 61 binary,
69 multiclass). These are exploratory results, **not independent EVAL or P9**.

All six methods used the same outer rows and allocation seed, one requested
thread, fixed presets, no external tuning, and the same external 1,500 s
worker and 2 GiB Job limits. MorphTree used its explicit Python backend,
`use_optuna=False`, automatic structural search (up to two mutation attempts),
configured refit and a 1,200 s internal fit limit. It recorded 151 accepted
structural changes among successful runs. Vendor engines used their own
implementations with train-only median/one-hot preprocessing; MorphTree used
its own raw-table preprocessing and grouped internal split/OOF procedure.
The settings do not equalize actual work, model size or internal search.
The final distribution still supports Optuna; this switch applies to this
benchmark only. Versions, metrics and measured costs are in the public CSV.

| Method | Completed / 248 | First places / 222 (ties included) | Mean rank | Median fit (s)* |
|---|---:|---:|---:|---:|
| CatBoost | 248 | 72 | 2.351 | 1.056 |
| Random Forest | 248 | 41 | 3.338 | 0.076 |
| MorphTree 2.2.0 | 222 | 59 | 3.414 | 0.224 |
| LightGBM | 248 | 22 | 3.646 | 0.018 |
| HistGradientBoosting | 248 | 24 | 3.962 | 0.048 |
| XGBoost | 248 | 9 | 4.288 | 0.062 |

*Median fit wall time uses each method's own successful cases (222 or 248),
not an equal-case speed ranking. Preprocessing, scoring and serialization are
separately recorded. Peak working set is a sampled process metric, not a
complete memory or aggregate RSS guarantee. Lower ranks/losses are better.
Ranks average exact ties; first places include ties, so counts may exceed 222.

![First places and completion](benchmarks/results/direct_first_places.svg)

![Mean ranks on common completed allocations](benchmarks/results/direct_mean_rank.svg)

| Task | Attempted allocations | Common completed | MorphTree first places | MorphTree mean rank |
|---|---:|---:|---:|---:|
| Regression | 101 | 92 | 20 | 3.967 |
| Binary | 72 | 61 | 12 | 3.262 |
| Multiclass | 75 | 69 | 27 | 2.812 |

CatBoost has the best overall mean rank; MorphTree has the second-highest
first-place count and third-best mean rank. MorphTree has the most first
places in multiclass but not the best multiclass mean rank. Regression is
its weakest task by mean rank. These are conditional descriptive comparisons;
no confidence of universal superiority, causal mutation gain or statistical
independence is claimed. Multiple allocations reuse sources. The paired
source-level relative loss averages in the JSON can be unstable near zero
baseline loss and are not used as a single overall performance measure.

### Non-completions and exclusions

14 MorphTree slots were rejected before fit by the grouped inner split;
12 were stopped when a required grouped OOF partition was unavailable. The
recorded reasons are group counts, class-group support or joint partition
infeasibility under this protocol. No timeout was recorded. Do not force
these allocations to fit by splitting protected groups or exposing held-out
labels. They are retained, not silently removed from coverage denominators.
89 of the 337 prospective allocations were excluded from the *direct* comparison:
55 temporal/restricted, 31 not admitted and 3 blocked by recipe/contract.
The original P9 index identities were not recovered; this prospective
subset is not a substitute for independent scientific confirmation.

### Saved results

- [All 1,488 terminal records (CSV)](benchmarks/results/direct_no_optuna_20261129.csv)
- [Summary, paired comparisons and provenance (JSON)](benchmarks/results/direct_no_optuna_20261129.json)
- [All 89 excluded allocations (CSV)](benchmarks/results/direct_exclusions_20261129.csv)

The direct benchmark remains an exploratory FIT/SEARCH comparison without EVAL.
The owner subsequently required P9 completion before release. A separate
prospective P9 campaign has evaluated a limited EVAL subset, as described
below; the original P9 has not been completed. Private raw data, weights and
execution receipts remain outside the repository.

## Prospective P9 with EVAL (partial, 2026-11-29)

The original 200-source P9 indices were not recovered. A distinct, approved
prospective protocol scheduled **337 allocations x ten methods = 3,370 main
slots**, plus **674 conditional autonomous slots**. This must not be labelled
an exact reproduction of the original P9. All outcomes, including blocked
cases, are retained.

The first tranche terminated all 2,480 non-temporal slots and froze 2,436
models, while 44 fits failed on grouped internal split/OOF constraints. The
follow-up froze 190 vendor fits on 38 no-declared-lag chronological allocations
and did not rerun the first tranche. The final main ledger contains:

| Main-fit status | Slots |
|---|---:|
| Frozen | 2,626 |
| Split / OOF fit or freeze error | 44 |
| No admitted input (34 allocations) | 340 |
| No forward-only MorphTree OOF qualification (38 allocations x five arms) | 190 |
| Lag availability unqualified (17 allocations x ten methods) | 170 |
| **Planned** | **3,370** |

The conditional autonomous slots yielded 240 A parity passes and 72 B
new-data retrainings. There were 97 unavailable parents per slot type and
168 other B cases with no safe, disjoint sibling SOURCE. These are
not-applicable outcomes, not additional successful fits.

After the freeze, the continuation scored eligible EVAL partitions on
**285 allocations**; 234 had all ten methods scored and 38 chronological
allocations had only five vendor methods. A further EVAL allocation contained
an unseen class that prevents the recorded closed-set classification score.
No EVAL labels had been read in the first-tranche freeze campaign. Multiple
allocations can derive from the same source, so the observations are not
statistically independent studies.

### All-ten common-case results (234 allocations, 120 source identifiers)

| Method | Mean rank | First places, ties included |
|---|---:|---:|
| CatBoost | 3.855 | 74 |
| Random Forest | 5.115 | 43 |
| MorphTree static parent | 5.353 | 41 |
| MorphTree previous 2.2.0 | 5.374 | 48 |
| MorphTree 2.1.0 | 5.374 | 48 |
| **MorphTree 2.2.0** | **5.389** | **51** |
| MorphTree blind control | 5.400 | 51 |
| LightGBM | 6.226 | 20 |
| XGBoost | 6.440 | 12 |
| HistGradientBoosting | 6.474 | 20 |

Lower mean rank is better. The 234-case common comparison does **not**
support a systematic predictive advantage for MorphTree's structural
introspection. On the paired subsets, the present 2.2.0 obtained 20 wins,
194 ties and 20 losses against its previous 2.2.0 reference (234 cases),
57/125/57 against the static parent (239) and 8/226/5 against the blind
control (239). The original 2.1.0 and previous 2.2.0 references tied in
these aggregate comparisons. CatBoost had the best mean rank overall.
The chronological vendor-only scores are not mixed with all-ten rankings.

This is a **partial prospective scientific result**, not a full P9 pass,
not independent evidence for every original allocation, and not permission
to alter later analyses based on observed EVAL scores. The prospective study
was closed with declared limitations; the original P9 was not completed.
[Scope and limitations](benchmarks/P9_SCOPE.md) ·
[aggregate evidence](benchmarks/results/p9_prospective_summary_20261129.json) ·
[common-case ranks](benchmarks/results/p9_prospective_ranks_20261129.csv).

## Earlier measured comparisons

The 2.1.0 scalar-conversion change produced 1.55–2.23× inference speedups in the
recorded profiles. On Stellar VALIDATION, increasing the capacity from two to
eight rounds raised balanced accuracy from 0.879211 to 0.920422. At eight
rounds, log-loss was 0.144333 and STAR recall was 85.03%. At equal capacity the
static and evolutionary model packets were identical. All four proposals rolled
back. HistGradientBoosting reached balanced accuracy 0.947921 and log-loss
0.289208. These historical measurements remain attached to their original runs.
[Capacity study](docs/CAPACITY.md) · [Comparison](docs/COMPARISON.md)

## Regenerating only the figures

`python benchmarks/plot_results.py` reads the saved public JSON and writes SVG.
It uses ReportLab 4.4.9, an optional documentation dependency. No model, raw target,
training, network access or evaluation is involved. PNG copies are included for
review. This command does not authorize a benchmark or publication.
