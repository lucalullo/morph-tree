# MorphTree 2.2.0 qualification

MorphTree 2.2.0 remains a release candidate awaiting owner approval. The private final-package CI succeeded on six Windows/Linux CPython 3.12-3.14 profiles for source SHA-256 `1b81e95faf5c666f681f09fef4132eeb78dcc2412eaa7fe7f14c83d0e683f2d6` (run 46286171597). The later documentation reconciliation changes source/sdist bytes but not learning code. Fresh same-commit official CI and artifact review remain prerequisites to publication. [Machine-readable scope](RELEASE_STATUS.json) and [final reconciliation](FINAL_RELEASE_RECONCILIATION_20261129.md).

## Learning and structural evolution

The public classifier and regressor screen Boost and Bag, diagnose the selected
parent, train compatible structural mutations and compare them on SEARCH.
The selected program is frozen before numerical Optuna and the configured
refit. Automatic operators include Frontier with partitions32 and supported
typed Boost-regression compositions. Genealogies retain acceptances, rollbacks
and stop reasons.

The integrated Wine source check is complete on Windows x64, CPython 3.12.10,
with the explicit Python backend. Screening selected Boost. Log-loss on 25
SEARCH rows decreased from 0.239278 to 0.207830 with Frontier2 and to 0.187053
with Frontier3. Both structural changes were accepted. After program freeze,
both numerical trials completed; trial 1 selected 884 estimators with SEARCH
log-loss 0.112189. Full refit on 106 SOURCE rows completed, with persistence,
predictor export and qualified V2 trainer export. Five earlier components were
reused and two new components (5,304 scalar trees) were trained. No EVAL
targets were opened. See [Wine evidence](WINE_QUALIFICATION.json). This is a
source-level integration check, not an independent predictive benchmark or
qualification of the final installed wheel.

Learning code and native sources remain byte-identical to the privately tested source.
The README contract in the embedded manifest and its Python inventory hash were corrected; official CI 46300864092 passed on the reviewed base.
The subsequent 2.1.0 continuity candidate restores the public README section order, ROADMAP.md and research/README.md while retaining the 2.2.0 benchmark and release directories. Its new README, sdist inclusion list and manifest hashes are recorded separately in the active reference; owner review of these exact bytes and fresh same-commit CI are pending. No learner or native C code is changed.
Historical assembly-status fields retain their original scope. See the active runtime reference and RELEASE_STATUS.json for the metadata-only review; fresh final-commit CI remains required.

A separate synthetic regression run evaluated Frontier2 and Frontier3 after
rollback from the same parent. Their SEARCH MSE values were 0.917631 and
0.919498, against the parent's 0.917631. Both children were rejected.
The final weights belonged to the retained parent. Structural execution and
predictive improvement have separate evidence requirements.

## Preprocessing, classification and persistence

Regression, binary and multiclass Python fits have exercised preprocessing,
training, probabilities where applicable, numerical selection and refit.
Changing only held-out features or labels preserved fold preprocessing and
weights when the training family was fixed. Classification covered eight
paired perturbations. Automatic screening kept the same family in five
comparisons; controlled training-family references completed the remaining
three. These results concern fold isolation within the tested profiles.

Saved models retain the program, numerical settings, preprocessing, class
order, weights, selected data role and genealogy. Recovery and deterministic
cold restart have been verified on Windows Python. Continuation without
recalculating training is outside the supported checkpoint contract.

Four application-interruption checks around replacement of a model and its
CURRENT pointer recovered a complete old or new state. A simulated storage
shortage and a truncated model preserved access to the previously selected
weights. A resource refusal in the Python full-refit handler discarded the
unfinished component and preserved the TRAIN parent. Physical power loss and
a failure inside the native backend require separate qualification.

## Refit and predictive limits

Refit can change learned cuts, topology and weights while retaining the frozen
learning program. It can improve or worsen external predictions.

In the eight-person UCI 301 comparison, the evolved model's log-loss changed
from 0.849059 before refit to 0.724983 afterwards. The static model changed
from 0.744601 to 0.774732. The optional SOURCE guard retained both refits.
The comparison reused exposed evaluation data and remains exploratory.
The guard's empirical SOURCE rule provides no guarantee of future loss.

The experimental diagnostic ranking has not demonstrated the required
predictive and economic benefit and is excluded from the default policy.
Recorded negative and inconclusive results remain part of the evaluation.

## Autonomous learning-algorithm export

The V2 study verified 80 native/autonomous pairs across 36 ordinary, 24
Frontier and 20 typed programs. It checked preprocessing, structure,
parameters, weights, predictions and persistence. Classification also checked
classes and probabilities. The registry contains 41 V2 parameter-family
descriptors, alongside the historical exact profiles and three V1 contracts.

The qualified V2 environment is 64-bit Windows with CPython 3.12.10,
NumPy 2.5.4 and the explicit Python backend. Public export checks program,
numerical and environment applicability. An unsupported trainer reports its
reason for rejection. Exporting a fitted predictor and exporting a trainer
are separate capabilities. [Export API](AUTONOMOUS_EXPORT.md)

The exporter preserves the frozen learning rules. Adaptive discovery,
numerical selection and the refit-selection policy remain part of MorphTree.
The installed pre-editorial wheel and sdist completed 12 exact autonomous retrainings in the certified Windows Python 3.12 profile; 30 expected trainer refusals on other profiles were preserved. This does not expand the certificate.

## Performance and benchmarks

Four matched public fits on one synthetic regression input produced identical
programs, weights, decisions and predictions with the shared acquisition
cache disabled, cold or warm. The warm fit reused all five components.
Two uncached fits took 1.808 s wall. A cold fit, a warm fit and cache release
took 1.693 s. Subtracting measured receipt I/O gives 1.406 s and 1.474 s.
The net benefit is inconclusive in this small comparison.

The preliminary benchmark contains 36 results from four real datasets and
nine methods. Those measurements belong to the earlier reference candidate.
The current direct comparison completed all 1,488 terminal slots, including
1,462 successful scores, on 248 allocations from 127 sources. The 26 remaining
MorphTree cases were blocked by grouped split/OOF constraints. The direct
comparison is exploratory, with no independent EVAL and no external tuning.
A later prospective P9 campaign with ten methods froze 2,626 of 3,370
planned main model slots, scored EVAL on 285 eligible allocations and
obtained 234 complete all-ten comparisons. It verified 240 autonomous A
parities and 72 B retrainings. CatBoost ranked first by mean rank; the
new MorphTree did not establish a systematic advantage over the static
parent or prior MorphTree. Another 44 fits failed the split/OOF gate, and
700 planned main slots were ineligible for input/forward-OOF/lag reasons.
This is **not completion of the original P9**. The owner expressly closed the prospective study **with declared limitations** on 2026-11-29, revising the scientific release criterion without relabelling the unfinished historical experiment as complete.
[Methodology and results](../BENCHMARKS.md) · [Prospective evaluation scope](../benchmarks/P9_SCOPE.md)

## Environments and release checks

Six hosted x86-64 profiles passed the wheel and rebuilt-from-sdist checks.
Each used 76 tests twice per artifact type (304 test executions per profile):
1,824/1,824 total. The package campaign also completed 36 C fits, six Python
reference fits and 12 exact standalone retrainings, with 30 expected trainer
export refusals. The C fits used one Optuna trial and synthetic fixtures for
regression, binary and multiclass. Standalone predictor parity and persistence
were checked. The earlier separate Windows native gate passed 57/57; the
Linux Docker zero-fit campaign passed 456/456. These are different campaigns,
not independent performance trials.

| Platform | CPython | Wheel / sdist |
|---|---|---|
| Windows Server 2025 x64 | 3.12.10, 3.13.17, 3.14.10 | PASS |
| Hosted Linux x86-64, glibc 2.39 | 3.12.16, 3.13.18, 3.14.10 | PASS |

The manylinux audit of the input Linux wheel preserved its package and ELF
payload; it is not a runtime test on every older libc. The host Windows 11
Smart App Control policy and Windows Sandbox blocked native components;
qualification on an authorized hosted runner did not change those policies.
See [package evidence](PACKAGE_QUALIFICATION_20261129.json) for exact input,
rebuilt and audited artifact hashes, environments and scope. The test suite
was corrected to require refusal of trainer export from an artificial model
without a freeze receipt; no runtime change was made. Private CI run 46286171597 subsequently qualified the updated README and distributions on the pinned 214-file source. This further documentation-only reconciliation changes the sdist source identity, so a fresh final-commit build and official hosted CI remain required. No publication is authorized.

## Evidence inherited from earlier releases

| Record | Executed scope |
|---|---|
| [RC training](RC_TRAINING_SUMMARY.json) | Six installed fits across Windows x64 and Ubuntu 24.04 WSL2 with CPython 3.12. |
| [2.1.0 training](TRAINING_SUMMARY210.json) | Regression, binary and multiclass on Windows and Linux, with numerical trials and native training. |
| [Capacity comparison](CAPACITY.md) | Historical 2.1.0 comparison of two, four and eight rounds across six datasets and three seeds. |
| [Linux wheel audit](LINUX_WHEEL_AUDIT.json) | Historical symbol and payload audit. Whole-pipeline support depends on the recorded runtime profile. |
