# MorphTree 2.3.0 qualification

## What the checks cover

| Check | What it establishes |
| --- | --- |
| Source inventory | The files match the source manifest and exclude private work areas. |
| Distribution audit | The wheel and source archive match the expected package contents, metadata and README. |
| Installed tests | Public interfaces, validation, persistence and numerical kernels behave as tested on that platform. |
| Training examples | Training, inspection and export work for the particular input and configuration exercised. |
| Held-out evaluation | A comparison measures predictive quality only for the specified data and protocol. |

## Supported environments

The package requires Python 3.12-3.15. Native wheels target Windows x64
and Linux x86-64. Source builds require a compatible C toolchain. A native
check applies to the actual operating system, interpreter, numerical
dependencies and binary used in that check.

The [manual build workflow](../.github/workflows/test.yml) checks the wheel
and an installation from source on both operating systems. It repeats
the installed tests without training a model. Platform-specific exclusions
are listed explicitly by [the checker](../tools/check_installed.py).
The Windows CPython 3.12.10 reference profile requires the full suite.
A successful Linux or Python-only run cannot verify a Windows DLL.

## Interpreting model reports

The [inspection notebook](../examples/scalable_notebook.ipynb) compares
predictions before and after saving. It also checks that the reference
prediction and feature contributions reconstruct the reported probability.

Split counts measure structural usage. Permuting a column measures the
change in validation loss under a particular perturbation. Local
explanations depend on the selected reference rows and sampled orders.
These quantities answer different questions and do not establish causality.

## Scope of the evidence

Acceptance of a mutation shows an improvement under the internal selection
rule. It does not guarantee a better result after refit on unseen data.
A trainer export requires a matching [program and environment](AUTONOMOUS_EXPORT.md).
The ability to export predictions alone does not qualify a trainer.

See the [benchmark methodology](../BENCHMARKS.md) and
[release checklist](../release/RELEASE_CHECKLIST.md).
