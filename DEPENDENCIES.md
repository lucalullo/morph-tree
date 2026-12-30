# Dependencies

MorphTree 2.3.0 supports Python 3.12-3.15. The runtime dependencies in
[pyproject.toml](pyproject.toml) are NumPy (`>=1.26,<3`) and Optuna
(`==5.0.0`). Optuna is installed even when final numerical tuning is disabled.

The platform wheels include MorphTree's histogram and traversal kernels.
Building from source requires a C compiler and the development headers for
the target platform. See [installation](docs/INSTALLATION.md).

## Optional packages

| Package | Used for |
| --- | --- |
| pandas | DataFrames and the CSV notebook |
| scikit-learn | Example datasets, splitting and evaluation utilities |
| Matplotlib | Diagnostic plots |
| Jupyter | Interactive notebooks |

## Build and verification

The build uses Hatchling. The release tools use `build`, PyYAML and Twine.
Linux wheel verification also uses auditwheel, pyelftools, packaging and
patchelf. The [build workflow](.github/workflows/test.yml) records the
versions for each Python and operating system combination.

MorphTree's original code is distributed under the [MIT license](LICENSE).
Dependencies retain their respective licenses.
