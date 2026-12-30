# MorphTree 2.3.0 release notes

Version 2.3.0 separates the reusable training program from the fitted model.
Use `discover()` to select a program and pass it as `algorithm=` to a new
estimator. For certified programs and environments, `export_algorithm()`
also writes an autonomous trainer. Save the fitted model to retain its
learned weights for inference.

For a comparison on your own data, follow the [benchmark methodology](BENCHMARKS.md).
The [qualification checks](docs/QUALIFICATION.md) cover software behavior
and compatibility. They do not measure predictive gains on new datasets.

## Model inspection and reporting

Display split counts, shared tree paths and predictive loss changes by feature.
Compare individual predictions with an explicit reference. Export training
reports as HTML, CSV or JSON. Charts use Matplotlib only when requested.

The default save operation still returns a SHA-256 string. Request
`return_format="result"` for a structured receipt with the saved path, file
size, retained variants and digest. Set `verbosity=1` for training stages
or `verbosity=2` for mutation decisions and completed tuning trials.

[API guide](docs/API.md#model-inspection) | [Changelog](CHANGELOG.md)
