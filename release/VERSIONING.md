# Versioning and compatibility

The package version is declared in [pyproject.toml](../pyproject.toml).
Check it against the installed package, wheel metadata and source
distribution before a release.

The package version, saved-model schema, native ABI and exported program
identity serve different purposes. Preserve the original file and checksum
when reloading a model. Use the [migration guide](../docs/MIGRATION.md)
to distinguish restoring weights from fitting a new model.

A build record applies to a particular commit and set of artifacts.
Changing a source file requires a new source distribution and verification
of the affected artifacts.
