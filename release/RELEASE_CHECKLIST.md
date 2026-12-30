# MorphTree 2.3.0 release checklist

## Source review

- [ ] Review the diff, licensing, version, README and public examples.
- [ ] Confirm the working tree matches the intended source inventory.
- [ ] Run `python -IB tools/check_repository.py` and the release tooling tests.
- [ ] Verify a clean checkout contains no private files or compiled scratch files.

## Build and installation

- [ ] Run the manual [build workflow](../.github/workflows/test.yml) on the reviewed main commit.
- [ ] Verify all eight jobs for Windows and Linux, Python 3.12-3.15, on one run and attempt.
- [ ] Check the native Windows backend, including the CPython 3.12.10 reference profile.
- [ ] Verify the installed wheel and source builds, test inventory and allowed exclusions.
- [ ] Compare the two source archives and check the package descriptions against the README.
- [ ] Inspect all three products, repeat representative examples and retain build provenance.

## Review and publication

- [ ] Resolve review findings and reconcile the exact commit and artifact digests.
- [ ] Record independent review, training evidence and maintainer approval for this version.
- [ ] Check the [publication policy](PUBLISHING.md) and protected environments.
- [ ] Verify the TestPyPI installation before the separately approved PyPI release.
- [ ] Compare the published files against the reviewed digests and verify a clean installation.

Changes to tracked files require a new commit and build evidence for that commit.
