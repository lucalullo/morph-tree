# Publishing MorphTree

Only the maintainer can authorize an upload. Complete the
[release checklist](RELEASE_CHECKLIST.md) and review the release policy in
[RELEASE_STATUS.json](../docs/RELEASE_STATUS.json). A successful build alone
does not enable either publication workflow.

The version field and its approval refer to the selected version number.
The local training record covers the Linux wheel and source installation.
The two prepared workflows still require a reviewed commit, official CI,
independent review and explicit maintainer approval for each upload.

## Build and review

1. On the reviewed main revision, run the manual
   [build workflow](../.github/workflows/test.yml) with `confirm_zero_fit_scope=true`.
2. Collect all eight successful Windows and Linux jobs from the same run and
   attempt. Keep the original artifacts and `BUILD_PROVENANCE.json` files.
3. Review the Windows and Linux Python 3.12 artifact pairs. Check that the
   two source distributions have identical payloads. Verify each wheel
   against its build record and compare the description with the README.
4. Record the full commit SHA, workflow run ID, attempt and independently
   verified SHA-256 values of the two Python 3.12 build records.

## TestPyPI and PyPI

The [TestPyPI workflow](../.github/workflows/publish.yml) and
[PyPI workflow](../.github/workflows/publish-pypi.yml) are separate,
manually dispatched operations. Each checks release eligibility and
the reviewed build origin before an authorized upload through its
protected environment. The default inputs do not request an upload.

Protect the `testpypi` and `pypi` environments with required reviewers.
Restrict the production environment to `main` and require review by
`lucalullo`. Verify TestPyPI first. The production check requires the
same three filenames and SHA-256 digests on TestPyPI as in the reviewed
bundle. Missing, extra, duplicate or yanked files stop the workflow.

For PyPI, also compare the reviewed inputs with
[the runtime reference](../docs/PYPI_RUNTIME_REFERENCE.json). If the
policy, commit, version, build attempt or artifact hashes do not match,
stop and reconcile the discrepancy. Any tracked change requires a fresh
review and CI run on the new revision.

Publish only the reviewed Windows wheel, Linux wheel and source
distribution. Keep credentials, checkout archives, build logs and review
bundles out of the published files. After publication, compare the files
downloaded from the index with the approved digests.
