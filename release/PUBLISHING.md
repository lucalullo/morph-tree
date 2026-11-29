# Owner-controlled publication

GitHub, TestPyPI and PyPI publication belong exclusively to the owner. Existing
workflows, protected environments and approval gates remain in place. This source delivery performs no Git writes, remote publication or upload.
Private CI qualification and any official hosted build are separately owner-run.
Do not supply credentials to a preparation script or bypass environment approval.

Before running the existing release workflows, close the unchecked items in
[RELEASE_CHECKLIST.md](RELEASE_CHECKLIST.md), inspect the actual source/artifact
manifests and follow [TestPyPI/PyPI guidance](../docs/PYPI_PUBLISHING.md). The badge
and existing published distributions do not qualify this new assembled source.

## 2026-11-29 scientific acceptance and release identity

The owner accepted closure of the P9 **prospective study with declared limitations**. This satisfies the revised scientific release criterion, but not the original P9 protocol. Its uncompleted slots and lack of demonstrated superiority remain public. See [reconciliation](../docs/FINAL_RELEASE_RECONCILIATION_20261129.md).

Private CI run 46286171597 passed six profiles on the prior editorial source snapshot. This final document reconciliation changes source and sdist hashes. The owner must review and run official same-commit CI again; do not reuse the private run as proof for a different source snapshot, and do not publish or upload without separate authorization.
