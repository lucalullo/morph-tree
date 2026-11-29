# Final release reconciliation - 2026-11-29

**Decision:** MorphTree 2.2.0 is technically qualified on the pinned private CI source and its prospective P9 study is **closed with declared limitations** under explicit owner approval. The historical P9 has **not** been completed. The official final commit, fresh CI, maintainer review and separate publication authorization remain open.

## Source and distribution provenance

- Private GitHub Actions run **46286171597**: six complete package profiles, Windows/Linux CPython 3.12/3.13/3.14 **PASS**. Source manifest SHA-256 `1b81e95faf5c666f681f09fef4132eeb78dcc2412eaa7fe7f14c83d0e683f2d6`, 214 checked source entries.
- Qualified Windows wheel: `morphtree-2.2.0-py3-none-win_amd64.whl`, SHA-256 `7e6281545e5c3ebf15b00e9d944f35b386e9ca66b524a24fd1e903270e31f167`.
- Qualified Linux manylinux wheel: `morphtree-2.2.0-py3-none-manylinux1_x86_64.manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_5_x86_64.whl`, SHA-256 `a5fbca676965ab150eee4c6f2da9fbf9b1213cb3b90d10a711a39643f98aada6`.
- Qualified canonical sdist: `morphtree-2.2.0.tar.gz`, SHA-256 `90a84b811f731cd067150bb94e725473610e2f01995b8416b7e4ab7224cb0064`.
- The initial reconciliation retained learner code, native sources, Python package manifests, README, packaging code and qualification tests. The subsequent editorial revision changes the README, source-distribution inventory and documentation layout, not the learner, native sources or Python runtime. The owner subsequently approved the metadata reference revision (`APPROVO LA REVISIONE DEI METADATI MORPHTREE 2.2.0`). The comparison against the private qualified source and official CI 46300864092 (commit `9553ceba0bfa13467806b8a22988cb78dc5f2926`) found 117 of 121 referenced files identical and four reviewed differences: README, sdist inclusion list, and two README-related manifests. The active reference records both identities and the exact deltas; the authentic 2.1.0 reference was restored byte-for-byte. The final metadata commit still requires fresh official CI and separate release review.
- The subsequent 2.1.0 continuity candidate restores the public README section order, ROADMAP.md and research/README.md while retaining the 2.2.0 benchmark and release directories. Its new README, sdist inclusion list and manifest hashes are recorded separately in the active reference; owner review of these exact bytes and fresh same-commit CI are pending. No learner or native C code is changed.
- This new source archive **has a different source manifest** and any rebuilt sdist will differ. The three distributions above are evidence for the earlier CI source, **not distributable artifacts claimed to be built from this reconciled source**. Final reviewed-commit CI and rebuilt-artifact hashes are required for official publication.

## Scientific owner decision

The owner explicitly entered `APPROVO CHIUSURA P9 CON LIMITI DOCUMENTATI`, recorded on 2026-11-29. Decision receipt SHA-256: `b3e6f731d6219957ec313df4e7d2bb144701a247e9fbf9897da6c2139d16cedd`. The accepted **prospective** study has 3,370 planned main slots, 2,626 frozen and **744 not frozen**. Only 234 allocations contain complete ten-method EVAL comparisons. CatBoost had the best mean rank in these cases; no systematic introspection advantage was established. The originally specified P9 and historical allocation indices remain unrecovered. Group/OOF infeasibility, 34 unadmitted inputs, forward-only temporal OOF, lag availability, unseen class and source dependence are explicitly outside the closed empirical evidence. The already exposed EVAL does not constitute untouched confirmation for a protocol adapted to these observations.

This explicit **scope revision** closes the owner's revised 2.2.0 P9 release criterion but does not turn any unexecuted trial into success. Private receipts remain in owner custody; no EVAL labels or private training data are embedded in the public repository.

## Outstanding owner-controlled release steps

1. Review the entire reconciled repository and its evidence, especially `release/RELEASE_CHECKLIST.md`, `benchmarks/P9_SCOPE.md`, `docs/RELEASE_STATUS.json` and the active 2.2 runtime reference.
2. Transfer changes to the existing official checkout without replacing `.git`, verify exact source inventory, and commit to protected `main` only with owner approval.
3. Run new official six-profile CI and the manual `test.yml` build on **that exact commit**; review `BUILD_PROVENANCE.json`, native hash, wheel/sdist metadata, installed tests and `twine check --strict`. Old run IDs and artifact SHA-256 values do not qualify a changed source commit.
4. Complete the protected TestPyPI preflight without upload. Obtain separate owner authorization for TestPyPI and then, after verification and protected review, for official PyPI/GitHub. Do not bypass signing, CI or Smart App Control policies.

**The owner approved only the metadata reference revision. No Git push, package publication, security bypass or publication sign-off has been performed by this reconciliation.**
