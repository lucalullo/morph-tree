# Contributing

Preserve compatibility with saved models and public Python APIs. Changes to
diagnostic evolution need tests for the behavior they affect. For native code,
cover ordering, NaN and signed-zero behavior, buffer safety, and error handling.

Validate the source with `tools/check_repository.py`. Build with
`tools/build_artifacts.py`, install the wheel and source distribution in
separate virtual environments, and run `tools/check_installed.py` in each.
The release smoke tests run without fitting learners. Update the source
inventory after reviewing the source changes.

Include reproducible inputs, evaluation criteria, and resource limits with new
benchmarks. Keep internal operating instructions, private research artifacts,
and unpublished data outside the repository and release artifacts. Publication
requires maintainer approval.
