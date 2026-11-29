> **2.2.0 preparation:** the assembled source is under final qualification. Historical 2.1.0 results below apply to their original artifacts and environments. See [current qualification](QUALIFICATION.md).

# Installation

## Standard installation

```bash
pip install morphtree
```

This selects the latest compatible release available on PyPI. After the owner
publishes 2.2.0, use `python -m pip install morphtree==2.2.0` to select that
version explicitly. For private review, use the approved local artifact below.

The 2.2.0 target matrix covers CPython 3.12, 3.13 and 3.14 on x86-64 Windows
and Linux. The pre-editorial wheel and rebuilt sdist passed the six hosted
profiles; final reviewed distribution hashes remain pending. Unsigned native
code may be refused by Windows application-control policy; use an authorized
environment. No bypass or security-policy change is required.
Installing a prebuilt wheel requires no compiler. Core dependencies include
Optuna 5.0.0 and NumPy. Examples that load scikit-learn datasets require the optional scikit-learn package.

An isolated environment is recommended:

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install morphtree
& .\.venv\Scripts\python.exe -m pip check
& .\.venv\Scripts\python.exe -I -c "import morphtree; print(morphtree.__version__)"
```

Linux:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install morphtree
.venv/bin/python -m pip check
.venv/bin/python -I -c 'import morphtree; print(morphtree.__version__)'
```

Use the selected environment interpreter for every subsequent command. Install
optional example dependencies with `python -m pip install scikit-learn pandas`.
See [the API](API.md) for fit, NumPy predictions, persistence and exports.

## Install a reviewed local artifact

For an offline review, use the reviewed wheel and a local directory containing
the compatible dependency wheels. Run these commands with the interpreter
from the fresh environment:

```text
python -m pip install --no-index --find-links /absolute/path/to/dependency-wheels /absolute/path/to/morphtree-2.2.0-<compatible-tags>.whl
python -m pip check
python -I -c "import morphtree; print(morphtree.__version__, morphtree.__file__)"
```

Replace both paths and the filename with the reviewed delivery paths. Check
the wheel SHA-256 against the delivery manifest before installation. Verify
that `morphtree.__file__` is inside the selected environment. The Windows
native wheel target is `win_amd64`. For Linux, use the tags on the actual
audited wheel. Progress on final 2.2.0 artifacts is recorded in
[the release checklist](../release/RELEASE_CHECKLIST.md).

## Build from source and develop

Installing from a source distribution or source checkout requires an existing
C toolchain: MSVC x64 plus Windows SDK on Windows, or a C11 compiler, linker and
libc development headers on Linux (for example Ubuntu build-essential).
Build scripts discover tools but never install them. Windows uses the static
CRT. These development requirements do not apply to compatible prebuilt wheels.

```text
python -m pip install build==1.3.0 hatchling==1.27.0
python -I -B tools/check_repository.py
python -I -B tools/build_artifacts.py
```

Builds use a separate source copy and write wheel and sdist to `dist/`. Install
each artifact in its own clean environment. The sdist contains the exact reviewed source inventory, including the historical
native manifest but no compiled library. The wheel build hook compiles the C
sources for the target and refreshes its own native identity. After installation, use that interpreter to execute
`python -I -B tools/check_installed.py` from the source checkout. The checker
copies tests to a separate directory, prohibits learner/tree fits and repeats
the suite; it is a software check, not a new training benchmark.

## Linux wheel audit and runtime qualification

The historical 2.1.0 Linux wheel was audited with auditwheel 6.8.2. Its C library uses
only GLIBC_2.2.5 versioned symbols from libc and requires no additional shared
libraries. Repair adds compatible manylinux tags, including manylinux2014 and
manylinux_2_17, while checking that code and ELF payloads remain identical.
This ABI/symbol/ISA audit does not establish whole-pipeline execution on every
older glibc distribution. Historical runtime qualification covered Windows x64 and
Ubuntu 24.04 WSL2 x86-64/glibc 2.39 with CPython 3.12–3.14. The 2.2.0 results
are listed in [qualification](QUALIFICATION.md). Python 3.15, macOS and other
architectures fall outside the declared matrix.

Linux builders can install development-only auditwheel==6.8.2,
pyelftools==0.33, packaging==26.3 and patchelf==0.19.1.0 in an isolated build
environment, then run:

```text
python -I -B tools/build_artifacts.py --manylinux
```

Raw wheels and audit logs are retained in the owned build copy. Repair is
rejected if any package or library payload changes. Final hosted CI and
package-index installation are maintainer release checks, separate from
local builds and historical runtime qualification.
