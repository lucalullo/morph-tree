# Installing MorphTree 2.3.0

Use Python 3.12-3.15 in a virtual environment. For a specific release,
pin the version in the install command.

```bash
python -m pip install morphtree==2.3.0
python -m pip check
python -c "import morphtree; print(morphtree.__version__, morphtree.__file__)"
```

## Windows PowerShell

```powershell
py -3.12 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install morphtree==2.3.0
& .\.venv\Scripts\python.exe -m pip check
```

## Linux

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install morphtree==2.3.0
.venv/bin/python -m pip check
```

Use the interpreter in that environment for subsequent commands.
Windows x64 and Linux x86-64 wheels include the native backend.
If application control blocks a library, use a compatible environment
approved for the native dependencies. Keep system protections enabled.

## Examples and notebooks

Install the optional packages in the environment used by your notebook kernel.

```bash
python -m pip install scikit-learn pandas matplotlib
```

The [inspection notebook](../examples/scalable_notebook.ipynb) uses a built-in
dataset. The [CSV notebook](../examples/minimal.ipynb) uses your own files.
Reports work without Matplotlib. Charts require it.

## Building from source

A source installation requires MSVC x64 and the Windows SDK on Windows,
or a C11 compiler, linker and libc development headers on Linux.
The build hook compiles the histogram and traversal kernels. A compatible
wheel installation requires no local compiler.

For a build from a clean repository checkout, use a separate environment.

```bash
python -m pip install build==1.3.0 hatchling==1.27.0
python -IB tools/check_repository.py
python -IB tools/build_artifacts.py
python -IB tools/check_distribution.py dist
```

The build produces a wheel and source distribution in an empty `dist/`
directory. For an audited Linux wheel, install the additional tools pinned
in the [build workflow](../.github/workflows/test.yml) and use
`tools/build_artifacts.py --manylinux` in place of the ordinary build command.

Install each artifact in its own clean environment **outside** the checkout.
Include pandas and scikit-learn for the tests. Use the versions pinned for
your platform in the [build workflow](../.github/workflows/test.yml).
For the Windows Python 3.12 reference check, use CPython 3.12.10 and
NumPy 2.5.4.

From the checkout, run `python -IB tools/check_installed.py --platform-coverage`
with that environment's interpreter. The checker imports the installed
package and runs the suite twice without fitting models.

[API](API.md) | [Dependencies](../DEPENDENCIES.md) | [Qualification](QUALIFICATION.md)
