# CALM: Canonicalized Affine-invariant Lattice Matching for Interface Modeling

CALM is a Python package for modeling coherent solid–solid interfaces.
It matches surface lattices from crystal structures and chosen terminations,
then builds a periodic bicrystal with two contacts. Use CALM to compare
candidate geometries, refine and relax a selected interface, or evaluate
adhesion and interfacial excess energy with a compatible ASE calculator.

**[Documentation](https://software.llnl.gov/calm/)** ·
[Getting started](sphinx-manual/source/first-interface.rst) ·
[User guide](sphinx-manual/source/index.rst) ·
[Theory](sphinx-manual/source/overview.rst) ·
[Python API](sphinx-manual/source/api.rst) · [Examples](examples/README.md)

## Installation

CALM is available on [PyPI as `calm-interface`](https://pypi.org/project/calm-interface/).
Use Python 3.11 or 3.12 on macOS arm64 or Linux x86-64. The Python import
and command-line entry point are both `calm`.

**pip.** Create a fresh virtual environment, then install CALM:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install calm-interface
```

**uv.** In an existing Python 3.11–3.12 project:

```sh
uv add calm-interface
```

**Conda.** Conda can manage the Python environment while pip installs CALM:

```sh
conda create -n calm -c conda-forge python=3.12 pip
conda activate calm
python -m pip install calm-interface
```

A public conda-forge CALM package is not yet available.
Do not use `pip install calm`; that name belongs to an unrelated package.
For an existing CALM 2.0.0 or earlier installation, create a new environment
rather than replacing distributions with overlapping Python files.

### Optional calculator providers

The standard installation includes ASE and supports geometry, projects,
tables and plots without installing an MLIP. Install only the provider you
need; separate environments are recommended for MLIP frameworks.

| Provider | pip installation in a compatible environment |
| --- | --- |
| ASE (EMT, LJ, Morse) | Included |
| CHGNet | `python -m pip install 'calm-interface[chgnet]'` |
| GRACE | `python -m pip install 'calm-interface[grace]'` |
| MACE | `python -m pip install 'calm-interface[mace]'` |
| LAMMPS | Install LAMMPS separately with the required potential files and ASE adapter. |

The extras install provider Python dependencies, not a guarantee of model,
device, runtime, or scientific compatibility. See the
[installation guide](sphinx-manual/source/install.rst),
[calculator support](sphinx-manual/source/calculators.rst), and
[ML potential workers](sphinx-manual/source/workers.rst)
for environment setup, separate workers and validation.

Other machine-learned potentials (MACE, CHGNet, SevenNet, NequIP and Allegro,
GRACE, UMA, MatterSim, Orb, MatGL, PET and Nequix) can run as workers:
separate Python processes, each in the Conda environment of its own model
family, so their dependencies stay out of the CALM environment.
`calm.Potential.isolated` starts one. The workers page lists the families,
the platforms each runs on (macOS arm64, Linux x86-64, AMD GPUs) and the
recipes in [`environments/workers`](environments/workers).

Check the package in your active environment:

```sh
python -c "import calm; print(calm.__version__)"
python -m pip check
calm --help
```

### Install from source

From a GitHub checkout, with Python 3.11 or 3.12 in a fresh environment:

```sh
python -m pip install .
```

Use `python -m pip install -e .` for editable development. See the
[installation guide](sphinx-manual/source/install.rst) for a local wheel,
Conda source recipes, and provider-specific examples.

## Try a Cu/Ni interface

**In memory.** Lesson 03 runs on its own. It builds a Cu(100)/Ni(110)
interface and exports its POSCAR and site-mapping companion. The full
[in-memory lesson sequence](examples/in_memory/README.md)
explain how signed supercell maps identify the chosen match and how to
compare orientation pairs under an atom budget.

```sh
(cd examples/in_memory && python 03_build_and_export.py)
```

**With a project.** Prepare Cu and Ni using ASE EMT, save the searches and
reopen the study to freeze a specific match. The
[project lessons](examples/with_project/README.md) continue through strain
partitioning, registry, relaxation and compatible energy references.
Snapshot projects are optional. See
[optional snapshot workflows](sphinx-manual/source/projects.rst).

```sh
(cd examples/with_project && python 01_start_study.py && python 02_reopen_and_select.py)
```

Run each route from the checkout root with a fresh outputs directory.
Geometric rankings describe the match. Energy comparisons use explicit
reference states for the same calculator and interface.

## CALM Console

[`calm-gui`](calm-gui/README.md) is a web page for running CALM without
writing Python, served from a workstation or an HPC login node. You load two
crystals, choose a potential, build and relax an interface, and get its work
of separation. Work is saved as you go. The server uses only the Python
standard library and listens on localhost behind an access token. Its README
is its documentation; the console is not part of the Sphinx manual.

## Release status and compatibility

This checkout contains CALM 2.0. For published versions and release
artifacts, see the [GitHub releases](https://github.com/llnl/calm/releases)
and [version tags](https://github.com/llnl/calm/tags).
CALM 2.0 pins `spglib==2.8.0`. Keep 1.0 studies in their original environment
and follow the [migration notes](sphinx-manual/source/migration.rst) to
rebuild from retained inputs in a new project. Legacy databases are preserved
by refusing incompatible opens.

## Development and support

From the repository root, use Python 3.12 for the development and
documentation checks. Follow the [Sphinx manual build instructions](sphinx-manual/README.md)
for LaTeX and `dvisvgm`. Start with fresh documentation output directories.

```bash
python -m pip install -e ".[dev]"
python -m pip install -r engineering/ci/requirements-sphinx-py312.txt
git diff --check
python -m ruff check .
python -m pytest -q
python -m sphinx -j 1 -n -W --keep-going -b html -d build/doctrees sphinx-manual/source build/sphinx
python engineering/documentation/add_sphinx_redirects.py build/sphinx
python engineering/documentation/check_sphinx_links.py build/sphinx
MPLBACKEND=Agg python engineering/documentation/check_sphinx_examples.py
python -m build
```

Report concrete defects through the project [issue tracker](https://github.com/llnl/calm/issues).

## Contributing

Contributing to CALM is straightforward. Fork the repository, make your updates, and submit a [pull request](https://github.com/llnl/calm/pulls).

Each pull request must meet these requirements.

1. Target the `main` branch.
2. Pass CALM's unit tests, documentation tests, and package build tests.
3. Be PEP 8 compliant.

## License

CALM is distributed under the terms of the [MIT License](LICENSE). See [MIT License](LICENSE) and [NOTICE](NOTICE) for details.

All new contributions must be made under the MIT license.

SPDX-License-Identifier: MIT

LLNL-CODE-2024998
