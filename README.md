# Backbone Rigid Invariant

## References

<!-- docs:references-start -->

1. Olga Anosova, Alexey Gorelov, William Jeffcott, Ziqiu Jiang, and Vitaliy Kurlin.
   *A Complete and Bi-Continuous Invariant of Protein Backbones under Rigid Motion.*
   MATCH Communications in Mathematical and in Computer Chemistry, 94(1):97–134, 2025.
   DOI: [10.46793/match.94-1.097A](https://doi.org/10.46793/match.94-1.097A)
2. Alexander Wlodawer, Zbigniew Dauter, Piotr Rubach, Wladek Minor, Mariusz Jaskolski,
   William Jeffcott, Ziqiu Jiang, Olga Anosova, and Vitaliy Kurlin.
   *Duplicate entries in the Protein Data Bank: how to detect and handle them.*
   Acta Crystallographica Section D: Structural Biology, 81(4):170–180, 2025.
   DOI: [10.1107/S2059798325001883](https://doi.org/10.1107/S2059798325001883)

<!-- docs:references-end -->

## Introduction

<!-- docs:intro-start -->

**Backbone Rigid Invariant (BRI)** is a Python package for describing the 3D shape
of a protein backbone with numbers that **do not depend on how the protein is
oriented in space**. Because the descriptors are rotation- and translation-invariant,
two structures can be compared directly — no superposition required.

This package enables:

1. **Cleaning** a PDB/mmCIF dataset (from [RCSB](https://www.rcsb.org/)) with a defined
   set of rules to obtain qualified protein chains.
2. **Computing** Backbone Rigid Invariants (BRI, coordinate-based) and Length Angle
   Invariants (LAI, bond lengths / bond angles / torsion angles) for a given chain.
3. **Comparing** chains quickly — computing distances between invariants to find
   near-duplicate protein structures.

**ProtNRD** — the [Protein Neighbouring Residue Dashboard](https://github.com/moracore/ProtNRD/tree/main) —
is a companion open-source web tool from the same research group. It offers an interactive 3D
Ramachandran-style visualisation for exploring how neighbouring residues influence backbone
geometry, over high-quality experimental structures from the PDB. 

<!-- docs:intro-end -->

## Getting started

### Prerequisites

<!-- docs:requirements-start -->

Python **3.10 to 3.14**. pip installs the dependencies, choosing the newest
versions that `pyproject.toml` allows for your Python version. For example,
Python 3.10 gets biotite 1.2, and Python 3.12 or newer gets biotite 2.

On **Python 3.14**, pip compiles `biotraj`, a dependency of biotite, from source,
because it has no pre-compiled release for Python 3.14 yet. Install a C compiler
first: gcc on Linux, the Xcode Command Line Tools on macOS, or the Microsoft C++
Build Tools on Windows.

Python 3.15 is not supported yet.

<!-- docs:requirements-end -->

### Installation

<!-- docs:install-start -->

Install from PyPI:

```shell
pip install backbone-rigid-invariant
```

Install from a built distribution in this repository:

```shell
pip install backbone_rigid_invariant-<version>.tar.gz
# or
pip install backbone_rigid_invariant-<version>-py3-none-any.whl
```

Then import the package with `import bri`.

<!-- docs:install-end -->

### A quick example

<!-- docs:example-start -->

Load a structure, compute its invariants, and visualise them:

```python
from bri import ProteinEntry, ProteinChain

# Load an entry by PDB ID (fetched from RCSB) or from a local file path / URL.
entry = ProteinEntry.from_cif("1hho")

# Compute the Backbone Rigid Invariant for every chain in the entry.
invariants = entry.get_entry_invariant()

# Or work with a single chain directly.
chain = ProteinChain.from_cif("1hho", model_id=1, chain_id="A")
bri = chain.get_invariant()  # -> pandas.DataFrame, one row per residue
lai = chain.get_invariant(invariant_type="lai")  # bond lengths, bond and torsion angles
both = chain.get_invariant(invariant_type="all")  # the BRI and the LAI columns
```

Waters and ligands are skipped unless you ask for them. With bond detection on,
the bonds that the mmCIF file declares between residues (`struct_conn`), such as
glycosylation, disulfides and metal coordination, are kept as well:

```python
entry = ProteinEntry.from_cif(
    "1hho", detect_bonds_flag=True, include_non_polymers=True
)
entry.non_polymers  # ligands (PO4, hemes, O2) and the waters of each chain
entry.links  # here the bonds of the heme irons to histidine and O2 ("METALC")
```

<!-- docs:example-end -->

For a complete, step-by-step introduction, see the tutorial notebooks in [`examples/`](https://github.com/AAAAAkki/Backbone_invariant-public_release/tree/main/examples).

### From the command line

<!-- docs:cli-start -->

The package installs a `bri` command. For example, clean all current PDB
entries, compute the invariants of the clean chains, and search them for
near-duplicates:

```shell
bri clean     pdb                         -o results/
bri inv       results/chains_cleaned.csv  results/bri.csv
bri duplicate results/chains_cleaned.csv  -o results/duplicates/
```

Here `pdb` stands for all current PDB entries, a list that ships with bri
(`bri fetch pdb` refreshes it; `bri fetch csm` builds the list of computed
models that RCSB holds, used as `csm`). Entries can also be listed in a file:
PDB IDs, IDs of computed models from RCSB (`AF_AFP98088F1`) or AlphaFold DB
(`AF-D3ZLC3-F1`), file paths or URLs. `bri inv` also takes a single
structure file or a folder of them, and writes one file or one CSV per chain.
`bri compare`, `bri proj` and `bri plot` compare chains by distance matrices,
statistical projections and overlay plots. They take the same inputs, or, with
`--invariants`, the invariant tables that `bri inv` writes:

```shell
bri compare structures/ output/
bri inv     structures/ output/ --invariant-type all
bri plot    output/     output/ --invariants -s 1hho-1-A
```

<!-- docs:cli-end -->

Run `bri --help` to list all commands. They are documented in the
[usage guide](https://backbone-rigid-invariant.readthedocs.io).

## Running the tests

From a clone of this repository:

```shell
pip install -e . pytest
python -m pytest -m "not network" tests/
```

Tests marked `network` download structures from RCSB; leave out
`-m "not network"` to run them too. GitHub Actions runs the offline tests on
every push and pull request: on Python 3.10 with both the oldest and the newest
dependency versions that `pyproject.toml` allows, and on Python 3.14 with the
newest.

## Documentation

Full API documentation is hosted at <https://backbone-rigid-invariant.readthedocs.io>.


## Citation

<!-- docs:citation-start -->

If you use this package in your research, please cite:

> Olga Anosova, Alexey Gorelov, William Jeffcott, Ziqiu Jiang, and Vitaliy Kurlin.
> *A Complete and Bi-Continuous Invariant of Protein Backbones under Rigid Motion.*
> MATCH Communications in Mathematical and in Computer Chemistry, 94(1):97–134, 2025.
> DOI: [10.46793/match.94-1.097A](https://doi.org/10.46793/match.94-1.097A)

BibTeX:

```bibtex
@article{anosova2025complete,
  title   = {A Complete and Bi-Continuous Invariant of Protein Backbones under Rigid Motion},
  author  = {Anosova, Olga and Gorelov, Alexey and Jeffcott, William and Jiang, Ziqiu and Kurlin, Vitaliy},
  journal = {MATCH Communications in Mathematical and in Computer Chemistry},
  volume  = {94},
  number  = {1},
  pages   = {97--134},
  year    = {2025},
  doi     = {10.46793/match.94-1.097A}
}
```

<!-- docs:citation-end -->
