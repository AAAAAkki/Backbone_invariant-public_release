# Release notes

## 1.4.0

Version 1.4.0 reworks the command line and the workflow functions, turns
`bri.structure` into a package with its own copy of the Chemical Component
Dictionary (CCD), adds the lists of all PDB entries and computed structure
models, and measures aromatic rings in the clash filter. Several changes break
scripts written for 1.3; they come first.

### Breaking changes

**Command line**

- `bri bri` and `bri pipe` are removed. `bri inv INPUT_DATA OUTPUT` computes
  the invariants of entries or chains, from any input that the other commands
  take, and writes one `.csv` or `.parquet` file, or a directory with one CSV
  per chain (`<pdb_id>-<model_id>-<chain_id>.csv`). Its `--invariant-type`
  defaults to `bri`; in 1.3, `inv` wrote the BRI and the LAI of each file to
  one `<name>_inv.csv` per file.
- `compare`, `proj` and `plot` take entries or chains, as `inv` does, and
  compute the invariants they need. Give `--invariants` to read the invariant
  tables of an earlier `bri inv`, as they did in 1.3.
- Every command uses half of the CPU cores by default; `clean`, `bri` and
  `duplicate` used all of them.
- `duplicate` writes its summaries into the `-o` directory when one is given,
  and its second summary is named `L_inf_lt001_eq_seq_<date>.csv`.
- `plot` draws the first polypeptide chain of the first model of the reference
  by default, instead of chain `A`; `--ref-model` and `--ref-chain` choose
  another.

**Python**

- `bri.structure` is a package. Every name that could be imported from it
  still can, except `RESIDUE_BONDS`, removed with `aa-variants-v1.cif`.
  The download settings `REMOTE_TIMEOUT`, `REMOTE_RETRIES` and
  `REMOTE_RETRY_DELAY` are set on `bri.structure.remote`; their copies in
  `bri.structure` are for reading only.
- `bri.base.base_util` is removed. Its names are in `bri.structure.util`:
  `COLUMN_MAP` and `PDB_ANNOT_MAP`, and, renamed, `ONE_LETTER_CODES` (was
  `amino_acid_short`), `STANDARD_AMINO_ACIDS` (was `basic_amino_acid_20`) and
  `STANDARD_ONE_LETTER_CODES` (was `basic_amino_acid_20_s`). `CIF_SOURCE`,
  `SOURCE_MAP` and `block2frame` are removed.
- In `bri.workflow`, `get_data` is now `read_invariants`, and `save_invariants`
  replaces `compute_and_save_invariant` and `compute_dir_invariants`:
  `compute_dir_invariants(folder, output)` becomes
  `save_invariants(list_structure_files(folder), output, "all")`.
- `bri.invariant.invariant_ext` is removed: `get_invariant` with
  `angle=True`, like the invariant types `"lai"` and `"all"`, computes the bond
  and torsion angles from the coordinates.
- `dot_product` and `cross_product` are removed from `bri.base.math_base`; use
  `numpy.dot` and `numpy.cross`.
- `group_invariant_compare(x, y)` names the columns ending in `1` after `x`
  and those ending in `2` after `y`; they were mixed up. An unknown `metric`
  raises `ValueError`.
- A chain whose N, CA or C atoms have alternate locations raises `ValueError`;
  `get_entry_invariant` raises for the whole entry. Alternate locations of
  side-chain atoms are fine. `inv` and `duplicate` list such chains as
  failures.
- `clean` and `field_check` raise loading errors, listed in
  `failed_entries.csv`, instead of reporting the entry as "Non-protein".

**Results**

- The LAI is computed from the coordinates: lengths change by at most
  0.001 Å, and angles by less than 0.1°. The BRI is unchanged.
- The `chain_length` of a chain with a break counts the rows of the whole
  chain; it was counted per segment.
- Distance matrices and projections have a row per chain,
  `<pdb_id>-<model_id>-<chain_id>`, instead of one per `pdb_id`.
- The bonds inside residues come from bri's copy of the CCD, so modified
  residues such as MSE, SEP and TPO are bonded. Clash results change for the
  entries that have them.
- Stage 3 of the clash filter measures the diameters of aromatic six-membered
  rings (in PHE, TYR, TRP and modified residues such as PTR) against
  `RING_DIAMETER_MIN` = 2.7 Å instead of van der Waals radii, so normal rings
  no longer count as clashes; 1HHO has 446 violations instead of 518. Their
  rows have `clash_type="ring_diameter"`.
- `chains_cleaned.csv` and `chains_filtered.csv` have a `source` column: the
  entry as given in the input.

### New

- `bri fetch ccd`, `bri fetch pdb` and `bri fetch csm` build bri's copy of the
  CCD and the lists of all PDB entries and of all the computed structure
  models that RCSB holds. The CCD and the PDB list ship with bri; the
  environment variable `BRI_CCD`, or `bri.structure.ccd.set_ccd_path`, selects
  another CCD.
- The commands take `pdb` and `csm` as inputs, and `.txt` lists can have `#`
  comments.
- Structures load by AlphaFold DB IDs (`AF-D3ZLC3-F1`,
  `AF-D3ZLC3-F1-model_v6`). `ProteinEntry.load` reads any ID, a path or a
  URL.
- The invariant type `"all"`: the BRI and the LAI together.
- Every command that reads structures takes `--start` and `--max-samples`,
  which split a long input into shards, `-n` (`-n 1` runs in one process) and
  `--process`. It lists what fails in `failed_entries.csv`, and then exits
  with status 1.
- Parquet output, with `pip install "backbone-rigid-invariant[parquet]"`.
- Functions for scripts in `bri.workflow`: `iter_invariants`,
  `compute_invariants`, `save_invariants`, `read_invariants`,
  `InvariantWriter`, `find_duplicates`, `iter_duplicates`, `chain_labels`,
  `resolve_reference`, `list_structure_files`, `map_in_order` and
  `failures_path`.
- `bri.structure.util`, helpers for the formats of structures, and
  `bri.structure.ccd.aromatic_bonds`.
- `get_angle` and `get_dihedral_angle` in `bri.base.math_base` also take
  arrays of vectors as rows, for many angles in one call, and the new
  `local_frames` and `in_frames` give the local frames that the BRI uses.
- This documentation: a new layout, tutorials that run at every build, the
  command reference, and a page for every function and class.

### Fixes

- `inv` computed across chain breaks; a break now starts a new frame.
- A file that cannot be read no longer stops a run: it is listed in
  `failed_entries.csv`.
- `compare` crashed on an empty CSV file, and distance matrices or
  projections in the same directory were read as invariant tables.
- `plot -s` failed on file names with dashes.
- `duplicate -o` raised `KeyError`, and an empty input crashed `duplicate`.
- Importing bri configured the root logger.
- A missing PDB-format file raised a plain `OSError` with biotite 2.

### Performance

- The BRI and the LAI of a chain of 1,400 residues take 0.04 s each; they took
  0.32 s and 9.2 s.
- bri no longer loads biotite's CCD: about 280 MB less memory per process.
