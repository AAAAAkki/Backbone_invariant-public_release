Command Line Tools
==================

This package provides convenient functions to streamline common workflows for
cleaning protein chains, computing Backbone Rigid Invariants, and searching for
near-duplicates in groups.

This section introduces the available command line tools and demonstrates how
they can be used directly from the terminal.

Overview
--------

The tools are designed to:

* Clean protein chain data from structure files
* Compute Backbone Rigid Invariants (BRIs) in a reproducible manner
* Compare chains through distance matrices, statistical projections and
  overlay plots
* Search for near-duplicate structures within or across datasets

All tools are exposed as subcommands of the ``bri`` command, making them
easy to integrate into shell scripts and larger workflows.

.. caution::

   The commands that run in parallel use half of the available CPU cores by
   default. Set the number of worker processes with ``-n`` / ``--n-process``
   after evaluating the available resources; ``-n 1`` runs everything in a
   single process.

General Command-Line Usage
--------------------------

After installing the package, the main entry point is the ``bri`` command::

    bri <command> [OPTIONS]

The same functionality is also available through the module form::

    python -m bri <command> [OPTIONS]

Where:

* ``<command>`` specifies the workflow to execute
* ``[OPTIONS]`` control input paths, output locations, and algorithm-specific
  parameters

You can list all available commands with::

    bri --help

and inspect any single command with::

    bri <command> --help

The :doc:`command reference <cli_reference>` shows the same help for every
command.

The commands fall into three groups:

* **Commands on structures** (``clean``, ``inv``, ``duplicate``) read
  structures: lists of entries or chains, single files or directories of
  structure files. They dispatch work across worker processes.
* **Comparison commands** (``compare``, ``proj``, ``plot``) take the same
  inputs and compute the invariants they compare, or, given ``--invariants``,
  read the invariant tables that ``inv`` writes.
* ``fetch`` builds the reference data that the other commands use.

Inputs
------

The first argument, ``INPUT_DATA``, of every command but ``fetch`` names the
entries to process.

Entries and records
^^^^^^^^^^^^^^^^^^^

An entry is a structure, given as:

* a file path or a URL. Files ending in ``.pdb`` or ``.ent`` are read as
  PDB-format files; other files and URLs as mmCIF or BinaryCIF;
* a PDB ID (``1hho``, ``pdb_00001hho``), downloaded from RCSB;
* an RCSB ID of a computed structure model (``AF_AFP98088F1``,
  ``MA_MAT3VR3931``), downloaded from models.rcsb.org;
* an AlphaFold DB ID, downloaded from AlphaFold DB: ``AF-D3ZLC3-F1`` for the
  latest model, or ``AF-D3ZLC3-F1-model_v6`` for that model version (AlphaFold
  DB keeps only the latest one).

A record is an entry with fields: an object in a ``.json`` list, or a row of a
``.csv`` file. Its entry is the ``source`` field, else ``pdb_id``, else
``entry_id``. ``model_id`` and ``chain_id`` select a chain of it, and
``start_residue`` with ``chain_length`` the residues from ``start_residue`` on;
a record without them stands for all polypeptide chains of all models of its
entry. These are columns of the ``chains_cleaned.csv`` that ``clean`` writes,
so that table can be the input of the other commands; ``clean`` itself uses
only the entry of each record.

Forms of ``INPUT_DATA``
^^^^^^^^^^^^^^^^^^^^^^^

A file that lists entries or records:

* ``.txt``: entries separated by commas or line breaks; lines starting with
  ``#`` are comments.
* ``.json``: a list of entries or of records, or an RCSB search result, whose
  ``result_set`` identifiers are the entries.
* ``.csv``: one record per row. A file without a ``source``, ``pdb_id`` or
  ``entry_id`` column is read as a list of entries without a header.
  Identifiers are read as text, so ``1E10`` or chain ``NA`` keep their values.

Structures:

* a structure file (``.pdb``, ``.ent``, ``.cif``, ``.bcif``); or
* a directory of those structure files.

An entry list that ``bri fetch`` builds (see
`Entry lists: fetch pdb and fetch csm`_):

* ``pdb``: all current PDB entries. The list ships with bri.
* ``csm``: all the computed structure models that RCSB holds. Build the list
  once with ``bri fetch csm``.

A file named ``pdb`` or ``csm`` in the working directory is read instead of
the list.

With ``--invariants``, the comparison commands read invariant tables instead;
see `Comparing chains`_.

Shared options
--------------

``clean``, ``inv``, ``duplicate`` and the comparison commands take these
options:

* ``--start`` and ``--max-samples``: the index of the first entry (0-based) and
  the number of entries to process. Together they split a long list into
  shards, for example on a cluster, each shard writing its own output.
* ``-n`` / ``--n-process``: the number of worker processes; half of the CPU
  cores by default.
* ``--process`` / ``--no-process``: whether to show a progress bar. Disabled
  by default.

Failures
--------

The entries (and, for all commands but ``clean``, the chains) that cannot be
loaded or computed are listed in ``failed_entries.csv`` next to the outputs,
with the columns ``source``, ``model_id``, ``chain_id`` and ``error``; for
``inv`` writing to a file ``<name>.csv`` or ``<name>.parquet``, the list is
``<name>_failed_entries.csv``. The other entries are still processed, and the
command exits with status 1 when any entry failed. The comparison commands
write no list when they read invariant tables (``--invariants``).

A chain in which an N, CA or C atom has alternate locations is refused with
an error naming the residues; alternate locations of side-chain atoms are
fine. ``clean`` removes such residues, so the chains it keeps can always be
computed.

Cleaning protein chains: ``clean``
----------------------------------

This command applies standard cleaning steps, including selection of chains and
removal of chains broken by missing atoms and residues, and atom clashes.

Example
^^^^^^^
::

    bri clean pdb -o results/

Options
^^^^^^^

* The first argument (``INPUT_DATA``): entries, see `Inputs`_.
* ``-o`` / ``--output``: Directory to save cleaned protein chains, created if
  needed. Default is the current directory.
* ``--start``, ``--max-samples``, ``-n``, ``--process``: see `Shared options`_.

.. note::

   The cleaned-chains output ``chains_cleaned.csv`` contains one row per chain with
   the following columns:

   * pdb_id: entry name of the structure file
   * entity_id: labelled entity id of the chain
   * model_id: model id (``pdbx_PDB_model_num``) of the chain
   * chain_id: chain id (``label_asym_id``)
   * start_residue: first residue number (``label_seq_id``) of the cleaned chain
   * chain_length: length of the cleaned chain
   * auth_chain_id: author-assigned chain id (``auth_asym_id``)
   * auth_seq_id_start: first author-assigned residue number (``auth_seq_id``)
   * auth_seq_id_end: last author-assigned residue number (``auth_seq_id``)
   * seq: amino acid sequence of the cleaned chain
   * source: the entry as given in the input (an ID, path or URL), so that
     ``inv`` and ``duplicate`` load the same structure

   Entity information is not always present in protein structures (especially
   computed structures); those fields may be blank in such cases.

Outputs
^^^^^^^

* ``chains_cleaned.csv``: cleaned protein chains, written to the specified output
  directory.
* ``chains_filtered.csv``: chains removed during cleaning, written to the same
  directory, with the reason in the ``type`` column (``Non-protein`` for an
  entry without a polypeptide chain).
* ``failed_entries.csv``: entries that could not be loaded, e.g. a missing
  file or a failed download.

Computing invariants: ``inv``
-----------------------------

This command computes Backbone Rigid Invariants (BRIs) and Length Angle
Invariants (LAIs) of entries, of the chains listed in a cleaned-chain table,
or of a directory of structure files.

Examples
^^^^^^^^
::

    bri inv results/chains_cleaned.csv results/bri.parquet
    bri inv pdbs/ output/ --invariant-type all
    bri inv 1hho.cif 1hho/

Options
^^^^^^^

* The first argument (``INPUT_DATA``): entries or records, see `Inputs`_.
  Each structure is loaded once, however many of its chains are listed.
* The second argument (``OUTPUT``): a ``.csv`` or ``.parquet`` file collecting
  all invariants, or a directory, created if needed, with one CSV per chain
  named ``<pdb_id>-<model_id>-<chain_id>.csv`` (a chain that repeats, such as
  a second slice of a chain, gets the ``pdb_id`` ``<pdb_id>_2``, ``_3``, ...).
  Parquet output needs pyarrow:
  ``pip install "backbone-rigid-invariant[parquet]"``.
* ``--invariant-type``: ``bri`` (the 12 coordinate-based BRI columns, the
  default), ``lai`` (the 9 Length Angle Invariant columns, bond lengths, bond
  angles and torsion angles, instead of the BRI columns) or ``all`` (both).
  The LAI is computed from the coordinates of the backbone atoms.
* ``--start``, ``--max-samples``, ``-n``, ``--process``: see `Shared options`_.

Outputs
^^^^^^^

* One table, or one table per chain, with the columns ``pdb_id``, ``source``
  (only when the entries are paths or URLs), ``model_id``, ``chain_id``,
  ``residue_id``, ``residue_label``, ``chain_length`` and the invariant columns.
  Invariants are written as they are computed, so memory use does not grow
  with the input. For many chains, prefer one Parquet file to a directory of
  per-chain files.
* ``failed_entries.csv``, or ``<name>_failed_entries.csv`` next to an output
  file: see `Failures`_.

Searching for near-duplicates: ``duplicate``
--------------------------------------------

This command searches for near-duplicate protein structures based on their
BRIs. It computes the BRI of every chain once, then compares all chains of the
same length by their L-infinity BRI distance and by sequence, one chain length
at a time.

Example
^^^^^^^
::

    bri duplicate results/chains_cleaned.csv -o results/duplicates

Options
^^^^^^^

* The first argument (``INPUT_DATA``): entries or records (see `Inputs`_),
  typically the ``chains_cleaned.csv`` that ``clean`` writes.
* ``-o`` / ``--output``: a directory, created if needed, for the two summary
  tables, the full table of every chain length (``BRI_L_inf_<length>.csv``)
  and ``failed_entries.csv``. Without it, the summary tables and
  ``failed_entries.csv`` go to the current directory, and the full tables are
  not written. The summary tables are:

  1. ``L_inf_lt1_<date>.csv``: all pairs of structures with L-infinity distances
     less than 1.0 Ångström.
  2. ``L_inf_lt001_eq_seq_<date>.csv``: all pairs of structures with the same amino
     acid sequences and L-infinity distances less than 0.01 Ångström.

  ``<date>`` is the day of the run as ``ddmmyy``.
* ``--start``, ``--max-samples``, ``-n``, ``--process``: see `Shared options`_.

Outputs
^^^^^^^

* ``.csv`` files listing pairs of structures, with the columns ``distance``,
  ``pdb_id1``, ``model_id1``, ``chain_id1``, ``pdb_id2``, ``model_id2``,
  ``chain_id2``, ``seq_diff`` (the number of residues that differ), ``seq1``,
  ``seq2`` and ``chain_length``. The summary tables are written even when no
  pair is found.

While it runs, the command keeps the invariants on disk, one table per chain
length, in a temporary directory inside the output directory, and deletes it at
the end.

Comparing chains
----------------

The comparison commands compare chains: by distance matrices (``compare``),
statistical projections (``proj``) and overlay plots (``plot``). They take the
entries or chains of `Inputs`_ and compute their invariants first: the BRI for
``compare``, the BRI and the LAI for ``proj`` and ``plot``. The invariants are
not saved; to use them in several steps, compute them once with ``inv`` and
pass ``--invariants``.

With ``--invariants``, ``INPUT_DATA`` holds invariant tables, as ``inv``
writes them: a ``.csv`` or ``.parquet`` file (Parquet needs pyarrow), or a
directory whose CSV files are read when they are invariant tables, with the
columns ``model_id``, ``chain_id``, ``residue_id`` and invariant columns. The
distance matrices, projections and failure lists that the commands write are
skipped, so all steps can use one directory. ``proj`` and ``plot`` use the BRI
and the LAI columns that the tables have, so write the tables with
``inv --invariant-type all`` to get both. ``--start`` and ``--max-samples``
select entries, so they do not apply to tables.

Each chain, including each model of an NMR ensemble, is named
``<pdb_id>-<model_id>-<chain_id>`` in the outputs. When two chains would get
one name, e.g. those of two files named ``1hho.cif`` in different directories,
the later one is renamed with a warning: a computed chain gets the ``pdb_id``
``<pdb_id>_2`` (``1HHO_2-1-A``), and the chains of a table its file name.

These commands hold all invariants in memory; to search many chains for
near-duplicates, use ``duplicate``. Output directories are created when
missing.

Options shared by the comparison commands:

* ``--invariants``: read ``INPUT_DATA`` as invariant tables.
* ``--start``, ``--max-samples``, ``-n``, ``--process``: see `Shared options`_;
  they apply when the invariants are computed.

Building distance matrices: ``compare``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Measures structural distances between all chains of the same length and
compiles them into symmetric distance matrices, using both the Chebyshev
(L-infinity) and RMS metrics::

    bri compare pdbs/   dists/
    bri compare output/ dists/ --invariants

* ``INPUT_DATA``: the entries or chains, or, with ``--invariants``, invariant
  tables.
* ``OUTPUT_DIR``: Directory where the distance matrices will be saved.

Because chains of different lengths cannot be compared by BRI, one matrix pair
per chain length is produced: ``distance_matrix_BRI_chebyshev_len<N>.csv`` and
``distance_matrix_BRI_rms_len<N>.csv``. Each chain is one row and column.

Statistical projections: ``proj``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Computes the mean and standard deviation of the BRI and LAI columns of every
chain and generates 2D scatter plots to visualize their distributions across
the dataset::

    bri proj pdbs/ projs/

* ``INPUT_DATA``: the entries or chains, or, with ``--invariants``, invariant
  tables.
* ``OUTPUT_DIR``: Directory where the statistical CSVs and plots will be saved.

The outputs are named after ``INPUT_DATA``: ``<name>_BRI_proj.csv``,
``<name>_BRI_proj.png`` and the same for the LAI, where ``<name>`` is the name
of the directory, or of the file without its suffix (``pdbs``, ``ids``,
``pdb``). Missing values (NaN at chain boundaries) are preserved on loading;
the statistical summaries simply skip them.

Comparison plots: ``plot``
^^^^^^^^^^^^^^^^^^^^^^^^^^

Creates high-resolution overlay plots comparing the invariant sequences of the
chains, and optionally against a known experimental reference structure drawn
as a red line::

    bri plot pdbs/ plots/ -s 1hho-1-A -ofs 0

* ``INPUT_DATA``: the entries or chains, or, with ``--invariants``, invariant
  tables.
* ``OUTPUT_DIR``: Directory where the comparison PNG plots will be saved.
* ``-s`` / ``--structure``: Reference structure for comparison — a file, URL or
  ID (see `Entries and records`_), optionally ending in ``-<model>-<chain>`` or
  ``-<model>``: ``1hho``, ``1hho-1-A``, ``AF-D3ZLC3-F1-1-A`` or
  ``path/to/model.cif``. An existing file is always used as a whole, even when
  its name contains dashes.
* ``--ref-model`` / ``--ref-chain``: the model and chain of the reference.
  By default, the ones named in ``-s``, else the first polypeptide chain of the
  first model.
* ``-ofs`` / ``--offset``: Residue-ID offset for aligning the reference
  structure. Default ``0``.

Outputs are ``BRI_comparison.png`` and ``LAI_comparison.png``. The more chains
the plots hold, the more transparent their gray lines are drawn.

Reference data: ``fetch``
-------------------------

``bri fetch`` builds the reference data that the other commands use, from
public releases.

The Chemical Component Dictionary: ``fetch ccd``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

bri keeps its own copy of the wwPDB Chemical Component Dictionary (CCD):
every component, released or obsolete, with its type and the bonds between
its atoms. It bonds the atoms of residues and ligands with it, and tells
amino acids and nucleotides from ligands in PDB files. A copy ships with
bri; ``fetch ccd`` builds a new one from wwPDB's ``components.cif.gz``
(about 120 MB, updated weekly), which takes a few minutes::

    bri fetch ccd                    # refresh the CCD that bri uses
    bri fetch ccd ccd_2026-11.npz    # build a file elsewhere
    BRI_CCD=ccd_2026-11.npz bri clean entries.txt -o results/

``OUTPUT`` defaults to the CCD that bri uses: the file named by the
``BRI_CCD`` environment variable, else the copy shipped with bri. Set
``BRI_CCD`` to use another file, e.g. in jobs on a cluster. Components newer
than the CCD get no bonds, so keep the file of an analysis with its results.

Options:

* ``--source``: URL of the CCD, or a local ``.cif`` or ``.cif.gz`` copy of it
  (default: wwPDB's ``components.cif.gz``).
* ``--csv DIR``: instead of building, write the CCD that bri uses as
  ``components.csv`` (a row per component: ``id``, ``name``, ``type``,
  ``one_letter_code``, ``release_status``, ``modified_date``, ``bonds``) and
  ``bonds.csv`` (a row per bond: ``comp_id``, ``atom_id_1``, ``atom_id_2``,
  ``value_order``, ``aromatic``). Read them with ``keep_default_na=False``:
  ``NA`` is an atom name.

Entry lists: ``fetch pdb`` and ``fetch csm``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``fetch pdb`` writes the IDs of all current PDB entries, the experimental
structures, from RCSB's holdings
(``https://data.rcsb.org/rest/v1/holdings/current/entry_ids``, about 260,000
entries). ``fetch csm`` writes the IDs of all the computed structure models
that RCSB holds, from AlphaFold DB and ModelArchive, with a query to the RCSB
search API (about 1.06 million entries, 16 MB). Each list is sorted, one ID
per line, after ``#`` lines giving its source and the time of the fetch::

    bri fetch pdb                  # refresh the PDB list shipped with bri
    bri fetch csm                  # build the CSM list in bri's data folder
    bri fetch pdb pdb_2026-11.txt  # or write a list elsewhere

The commands then take the lists as the inputs ``pdb`` and ``csm``, for
example to shard the CSMs on a cluster::

    bri inv csm bri_0.parquet --start 0      --max-samples 100000
    bri inv csm bri_1.parquet --start 100000 --max-samples 100000

Only the PDB list ships with bri; the CSM list is too large and is built
where it is needed. Both change as RCSB adds entries, so keep the list of an
analysis with its results.

Chaining Commands
-----------------

The commands are designed to be composable. For example, cleaning, invariant
computation, and duplicate search can be executed sequentially::

    bri clean     pdb                         -o results/
    bri inv       results/chains_cleaned.csv  results/bri.parquet
    bri duplicate results/chains_cleaned.csv  -o results/duplicates/

Similarly, the invariants of a directory of structures can be computed once
and compared step by step, all in one directory::

    bri inv     pdbs/   output/ --invariant-type all
    bri compare output/ output/ --invariants
    bri proj    output/ output/ --invariants
    bri plot    output/ output/ --invariants -s 1hho

or each comparison can compute the invariants it needs from the structures::

    bri compare pdbs/ output/
    bri plot    pdbs/ output/ -s 1hho

Notes
-----

* All commands accept ``--help`` for the authoritative list of arguments and
  options; the :doc:`command reference <cli_reference>` collects them.
* Logs are printed and also saved to a ``logs/`` directory in the current working
  directory for troubleshooting.
