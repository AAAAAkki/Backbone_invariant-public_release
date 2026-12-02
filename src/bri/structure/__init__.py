# -*- coding = utf-8 -*-
"""Protein structures as typed objects: entries, chains, residues, atoms and bonds.

The package reads protein structures from mmCIF, BinaryCIF and PDB files,
local or downloaded by ID, into a typed hierarchy:

.. code-block:: text

    ProteinEntry
      ├── chains: ProteinChain (1:n, polymers)
      │     ├── Residue (1:n, ordered)
      │     │     └── Atom (1:n, keyed by name)
      │     └── Bonds (0:n, referencing atoms by serial)
      ├── non_polymers: ProteinChain (0:n, optional: ligands, ions, waters)
      └── links: Bonds (0:n, optional: struct_conn links between residues)

.. note::

   ``non_polymers`` is only filled when a loader is called with
   ``include_non_polymers=True``, and the bonds and ``links`` only with
   ``detect_bonds_flag=True``.

Key features:

- Explicit atom identity and properties (e.g. element, B-factor, occupancy,
  alternate location)
- Explicit bonds as :class:`Bond` objects: the bonds inside each residue,
  from bri's copy of the Chemical Component Dictionary
  (:mod:`bri.structure.ccd`); peptide bonds and disulfides; and, for mmCIF
  files, the ``struct_conn`` links between residues
- NumPy coordinates, from which :meth:`ProteinChain.get_invariant` and
  :meth:`ProteinEntry.get_entry_invariant` compute the invariants
- Conversion to and from flat atom tables (:class:`~pandas.DataFrame`):
  :meth:`ProteinChain.to_dataframe` and :meth:`ProteinChain.from_dataframe`

Loading structures
------------------

:meth:`ProteinEntry.load` reads a structure from:

- a local mmCIF, BinaryCIF or PDB-format file (``.pdb``, ``.ent``), or the
  URL of an mmCIF or BinaryCIF file;
- a PDB ID (``1hho``, ``pdb_00001hho``), downloaded from RCSB;
- the RCSB ID of a computed structure model (``AF_AFP98088F1``,
  ``MA_MAT3VR3931``), or an AlphaFold DB ID (``AF-D3ZLC3-F1``, optionally
  ending in ``-model_v6``).

:meth:`ProteinEntry.from_cif` and :meth:`ProteinEntry.from_pdb` read one
format only, and :meth:`ProteinChain.from_cif` and
:meth:`ProteinChain.from_pdb` one chain of one model.
:meth:`ProteinEntry.get_chains` selects chains by their attributes. With the
bonds detected, atom-centric queries are natural:

    >>> from bri.structure import ProteinEntry
    >>> entry = ProteinEntry.load("1hho", detect_bonds_flag=True)
    >>> chain = entry.get_chains(model_id=1, chain_id="A")[0]
    >>> ca = chain.residues[0].ca  # the CA atom of Val 1
    >>> [atom.name for atom in chain.get_bonded(ca.serial)]
    ['N', 'C', 'CB']
    >>> bri = chain.get_invariant()  # one row per residue

Modules
-------

Everything above is importable from ``bri.structure``. The modules are:

- ``atom``, ``residue``, ``chain`` and ``entry``: the data classes;
- ``cif``, ``pdb`` and ``remote``: reading mmCIF/BinaryCIF and PDB files, and
  downloading them by ID;
- ``ccd`` and ``links``: bonds inside components, from the Chemical Component
  Dictionary, and bonds between residues;
- ``util``: helpers for formats that other modules may reuse
  (:mod:`bri.structure.util`).
"""

import logging

from .atom import Atom, Bond
from .chain import BACKBONE_ATOMS, ProteinChain, detect_bonds, perturb_chain
from .cif import load_cif_block
from .entry import ProteinEntry, on_entry
from .remote import AFDB_ROOT, REMOTE_RETRIES, REMOTE_RETRY_DELAY, REMOTE_TIMEOUT
from .residue import Residue
from .util import CIF_COLUMNS, LEGACY_COLUMNS, LINK_TYPES, WATER_RESIDUES

__all__ = [
    "AFDB_ROOT",
    "BACKBONE_ATOMS",
    "CIF_COLUMNS",
    "LEGACY_COLUMNS",
    "LINK_TYPES",
    "REMOTE_RETRIES",
    "REMOTE_RETRY_DELAY",
    "REMOTE_TIMEOUT",
    "WATER_RESIDUES",
    "Atom",
    "Bond",
    "ProteinChain",
    "ProteinEntry",
    "Residue",
    "detect_bonds",
    "load_cif_block",
    "on_entry",
    "perturb_chain",
]

logging.getLogger(__name__).addHandler(logging.NullHandler())
