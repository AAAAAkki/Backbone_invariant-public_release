# -*- coding = utf-8 -*-
"""Bonds between residues of an entry: disulfides and ``struct_conn`` links."""

from __future__ import annotations

import numpy as np

from bri.base.math_base import FloatArray

from .atom import Atom, Bond
from .chain import ProteinChain
from .residue import Residue

__all__ = [
    "detect_entry_disulfides",
    "resolve_disulfide_bonds",
    "resolve_links",
]


def _find_atom_serial(
    residues: dict[int, Residue], seq_id: str, atom_name: str, alt_loc: str
) -> int | None:
    """Return the serial of the atom a ``struct_conn`` partner names, or None.

    :param residues: The residues of one chain by number; the first residue
        wins when numbers repeat.
    :param seq_id: Residue number (``label_seq_id``) as text.
    :param atom_name: Atom name.
    :param alt_loc: Alternate location; ``"?"`` is read as ``"."``.
    """
    try:
        residue = residues.get(int(seq_id))
    except (ValueError, TypeError):
        return None
    if residue is None:
        return None
    atom = residue.get_atom(atom_name, alt_loc if alt_loc != "?" else ".")
    return atom.serial if atom is not None else None


def resolve_disulfide_bonds(
    chains: list[ProteinChain],
    conns: list[dict[str, str]],
) -> None:
    """Resolve ``struct_conn`` disulfide records to atom serials and add bonds.

    For **intra-chain** disulfides the bond is added once to the chain that
    contains both SG atoms.  For **inter-chain** disulfides the bond is added
    to *both* chains so that 2-hop exclusion works correctly in clash
    detection.
    """
    if not conns:
        return

    # Group chains by chain_id for quick lookup, and index the residues of
    # each chain by number once instead of scanning them for every record.
    chains_by_id: dict[str, list[ProteinChain]] = {}
    residues_of: dict[int, dict[int, Residue]] = {}
    for chain in chains:
        chains_by_id.setdefault(chain.chain_id, []).append(chain)
        residues = residues_of[id(chain)] = {}
        for res in chain.residues:
            _ = residues.setdefault(res.seq_id, res)

    for conn in conns:
        chains1 = chains_by_id.get(conn["chain1"], [])
        chains2 = chains_by_id.get(conn["chain2"], [])

        # apply the record to the matching chains of every model
        for c1 in chains1:
            s1 = _find_atom_serial(
                residues_of[id(c1)], conn["seq1"], conn["atom1"], conn["alt_loc1"]
            )
            if s1 is None:
                continue
            for c2 in chains2:
                if c2.model_id != c1.model_id:
                    continue
                s2 = _find_atom_serial(
                    residues_of[id(c2)], conn["seq2"], conn["atom2"], conn["alt_loc2"]
                )
                if s2 is None:
                    continue
                bond = Bond(s1, s2, "DISULF")
                _ = c1.add_bond(bond)
                if c1 is not c2:
                    _ = c2.add_bond(bond)


def detect_entry_disulfides(
    chains: list[ProteinChain],
    max_distance: float = 3.2,
) -> None:
    """Detect disulfide bonds by SG–SG distance and add them to *chains*.

    Used as a **fallback** when ``struct_conn`` does not provide disulfide
    records (e.g. PDB input or CIFs lacking the category).  Scans all CYS
    SG atoms across every chain in the same model — covering both
    intra-chain and inter-chain disulfides.

    For inter-chain disulfides the bond is added to *both* chains so that
    2-hop exclusion works correctly in clash detection.
    """
    from scipy.spatial import cKDTree  # pyright: ignore[reportAttributeAccessIssue]

    # Collect (model_id, chain, serial, coord) for each CYS SG atom.
    sg_info: list[tuple[int, ProteinChain, int, FloatArray]] = []
    for chain in chains:
        for res in chain.residues:
            for atom in res.iter_all_atoms():
                if atom.element == "S":
                    sg_info.append((chain.model_id, chain, atom.serial, atom.coord))

    # Candidate pairs come from a KD-tree per model rather than from every
    # pair of sulfur atoms. The search radius has a small margin, so rounding
    # in the tree can only add candidates: each one is still confirmed by the
    # distance test below, and pairs are visited in the order of a full
    # pairwise scan, so the bonds and their order do not change.
    atoms_of_model: dict[int, list[int]] = {}
    for i, info in enumerate(sg_info):
        atoms_of_model.setdefault(info[0], []).append(i)
    pairs: list[tuple[int, int]] = []
    for indices in atoms_of_model.values():
        if len(indices) < 2:
            continue
        tree = cKDTree(np.array([sg_info[i][3] for i in indices]))
        found = tree.query_pairs(max_distance + 1e-6)  # (p, q) with p < q
        pairs += [(indices[p], indices[q]) for p, q in found]

    for i, j in sorted(pairs):
        _, c_i, s_i, coord_i = sg_info[i]
        _, c_j, s_j, coord_j = sg_info[j]
        dist = float(np.linalg.norm(coord_i - coord_j))
        if dist > max_distance:
            continue
        bond = Bond(s_i, s_j, "DISULF")
        _ = c_i.add_bond(bond)
        if c_i is not c_j:
            _ = c_j.add_bond(bond)


def resolve_links(
    records: list[dict[str, str]],
    chains: list[ProteinChain],
    non_polymers: list[ProteinChain],
) -> list[Bond]:
    """Turn ``struct_conn`` link records into bonds between loaded atoms.

    A partner with a ``label_seq_id`` is a polymer residue, found by
    ``label_asym_id`` and that number; a partner without one is a
    non-polymer residue, found by ``label_asym_id``, ``auth_seq_id`` and
    insertion code. A record that names an alternate location links that
    conformation; one that names none links every conformation of the atom
    to every compatible conformation of its partner. ``struct_conn`` has no
    model column, so each record is applied in every model. Records whose
    atoms were not loaded (e.g. ligands without ``include_non_polymers``) are
    skipped.

    :param records: Result of :func:`parse_struct_conn_links`.
    :param chains: Polymer chains of the entry.
    :param non_polymers: Non-polymer groups of the entry (may be empty).
    :return: One :class:`Bond` per linked atom pair, in record order, with
        the connection type in upper case as its ``order`` (e.g.
        ``"METALC"``).
    """
    # Residues per model: polymers by label_seq_id; non-polymers by author
    # number and insertion code (their seq_id is the auth_seq_id).
    polymer_residues = {
        (chain.model_id, chain.chain_id, res.seq_id): res
        for chain in chains
        for res in chain.residues
    }
    other_residues = {
        (group.model_id, group.chain_id, res.seq_id, res.ins_code): res
        for group in non_polymers
        for res in group.residues
    }
    models = sorted({group.model_id for group in chains + non_polymers})

    def find_residue(record: dict[str, str], n: str, model: int) -> Residue | None:
        asym, seq = record[f"asym{n}"], record[f"seq{n}"]
        if seq not in (".", "?"):
            return polymer_residues.get((model, asym, int(seq)))
        auth = record[f"auth_seq{n}"]
        if auth in (".", "?"):
            return None
        ins = record[f"ins{n}"]
        key = (model, asym, int(auth), "" if ins in (".", "?") else ins)
        return other_residues.get(key)

    def find_atoms(res: Residue, name: str, alt: str) -> list[Atom]:
        if alt in (".", "?"):  # no conformation named: all of them
            return list(res.atoms.get(name, ()))
        atom = res.get_atom(name, alt)
        return [atom] if atom is not None else []

    links: list[Bond] = []
    seen: set[frozenset[int]] = set()
    for record in records:
        order = record["type"].upper()
        for model in models:
            res1 = find_residue(record, "1", model)
            res2 = find_residue(record, "2", model)
            if res1 is None or res2 is None:
                continue
            for a1 in find_atoms(res1, record["atom1"], record["alt1"]):
                for a2 in find_atoms(res2, record["atom2"], record["alt2"]):
                    # "." (no altloc) is compatible with every conformation.
                    if a1.alt_loc != a2.alt_loc and "." not in (a1.alt_loc, a2.alt_loc):
                        continue
                    pair = frozenset((a1.serial, a2.serial))
                    if pair not in seen:
                        seen.add(pair)
                        links.append(Bond(a1.serial, a2.serial, order))
    return links
