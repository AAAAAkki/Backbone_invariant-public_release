# -*- coding = utf-8 -*-
"""Multi-stage geometry and clash filtering for protein structures.

Stages 1 and 2 collect bond-length and bond-angle outliers (outside *n_sigma*
of the restraint mean) in terms of backbones and sidechains, and return them
as DataFrames whose columns mirror those with ``mean``, ``std``, and
``z_score`` from the restraint dictionary.

Stage 3 detects nonbonded atomic clashes between polypeptide atoms across
all protein chains in the surviving entries.  Its last part measures the
diameters of benzene rings, between opposite atoms of an aromatic
six-membered ring, against the fixed lower bound :data:`RING_DIAMETER_MIN`
instead of van der Waals radii.

Every returned row includes the participating atom-site IDs:
``site_1`` / ``site_2`` / ``site_3`` for geometry records and
``site1`` / ``site2`` for nonbonded clashes.

Every returned row carries a ``violates`` bool.  An entry **passes** a stage
when **no** row of that stage violates.  A scan that finds no violation still
returns the largest measurement it saw — the single highest-``|z_score|`` bond or
angle per stage, and the deepest van-der-Waals overlap — as
``violates=False`` rows, so callers can rank passing entries by how close
they came to failing.  That also means an early-stopping scan runs to
completion whenever the entry turns out clean.

Usage
-----
>>> from bri.clash_filter import run_pipeline

>>> res = run_pipeline(["1abc", "1def", …])
>>> res["stage1_outliers"]   # DataFrame — backbone bond-length outliers
>>> res["stage2_pass_ids"]   # entries that survived two geometry stages
>>> res["stage3_clashes"]    # DataFrame — nonbonded clash records
"""

from __future__ import annotations

import multiprocessing as mp
from itertools import combinations
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree  # pyright: ignore[reportAttributeAccessIssue]

from bri.base.math_base import get_angle, vector_norm
from bri.base.restraint import (
    ATOMIC_RADII,
    get_bond_angle_restraint,
    get_bond_length_restraint,
)
from bri.structure import Atom, ProteinChain, ProteinEntry, Residue
from bri.structure.ccd import aromatic_bonds

# ── Constants ─────────────────────────────────────────────────

BACKBONE_ATOMS = ("N", "CA", "C")
_BACKBONE_ORDERED_ATOM_PAIRS = (("N", "CA"), ("CA", "C"), ("C", "N"))

#: Lower bound in Å for the diameter of a benzene ring, the distance between
#: two opposite atoms of an aromatic six-membered ring (about 2.78 Å in
#: benzene).  Stage 3 scores these pairs as ``RING_DIAMETER_MIN - distance``
#: instead of by van der Waals radii, so at a threshold of 0.4 Å only a
#: diameter shorter than 2.3 Å violates.
RING_DIAMETER_MIN = 2.7

# ==================================================================
#  Lightweight z-score helpers
# ==================================================================


def _bond_outlier_z(r1: Residue, a1: Atom, a2: Atom) -> float | None:
    """Return the signed z-score of a bond length, or ``None`` if unrestrained."""
    r_bl = get_bond_length_restraint(r1.name, a1.name, a2.name)
    if r_bl is None:
        return None
    dist = float(vector_norm(a1.coord - a2.coord))
    return (dist - r_bl["mean"]) / r_bl["std"]


def _angle_outlier_z(r2: Residue, a1: Atom, a2: Atom, a3: Atom) -> float | None:
    """Return the signed z-score of a bond angle, or ``None`` if unrestrained."""
    r = get_bond_angle_restraint(r2.name, a1.name, a2.name, a3.name)
    if r is None:
        return None
    ba = a1.coord - a2.coord
    bc = a3.coord - a2.coord
    angle = get_angle(ba, bc)
    return (angle - r["mean"]) / r["std"]


class _WorstTracker:
    """Keeper of the largest-``|z|`` candidate seen so far, with lazy row builds.

    Row construction is comparatively expensive, so ``consider`` only invokes
    *build* when *z* beats the current record; a full clean scan pays for at
    most one row construction per tracker.
    """

    __slots__ = ("_az", "_row")

    def __init__(self) -> None:
        self._az = -1.0
        self._row: dict[str, str | float | int] | None = None

    def consider(
        self, z: float, build: Callable[[], dict[str, str | float | int]]
    ) -> None:
        """Note *z*; store ``build()`` if ``|z|`` is the largest seen so far."""
        az = abs(z)
        if az > self._az:
            self._az = az
            self._row = build()

    def take(self) -> list[dict[str, str | float | int]]:
        """Return the kept row as a one-element list, or ``[]`` if none."""
        return [] if self._row is None else [self._row]


# ==================================================================
#  Base row builders
# ==================================================================


def _base_bond_row(
    chain: ProteinChain,
    a1: Atom,
    a2: Atom,
    r1: Residue,
    r2: Residue,
    *,
    violates: bool,
) -> dict[str, str | float | int]:
    """Common identification columns for a two-atom record.

    :param violates: ``True`` when the measurement exceeds *n_sigma*; a
        ``False`` row is the worst (largest-``|z|``) measurement kept for a
        passing scan.
    """
    r_bl = get_bond_length_restraint(r1.name, a1.name, a2.name)
    if r_bl is None:
        return {}
    dist = float(vector_norm(a1.coord - a2.coord))
    mean, std = r_bl["mean"], r_bl["std"]
    z = (dist - mean) / std
    return {
        "distance": round(dist, 3),
        "pdb_id": chain.pdb_id,
        "model_id": chain.model_id,
        "chain_id": chain.chain_id,
        "chain_length": chain.num_residues,
        "residue_id_1": r1.seq_id,
        "residue_label_1": r1.name,
        "site_1": a1.serial,
        "atom_1": a1.name,
        "alt_1": a1.alt_loc,
        "residue_id_2": r2.seq_id,
        "residue_label_2": r2.name,
        "site_2": a2.serial,
        "atom_2": a2.name,
        "alt_2": a2.alt_loc,
        "mean": round(mean, 3),
        "std": round(std, 4),
        "z_score": round(abs(z), 3),
        "ratio": round(dist / mean, 3),
        "overlap": round(mean - dist, 3),
        "clash_type": "bond_outlier",
        "violates": violates,
    }


def _base_angle_row(
    chain: ProteinChain,
    a1: Atom,
    a2: Atom,
    a3: Atom,
    r1: Residue,
    r2: Residue,
    r3: Residue,
    *,
    violates: bool,
) -> dict[str, str | float | int]:
    """Common identification columns for a three-atom record.

    :param violates: ``True`` when the measurement exceeds *n_sigma*; a
        ``False`` row is the worst (largest-``|z|``) measurement kept for a
        passing scan.
    """
    r = get_bond_angle_restraint(r2.name, a1.name, a2.name, a3.name)
    if r is None:
        return {}
    mean, std = r["mean"], r["std"]

    ba = a1.coord - a2.coord
    bc = a3.coord - a2.coord
    angle = get_angle(ba, bc)
    z = (angle - mean) / std
    return {
        "pdb_id": chain.pdb_id,
        "model_id": chain.model_id,
        "chain_id": chain.chain_id,
        "chain_length": chain.num_residues,
        "residue_id_1": r1.seq_id,
        "residue_label_1": r1.name,
        "site_1": a1.serial,
        "atom_1": a1.name,
        "alt_1": a1.alt_loc,
        "residue_id_2": r2.seq_id,
        "residue_label_2": r2.name,
        "site_2": a2.serial,
        "atom_2": a2.name,
        "alt_2": a2.alt_loc,
        "residue_id_3": r3.seq_id,
        "residue_label_3": r3.name,
        "site_3": a3.serial,
        "atom_3": a3.name,
        "alt_3": a3.alt_loc,
        "angle": round(angle, 3),
        "mean": round(mean, 3),
        "std": round(std, 4),
        "z_score": round(abs(z), 3),
        "overlap": round(angle - mean, 3),
        "clash_type": "angle_outlier",
        "violates": violates,
    }


# ==================================================================
#  Per-chain outlier collectors  (return list[dict])
# ==================================================================


def _normalize_alt(alt: str) -> str:
    """Normalize an alt_loc label: blank → ``"."``."""
    return alt if alt and alt != "." else "."


def _alt_loc_compatible(alt1: str, alt2: str) -> bool:
    """Return True if two alt_loc labels are compatible (same, or at least one is ``"."``)."""
    a1 = _normalize_alt(alt1)
    a2 = _normalize_alt(alt2)
    return a1 == a2 or a1 == "." or a2 == "."


def _bond_is_backbone(a1: Atom, a2: Atom) -> bool:
    return (a1.name, a2.name) in _BACKBONE_ORDERED_ATOM_PAIRS


def _collect_chain_backbone_outliers(
    chain: ProteinChain, *, n_sigma: float, early_stop: bool = True
) -> list[dict[str, str | float | int]]:
    """Check backbone bond lengths and bond angles in one pass.

    Uses a vectorized fast path when the chain has no alternate backbone conformations.
    Returns violating rows only; when nothing violates, the single largest-``|z|``
    measurement across both kinds (``violates=False``) is returned instead.
    """
    # Fast path: no alt conformations → vectorized NumPy
    if not _chain_has_backbone_alt_confs(chain):
        return _collect_chain_backbone_outliers_vectorized(
            chain, n_sigma=n_sigma, early_stop=early_stop
        )

    # Slow path: alt confs present → iterative scan
    rows: list[dict[str, str | float | int]] = []
    worst = _WorstTracker()

    # ── Flatten backbone atoms (including alt confs) into a list ──
    atoms_info: list[tuple[Residue, Atom]] = []
    for res in chain.residues:
        for name in BACKBONE_ATOMS:
            for atom in res.atoms.get(name, ()):
                atoms_info.append((res, atom))

    n = len(atoms_info)
    if n == 0:
        return rows

    # ── Precompute next-compatible index ──
    next_compat: list[int | None] = [None] * n
    for i in range(n):
        _, pi = atoms_info[i]
        for j in range(i + 1, n):
            _, pj = atoms_info[j]
            if _alt_loc_compatible(pi.alt_loc, pj.alt_loc):
                next_compat[i] = j
                break

    # ── Precompute prev-compatible index (backward, for angle checks) ──
    prev_compat: list[int | None] = [None] * n
    for i in range(n - 1, -1, -1):
        _, pi = atoms_info[i]
        for j in range(i - 1, -1, -1):
            _, pj = atoms_info[j]
            if _alt_loc_compatible(pi.alt_loc, pj.alt_loc) and _bond_is_backbone(
                pj, pi
            ):
                prev_compat[i] = j
                break

    # ── Main scan: one pass over backbone atoms ──
    for i in range(n):
        rb, pb = atoms_info[i]

        # ── Bond-length check: pb → next compatible atom ──
        j = next_compat[i]
        if j is not None:
            r_next, a_next = atoms_info[j]
            if _bond_is_backbone(pb, a_next) and (r_next.seq_id - rb.seq_id) <= 1:
                z = _bond_outlier_z(rb, pb, a_next)
                if z is not None:
                    if abs(z) > n_sigma:
                        rows.append(
                            _base_bond_row(chain, pb, a_next, rb, r_next, violates=True)
                        )
                        if early_stop:
                            return rows
                    worst.consider(
                        z,
                        lambda: _base_bond_row(
                            chain, pb, a_next, rb, r_next, violates=False
                        ),
                    )

        # ── Angle check: pa → pb → a_next  (pb as central atom) ──
        if j is None:
            continue
        k = prev_compat[i]
        if k is None:
            continue
        ra, pa = atoms_info[k]

        if (rb.seq_id - ra.seq_id) > 1:
            continue

        if (pa.name, pb.name, a_next.name) not in (
            ("N", "CA", "C"),
            ("CA", "C", "N"),
            ("C", "N", "CA"),
        ):
            continue

        z = _angle_outlier_z(rb, pa, pb, a_next)
        if z is not None:
            if abs(z) > n_sigma:
                rows.append(
                    _base_angle_row(
                        chain, pa, pb, a_next, ra, rb, r_next, violates=True
                    )
                )
                if early_stop:
                    return rows
            worst.consider(
                z,
                lambda: _base_angle_row(
                    chain, pa, pb, a_next, ra, rb, r_next, violates=False
                ),
            )

    if rows:
        return rows
    return worst.take()


def _chain_has_backbone_alt_confs(chain: ProteinChain) -> bool:
    """Return True if any backbone atom (N, CA, C) has alternate conformations."""
    for res in chain.residues:
        for name in BACKBONE_ATOMS:
            if res.has_alt_conformations(name):
                return True
    return False


def _collect_chain_backbone_outliers_vectorized(
    chain: ProteinChain, *, n_sigma: float, early_stop: bool = True
) -> list[dict[str, str | float | int]]:
    """Vectorized backbone outlier detection using :meth:`ProteinChain.get_backbone_xyz`.

    Assumes **no** alternate backbone conformations.
    Computes all N–CA, CA–C, and C–N distances, plus N–CA–C, CA–C–N, and
    C–N–CA angles, in batch NumPy operations.  Returns violating rows only;
    when nothing violates, the single largest-``|z|`` measurement across both
    kinds (``violates=False``) is returned instead.
    """
    rows: list[dict[str, str | float | int]] = []
    residues = chain.residues
    n_res = len(residues)
    if n_res < 1:
        return rows

    xyz = chain.get_backbone_xyz()  # (n_res, 3, 3): N, CA, C
    mask = chain.get_backbone_mask()  # (n_res,) bool
    if not mask.any():
        return rows

    n_xyz = xyz[:, 0, :]  # (n_res, 3)
    ca_xyz = xyz[:, 1, :]  # (n_res, 3)
    c_xyz = xyz[:, 2, :]  # (n_res, 3)

    # ── Vectorized intra-residue bond lengths ──
    n_ca_dist = np.linalg.norm(n_xyz - ca_xyz, axis=1)  # (n_res,)
    ca_c_dist = np.linalg.norm(ca_xyz - c_xyz, axis=1)  # (n_res,)

    # ── Vectorized inter-residue C–N peptide bond distances ──
    c_n_dist = np.full(n_res - 1, np.nan, dtype=np.float64)
    valid_pairs = mask[:-1] & mask[1:]
    if valid_pairs.any():
        c_n_dist[valid_pairs] = np.linalg.norm(
            c_xyz[:-1][valid_pairs] - n_xyz[1:][valid_pairs], axis=1
        )

    worst = _WorstTracker()

    # ── Per-residue checks ──
    for i in range(n_res):
        if not mask[i]:
            continue
        res = residues[i]
        n_a, ca_a, c_a = res.n, res.ca, res.c

        # -- N–CA bond --
        r_bl = get_bond_length_restraint(res.name, "N", "CA")
        if r_bl is not None:
            z = (float(n_ca_dist[i]) - r_bl["mean"]) / r_bl["std"]
            if abs(z) > n_sigma:
                rows.append(_base_bond_row(chain, n_a, ca_a, res, res, violates=True))
                if early_stop:
                    return rows
            worst.consider(
                z, lambda: _base_bond_row(chain, n_a, ca_a, res, res, violates=False)
            )

        # -- CA–C bond --
        r_bl = get_bond_length_restraint(res.name, "CA", "C")
        if r_bl is not None:
            z = (float(ca_c_dist[i]) - r_bl["mean"]) / r_bl["std"]
            if abs(z) > n_sigma:
                rows.append(_base_bond_row(chain, ca_a, c_a, res, res, violates=True))
                if early_stop:
                    return rows
            worst.consider(
                z, lambda: _base_bond_row(chain, ca_a, c_a, res, res, violates=False)
            )

        # -- N–CA–C angle --
        z = _angle_outlier_z(res, n_a, ca_a, c_a)
        if z is not None:
            if abs(z) > n_sigma:
                rows.append(
                    _base_angle_row(chain, n_a, ca_a, c_a, res, res, res, violates=True)
                )
                if early_stop:
                    return rows
            worst.consider(
                z,
                lambda: _base_angle_row(
                    chain, n_a, ca_a, c_a, res, res, res, violates=False
                ),
            )

        # -- Inter-residue checks --
        if i + 1 >= n_res:
            continue
        next_res = residues[i + 1]
        if next_res.seq_id > res.seq_id + 1:
            continue
        if not mask[i + 1]:
            continue
        n_next, ca_next = next_res.n, next_res.ca

        # -- C–N peptide bond --
        r_bl = get_bond_length_restraint(res.name, "C", "N")
        if r_bl is not None:
            z = (float(c_n_dist[i]) - r_bl["mean"]) / r_bl["std"]
            if abs(z) > n_sigma:
                rows.append(
                    _base_bond_row(chain, c_a, n_next, res, next_res, violates=True)
                )
                if early_stop:
                    return rows
            worst.consider(
                z,
                lambda: _base_bond_row(
                    chain, c_a, n_next, res, next_res, violates=False
                ),
            )

        # -- CA–C–N angle --
        z = _angle_outlier_z(res, ca_a, c_a, n_next)
        if z is not None:
            if abs(z) > n_sigma:
                rows.append(
                    _base_angle_row(
                        chain, ca_a, c_a, n_next, res, res, next_res, violates=True
                    )
                )
                if early_stop:
                    return rows
            worst.consider(
                z,
                lambda: _base_angle_row(
                    chain, ca_a, c_a, n_next, res, res, next_res, violates=False
                ),
            )

        # -- C–N–CA angle --
        if ca_next:
            z = _angle_outlier_z(next_res, c_a, n_next, ca_next)
            if z is not None:
                if abs(z) > n_sigma:
                    rows.append(
                        _base_angle_row(
                            chain,
                            c_a,
                            n_next,
                            ca_next,
                            res,
                            next_res,
                            next_res,
                            violates=True,
                        )
                    )
                    if early_stop:
                        return rows
                worst.consider(
                    z,
                    lambda: _base_angle_row(
                        chain,
                        c_a,
                        n_next,
                        ca_next,
                        res,
                        next_res,
                        next_res,
                        violates=False,
                    ),
                )

    if rows:
        return rows
    return worst.take()


def _collect_chain_sidechain_outliers(
    chain: ProteinChain,
    *,
    n_sigma: float,
    early_stop: bool = True,
    collect_worst: bool = True,
) -> list[dict[str, str | float | int]]:
    """Check non-backbone bond lengths **and** bond angles in one pass.

    Designed exclusively for side-chain / non-backbone geometry — backbone
    bonds and backbone-only angles are skipped.  Returns violating rows only;
    when nothing violates, the single largest-``|z|`` measurement across both
    kinds (``violates=False``) is returned instead.

    :param collect_worst: If ``False``, skip tracking the largest
        non-violating measurement (used when a previous chain of the same
        stage already violated, so the kept row would never be reported).
    """
    rows: list[dict[str, str | float | int]] = []
    worst = _WorstTracker()

    # ── Pre-build atom → (atom, residue) lookups ──
    atom_map: dict[int, Atom] = {}
    atom_residue: dict[int, Residue] = {}
    for res in chain.residues:
        for atom_list in res.atoms.values():
            for atom in atom_list:
                atom_map[atom.serial] = atom
                atom_residue[atom.serial] = res

    # ── bond-length check: non-backbone bonds ──
    for bond in chain.bonds:
        a1 = atom_map.get(bond.a1)
        a2 = atom_map.get(bond.a2)
        if a1 is None or a2 is None:
            continue

        if _bond_is_backbone(a1, a2):
            continue

        if not _alt_loc_compatible(a1.alt_loc, a2.alt_loc):
            continue

        r1 = atom_residue.get(bond.a1)
        r2 = atom_residue.get(bond.a2)
        if r1 is None or r2 is None:
            continue

        z = _bond_outlier_z(r1, a1, a2)
        if z is not None:
            if abs(z) > n_sigma:
                rows.append(_base_bond_row(chain, a1, a2, r1, r2, violates=True))
                if early_stop:
                    return rows
            if collect_worst:
                worst.consider(
                    z, lambda: _base_bond_row(chain, a1, a2, r1, r2, violates=False)
                )

    # ── bond-angle check: non-backbone 2-hop paths ──
    adj = chain._adjacency  # pyright: ignore[reportPrivateUsage]

    for a_serial, b_neighbors in adj.items():
        a_atom = atom_map.get(a_serial)
        if a_atom is None:
            continue
        a_bb = a_atom.name in BACKBONE_ATOMS

        for b_serial in b_neighbors:
            b_atom = atom_map.get(b_serial)
            if b_atom is None:
                continue
            b_bb = b_atom.name in BACKBONE_ATOMS

            for c_serial in adj.get(b_serial, ()):
                if c_serial == a_serial:
                    continue

                c_atom = atom_map.get(c_serial)
                if c_atom is None:
                    continue
                c_bb = c_atom.name in BACKBONE_ATOMS

                # canonicalise direction
                if a_serial > c_serial:
                    continue

                if a_bb and b_bb and c_bb:
                    continue

                if not (
                    _alt_loc_compatible(a_atom.alt_loc, b_atom.alt_loc)
                    and _alt_loc_compatible(b_atom.alt_loc, c_atom.alt_loc)
                ):
                    continue

                ra = atom_residue.get(a_serial)
                rb = atom_residue.get(b_serial)
                rc = atom_residue.get(c_serial)

                if ra is None or rb is None or rc is None:
                    continue

                z = _angle_outlier_z(rb, a_atom, b_atom, c_atom)
                if z is not None:
                    if abs(z) > n_sigma:
                        rows.append(
                            _base_angle_row(
                                chain, a_atom, b_atom, c_atom, ra, rb, rc, violates=True
                            )
                        )
                        if early_stop:
                            return rows
                    if collect_worst:
                        worst.consider(
                            z,
                            lambda: _base_angle_row(
                                chain,
                                a_atom,
                                b_atom,
                                c_atom,
                                ra,
                                rb,
                                rc,
                                violates=False,
                            ),
                        )

    if rows:
        return rows
    return worst.take()


def _collect_interchain_disulfide_outliers(
    entry: ProteinEntry,
    *,
    n_sigma: float,
    early_stop: bool = True,
) -> list[dict[str, str | float | int]]:
    """Check geometry of disulfide bonds whose SG atoms lie in different chains.

    Inter-chain disulfide bonds are stored in *both* chains' bond lists (each
    with one foreign serial), so the per-chain scanner — whose ``atom_map``
    only covers its own chain — silently skips them.  This entry-level pass
    resolves serials across all chains and checks the SG–SG bond length plus
    the CB–SG–SG angles on both sides.

    Rows carry ``chain_id`` (first/central atom's chain) and ``chain_id_2``
    (the other chain); intra-chain rows lack ``chain_id_2``.  Returns violating
    rows only; when nothing violates, the single largest-``|z|`` measurement
    (``violates=False``) is returned instead.
    """
    # Entry-wide atom lookup.
    atom_map: dict[int, Atom] = {}
    atom_residue: dict[int, Residue] = {}
    atom_chain: dict[int, ProteinChain] = {}
    for chain in entry.chains:
        for res in chain.residues:
            for atom_list in res.atoms.values():
                for atom in atom_list:
                    atom_map[atom.serial] = atom
                    atom_residue[atom.serial] = res
                    atom_chain[atom.serial] = chain

    # Unique inter-chain SG–SG bonds (each appears in both chains' lists).
    seen: set[frozenset[int]] = set()
    rows: list[dict[str, str | float | int]] = []
    worst = _WorstTracker()
    for chain in entry.chains:
        for bond in chain.bonds:
            key = frozenset((bond.a1, bond.a2))
            if key in seen:
                continue
            a1 = atom_map.get(bond.a1)
            a2 = atom_map.get(bond.a2)
            if a1 is None or a2 is None or a1.name != "SG" or a2.name != "SG":
                continue
            seen.add(key)

            c1 = atom_chain[bond.a1]
            c2 = atom_chain[bond.a2]
            if c1 is c2:
                continue  # Intra-chain: handled by the per-chain scanner.

            r1 = atom_residue[bond.a1]
            r2 = atom_residue[bond.a2]

            # -- SG–SG bond length --
            z = _bond_outlier_z(r1, a1, a2)
            if z is not None:
                if abs(z) > n_sigma:
                    row = _base_bond_row(c1, a1, a2, r1, r2, violates=True)
                    if row:
                        row["chain_id_2"] = c2.chain_id
                        rows.append(row)
                        if early_stop:
                            return rows
                worst.consider(
                    z,
                    lambda: {
                        **_base_bond_row(c1, a1, a2, r1, r2, violates=False),
                        "chain_id_2": c2.chain_id,
                    },
                )

            # -- CB–SG–SG angles on both sides of the bridge --
            cb1 = r1.get_atom("CB")
            if cb1 is not None:
                z = _angle_outlier_z(r1, cb1, a1, a2)
                if z is not None:
                    if abs(z) > n_sigma:
                        row = _base_angle_row(
                            c1, cb1, a1, a2, r1, r1, r2, violates=True
                        )
                        if row:
                            row["chain_id_2"] = c2.chain_id
                            rows.append(row)
                            if early_stop:
                                return rows
                    worst.consider(
                        z,
                        lambda: {
                            **_base_angle_row(
                                c1, cb1, a1, a2, r1, r1, r2, violates=False
                            ),
                            "chain_id_2": c2.chain_id,
                        },
                    )

            cb2 = r2.get_atom("CB")
            if cb2 is not None:
                z = _angle_outlier_z(r2, a1, a2, cb2)
                if z is not None:
                    if abs(z) > n_sigma:
                        row = _base_angle_row(
                            c2, a1, a2, cb2, r1, r2, r2, violates=True
                        )
                        if row:
                            row["chain_id_2"] = c1.chain_id
                            rows.append(row)
                            if early_stop:
                                return rows
                    worst.consider(
                        z,
                        lambda: {
                            **_base_angle_row(
                                c2, a1, a2, cb2, r1, r2, r2, violates=False
                            ),
                            "chain_id_2": c1.chain_id,
                        },
                    )

    if rows:
        return rows
    return worst.take()


# ==================================================================
#  Entry-level workers  (picklable → multiprocessing)
# ==================================================================


def _consider_worst(
    worst: tuple[float, dict[str, str | float | int]] | None,
    row: dict[str, str | float | int],
) -> tuple[float, dict[str, str | float | int]]:
    """Return the kept ``(z_score, row)`` pair, keeping whichever deviates further
    from the restraint mean (larger z_score), across both bonds and angles."""
    z = float(row["z_score"])
    if worst is None or z > worst[0]:
        return (z, row)
    return worst


def _collect_entry_backbone_outliers(
    entry_id: str, n_sigma: float, early_stop: bool = True
) -> tuple[str, list[dict[str, str | float | int]]]:
    """Return (entry_id, [outlier_rows]) using the combined chain scanner.

    ``rows`` contains only violating measurements; when the entry has none,
    it carries the single largest-``|z|`` measurement across all backbone bonds
    and angles (``violates=False``).
    """
    try:
        entry = ProteinEntry.from_cif(entry_id)
    except Exception:
        return (entry_id, [])

    rows: list[dict[str, str | float | int]] = []
    worst: tuple[float, dict[str, str | float | int]] | None = None

    for chain in entry.chains:
        if not chain.polypeptide:
            continue
        for r in _collect_chain_backbone_outliers(
            chain, n_sigma=n_sigma, early_stop=early_stop
        ):
            if r["violates"]:
                rows.append(r)
            else:
                worst = _consider_worst(worst, r)
        if early_stop and rows:
            return (entry_id, rows)

    if rows:
        return (entry_id, rows)
    return (entry_id, [worst[1]] if worst is not None else [])


def _collect_entry_sidechain_outliers(
    entry_id: str, n_sigma: float, early_stop: bool = True
) -> tuple[str, list[dict[str, str | float | int]]]:
    """Return (entry_id, [outlier_rows]) using the combined chain scanner.

    ``rows`` contains only violating measurements; when the entry has none,
    it carries the single largest-``|z|`` measurement across all sidechain bonds,
    angles, and inter-chain disulfides (``violates=False``).
    """
    try:
        entry = ProteinEntry.from_cif(entry_id, True)
    except Exception:
        return (entry_id, [])

    rows: list[dict[str, str | float | int]] = []
    worst: tuple[float, dict[str, str | float | int]] | None = None

    for chain in entry.chains:
        if not chain.polypeptide:
            continue
        for r in _collect_chain_sidechain_outliers(
            chain, n_sigma=n_sigma, early_stop=early_stop
        ):
            if r["violates"]:
                rows.append(r)
            else:
                worst = _consider_worst(worst, r)
        if early_stop and rows:
            return (entry_id, rows)

    # Inter-chain disulfides are invisible to the per-chain scanner.
    for r in _collect_interchain_disulfide_outliers(
        entry, n_sigma=n_sigma, early_stop=early_stop
    ):
        if r["violates"]:
            rows.append(r)
        else:
            worst = _consider_worst(worst, r)
    if early_stop and rows:
        return (entry_id, rows)

    if rows:
        return (entry_id, rows)
    return (entry_id, [worst[1]] if worst is not None else [])


# ── All-stages worker (single CIF load → all results) ──────────


def _entry_stats(entry: ProteinEntry) -> dict[str, float]:
    """Entry-level size and residue-wise B-factor (pLDDT) summary.

    Chain lengths count only polypeptide chains.  B-factor statistics give
    each residue across all loaded chains one value: its primary CA atom's
    B-factor, or the first available primary atom's B-factor if CA is absent.
    Atomless residues are skipped.  For an entry with no polypeptide chain or
    no atom-bearing residue the corresponding keys are absent.
    """
    stats: dict[str, float] = {}
    lengths = [c.num_residues for c in entry.chains if c.polypeptide]
    if lengths:
        stats["max_chain_length"] = max(lengths)
    b_factors: list[float] = []
    for residue in entry.iter_residues():
        atom = residue.get_atom("CA")
        if atom is None:
            atom = next(residue.iter_atoms(), None)
        if atom is not None:
            b_factors.append(atom.b_factor)
    if b_factors:
        stats["b_factor_min"] = min(b_factors)
        stats["b_factor_max"] = max(b_factors)
        stats["b_factor_median"] = float(np.median(b_factors))
        stats["b_factor_mean"] = float(np.mean(b_factors))
    return stats


def _process_entry_all_stages(
    entry_id: str,
    n_sigma: float = 5.0,
    early_stop: bool = True,
    clash_radius: float = 4.0,
    defect_threshold: float = 0.4,
) -> tuple[str, list[dict], list[dict], list[dict], dict[str, float]]:  # pyright: ignore[reportMissingTypeArgument]
    """Load CIF once, run geometry outlier detection and atomic clash detection.

    Stages cascade backbone → sidechain → nonbonded: with *early_stop* an
    entry is checked one stage at a time, and as soon as a stage produces a
    violation the scan stops — the violating rows are returned alongside the
    largest-measurement rows (``violates=False``) already collected from the
    earlier, passing stages.  With ``early_stop=False`` every stage runs to
    completion, even if an earlier stage failed.

    Every row carries a ``violates`` flag: ``True`` means the measurement
    exceeds *n_sigma* (outliers) or *defect_threshold* (clashes).  A row with
    ``violates=False`` is the single largest-``|z|`` (or largest-overlap)
    measurement of its stage, present only when nothing violated — the stage
    then counts as passed.  Nonbonded pairs are checked only when both atoms
    belong to polypeptide chains.

    Loading errors propagate from :meth:`ProteinEntry.from_cif`: missing or
    unreadable paths, permanent HTTP failures, exhausted transient requests,
    and malformed CIF data are never reported as empty, passing results.

    Returns
    -------
    (entry_id, backbone outliers, sidechain outliers, serious outliers, entry stats)
    """
    entry = ProteinEntry.from_cif(entry_id, detect_bonds_flag=True)

    rows1: list[dict[str, str | float | int]] = []
    rows2: list[dict[str, str | float | int]] = []
    worst1: tuple[float, dict[str, str | float | int]] | None = None
    worst2: tuple[float, dict[str, str | float | int]] | None = None

    # Stage 1: backbone geometry (all chains)
    for chain in entry.chains:
        if not chain.polypeptide:
            continue
        for r in _collect_chain_backbone_outliers(
            chain, n_sigma=n_sigma, early_stop=early_stop
        ):
            if r["violates"]:
                rows1.append(r)
                if early_stop:  # report asap when early_stop==True
                    return (entry_id, rows1, [], [], _entry_stats(entry))
            else:
                worst1 = _consider_worst(worst1, r)

    if not rows1 and worst1 is not None:
        # Backbone stage passes: report the worst ever found.
        rows1.append(worst1[1])

    # Stage 2: sidechain geometry (all chains) + inter-chain disulfides.
    # Inter-chain disulfide bonds are invisible to the per-chain scanner.
    for chain in entry.chains:
        if not chain.polypeptide:
            continue
        for r in _collect_chain_sidechain_outliers(
            chain, n_sigma=n_sigma, early_stop=early_stop
        ):
            if r["violates"]:
                rows2.append(r)
                if early_stop:
                    return (entry_id, rows1, rows2, [], _entry_stats(entry))
            else:
                worst2 = _consider_worst(worst2, r)

    for r in _collect_interchain_disulfide_outliers(
        entry, n_sigma=n_sigma, early_stop=early_stop
    ):
        if r["violates"]:
            rows2.append(r)
            if early_stop:
                return (entry_id, rows1, rows2, [], _entry_stats(entry))
        else:
            worst2 = _consider_worst(worst2, r)

    if not rows2 and worst2 is not None:
        # Sidechain stage passes: report the worst ever found.
        rows2.append(worst2[1])

    # Stage 3: nonbonded clash detection
    clash_rows = _detect_clashes_on_entry(
        entry, clash_radius, defect_threshold, early_stop
    )
    return (entry_id, rows1, rows2, clash_rows, _entry_stats(entry))


# ==================================================================
#  Stage 3 — nonbonded atomic clashes (polypeptide chains, KD-tree)
# ==================================================================


def _pair_key(a: int, b: int) -> int:
    """Encode an unordered pair of serials as a single 64-bit integer."""
    return (a << 32) | b if a <= b else (b << 32) | a


def _build_exclusion_set(chains: list[ProteinChain]) -> set[int]:
    """Return the set of atom-serial pairs (as packed 64-bit ints) that are ≤ 2 bonds apart."""
    excluded: set[int] = set()
    for chain in chains:
        for bond in chain.bonds:
            excluded.add(_pair_key(bond.a1, bond.a2))
        adj = chain._adjacency  # pyright: ignore[reportPrivateUsage]
        for a, neighbors in adj.items():
            for b in neighbors:
                for c in adj.get(b, ()):
                    if c != a:
                        excluded.add(_pair_key(a, c))
    return excluded


def _six_ring_diameters(
    bonds: tuple[tuple[str, str], ...],
) -> tuple[tuple[str, str], ...]:
    """Return the diameters of the six-membered rings that *bonds* close.

    A ring a–b–c–d–e–f has three diameters, a–d, b–e and c–f, between
    opposite atoms.  Each is found from both of its ends, hence the set.

    :param bonds: Atom-name pairs, e.g. the aromatic bonds of one component.
    :return: Sorted ``(name_1, name_2)`` pairs with ``name_1 < name_2``.
    """
    adjacency: dict[str, set[str]] = {}
    for a1, a2 in bonds:
        adjacency.setdefault(a1, set()).add(a2)
        adjacency.setdefault(a2, set()).add(a1)
    diameters: set[tuple[str, str]] = set()
    for a, neighbours in adjacency.items():
        # b and f are a's neighbours in the ring; d is opposite a.
        for b, f in combinations(neighbours, 2):
            for c in adjacency[b] - {a}:
                for e in adjacency[f] - {a}:
                    for d in (adjacency[c] & adjacency[e]) - {a, b, f}:
                        if len({a, b, c, d, e, f}) == 6:
                            diameters.add((a, d) if a < d else (d, a))
    return tuple(sorted(diameters))


def _ring_diameter_pairs(
    chains: list[ProteinChain],
) -> list[tuple[ProteinChain, Residue, Atom, Atom]]:
    """Return the atom pairs across the benzene rings of *chains*' residues.

    A residue's diameters come from the aromatic bonds of its component in
    bri's CCD (:func:`bri.structure.ccd.aromatic_bonds`), so modified
    residues such as PTR count too, and a component the CCD lacks has none.
    A missing atom drops only its own diameter; with alternate locations,
    every compatible pair of conformations is listed.
    """
    # Per call, as in detect_bonds, so it cannot outlive a switch of CCD file.
    diameters: dict[str, tuple[tuple[str, str], ...]] = {}
    pairs: list[tuple[ProteinChain, Residue, Atom, Atom]] = []
    for chain in chains:
        for res in chain.residues:
            if res.name not in diameters:
                diameters[res.name] = _six_ring_diameters(
                    aromatic_bonds(res.name) or ()
                )
            for name_1, name_2 in diameters[res.name]:
                for atom_1 in res.atoms.get(name_1, ()):
                    for atom_2 in res.atoms.get(name_2, ()):
                        if _alt_loc_compatible(atom_1.alt_loc, atom_2.alt_loc):
                            pairs.append((chain, res, atom_1, atom_2))
    return pairs


def _clash_row(
    entry: ProteinEntry,
    chain_i: ProteinChain,
    atom_i: Atom,
    res_i: Residue,
    chain_j: ProteinChain,
    atom_j: Atom,
    res_j: Residue,
    dist: float,
    vdw_sum: float,
    defect: float,
    *,
    violates: bool,
    clash_type: str = "nonbonded_clash",
) -> dict[str, str | float | int]:
    """Common columns for one nonbonded-clash record.

    :param violates: ``True`` when *overlap* exceeds *defect_threshold*; a
        ``False`` row is the largest-overlap pair kept for a passing scan.
    :param clash_type: ``"nonbonded_clash"``, or ``"ring_diameter"`` for the
        diameter of a benzene ring, whose *vdw_sum* is
        :data:`RING_DIAMETER_MIN`.
    """
    return {
        "pdb_id": entry.pdb_id,
        "model_id1": chain_i.model_id,
        "model_id2": chain_j.model_id,
        "chain_id1": chain_i.chain_id,
        "chain_id2": chain_j.chain_id,
        "residue_id1": res_i.seq_id,
        "residue_label1": res_i.name,
        "site1": atom_i.serial,
        "atom1": atom_i.name,
        "alt1": atom_i.alt_loc,
        "residue_id2": res_j.seq_id,
        "residue_label2": res_j.name,
        "site2": atom_j.serial,
        "atom2": atom_j.name,
        "alt2": atom_j.alt_loc,
        "distance": round(dist, 3),
        "vdw_sum": round(vdw_sum, 3),
        "overlap": round(defect, 3),
        "clash_type": clash_type,
        "violates": violates,
    }


def _detect_clashes_on_entry(
    entry: ProteinEntry,
    radius: float = 4.0,
    defect_threshold: float = 0.4,
    early_stop: bool = True,
) -> list[dict[str, str | float | int]]:
    """Nonbonded clash detection between atoms in polypeptide chains.

    Non-polypeptide chains (including DNA/RNA) are excluded before building
    the KD-tree; pairs may span different polypeptide chains in one model.
    Returns the true clashes (``overlap > defect_threshold``) and, when there
    is none, the single largest-overlap pair (``violates=False``) so that
    passing entries can still be ranked by their worst overlap.

    The last part measures the diameters of benzene rings (see
    :func:`_ring_diameter_pairs`) against :data:`RING_DIAMETER_MIN` instead
    of van der Waals radii: ``overlap = RING_DIAMETER_MIN - distance``.  The
    van der Waals scan skips these pairs, and their rows have
    ``clash_type="ring_diameter"`` and ``vdw_sum=RING_DIAMETER_MIN``.  With
    *early_stop*, a van der Waals violation returns before this part.
    """
    # ── Count and flatten atoms across polypeptide chains only ──
    chains = [chain for chain in entry.chains if chain.polypeptide]
    n_atoms = sum(chain.num_atoms for chain in chains)
    if n_atoms < 2:
        return []

    coords_arr = np.empty((n_atoms, 3), dtype=np.float64)
    atom_refs: list[tuple[ProteinChain, Atom, Residue] | None] = [None] * n_atoms

    idx = 0
    for chain in chains:
        for res in chain.residues:
            for atom_list in res.atoms.values():
                for atom in atom_list:
                    coords_arr[idx] = atom.coord
                    atom_refs[idx] = (chain, atom, res)
                    idx += 1

    excluded = _build_exclusion_set(chains)
    # Ring diameters are measured in the last part, against a fixed bound.
    ring_pairs = _ring_diameter_pairs(chains)
    excluded.update(_pair_key(a.serial, b.serial) for _, _, a, b in ring_pairs)

    tree = cKDTree(coords_arr)
    pairs = tree.query_pairs(radius, output_type="ndarray")

    clashes: list[dict[str, str | float | int]] = []
    worst: tuple[float, dict[str, str | float | int]] | None = None  # (defect, row)
    for i, j in pairs:
        serial_i = atom_refs[i][1].serial
        serial_j = atom_refs[j][1].serial

        if _pair_key(serial_i, serial_j) in excluded:
            continue

        chain_i, atom_i, res_i = atom_refs[i]
        chain_j, atom_j, res_j = atom_refs[j]

        if not _alt_loc_compatible(atom_i.alt_loc, atom_j.alt_loc):
            continue
        if chain_i.model_id != chain_j.model_id:
            continue

        e1, e2 = atom_i.element, atom_j.element
        r1 = ATOMIC_RADII.get(e1, 1.0)
        r2 = ATOMIC_RADII.get(e2, 1.0)
        vdw_sum = r1 + r2

        dist = float(np.linalg.norm(atom_i.coord - atom_j.coord))
        defect = vdw_sum - dist

        if defect > defect_threshold:
            if early_stop:
                return [
                    _clash_row(
                        entry,
                        chain_i,
                        atom_i,
                        res_i,
                        chain_j,
                        atom_j,
                        res_j,
                        dist,
                        vdw_sum,
                        defect,
                        violates=True,
                    )
                ]
            clashes.append(
                _clash_row(
                    entry,
                    chain_i,
                    atom_i,
                    res_i,
                    chain_j,
                    atom_j,
                    res_j,
                    dist,
                    vdw_sum,
                    defect,
                    violates=True,
                )
            )

        if worst is None or defect > worst[0]:
            worst = (
                defect,
                _clash_row(
                    entry,
                    chain_i,
                    atom_i,
                    res_i,
                    chain_j,
                    atom_j,
                    res_j,
                    dist,
                    vdw_sum,
                    defect,
                    violates=False,
                ),
            )

    # ── Last part: benzene-ring diameters against RING_DIAMETER_MIN ──
    for chain, res, atom_i, atom_j in ring_pairs:
        dist = float(np.linalg.norm(atom_i.coord - atom_j.coord))
        overlap = RING_DIAMETER_MIN - dist

        if overlap > defect_threshold:
            row = _clash_row(
                entry,
                chain,
                atom_i,
                res,
                chain,
                atom_j,
                res,
                dist,
                RING_DIAMETER_MIN,
                overlap,
                violates=True,
                clash_type="ring_diameter",
            )
            if early_stop:
                return [row]
            clashes.append(row)

        if worst is None or overlap > worst[0]:
            worst = (
                overlap,
                _clash_row(
                    entry,
                    chain,
                    atom_i,
                    res,
                    chain,
                    atom_j,
                    res,
                    dist,
                    RING_DIAMETER_MIN,
                    overlap,
                    violates=False,
                    clash_type="ring_diameter",
                ),
            )

    if clashes:
        return clashes
    return [worst[1]] if worst is not None else []


def _detect_clashes_entry(
    entry_id: str,
    radius: float = 4.0,
    defect_threshold: float = 0.4,
    early_stop: bool = True,
) -> list[dict[str, str | float | int]]:
    """Return nonbonded clash records between polypeptide atoms (loads CIF)."""
    try:
        entry = ProteinEntry.from_cif(entry_id, detect_bonds_flag=True)
    except Exception:
        return []
    return _detect_clashes_on_entry(
        entry,
        radius=radius,
        defect_threshold=defect_threshold,
        early_stop=early_stop,
    )


# ==================================================================
#  Public API — individual stage functions  (each → DataFrame)
# ==================================================================


def _pmap(func: Callable, args: list[Any], n_jobs: int | None = None):  # pyright: ignore[reportMissingTypeArgument]
    """Parallel map helper."""
    n_procs = n_jobs or mp.cpu_count()
    with mp.Pool(n_procs) as pool:
        return pool.starmap(func, args)


def _rows_to_pass_ids(
    all_results: list[tuple[str, list[dict[str, str | float | int]]]],
    entry_ids: list[str],
) -> list[str]:
    """Return entry IDs whose rows contain **no** violating record.

    Non-violating rows are largest-measurement keeper rows (``violates=False``)
    returned for passing entries, so emptiness is no longer the pass test.
    """
    failed: set[str] = {
        eid for eid, rows in all_results if any(r.get("violates", True) for r in rows)
    }
    return [eid for eid in entry_ids if eid not in failed]


def filter_backbone(
    entry_ids: list[str],
    n_sigma: float = 5.0,
    n_jobs: int | None = None,
    early_stop: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    """Stage 1 — backbone bond-length and angle outliers.

    Backbone bonds are those where **both** atoms are in ``{N, CA, C}``
    (intra-residue N–CA, CA–C; inter-residue peptide C–N). Backbone
    angles are 2-hop paths where **all three** atoms (A, B, C) are in
    ``{N, CA, C}`` are checked (e.g. N–CA–C, CA–C–N, C–N–CA).

    :param entry_ids: PDB IDs to process.
    :param n_sigma: A bond/angle is an outlier when its z-score magnitude
        exceeds this value. Default ``5.0``.
    :param n_jobs: Number of parallel workers. Defaults to all available CPUs.
    :param early_stop: If ``True``, stop scanning an entry as soon as the first
        outlier is found (faster when only a pass/fail verdict is needed).
        A scan with no outlier still runs to completion to find the largest.
        Default ``True``.
    :return: A pair ``(outliers_df, pass_ids)`` where *outliers_df* has one row
        per outlier bond/angle (with ``mean``, ``std`` and ``z_score`` columns
        alongside the identifying atoms) and *pass_ids* lists the entry IDs
        whose **every** chain is free of backbone outliers.  Every row carries
        a ``violates`` bool; passing entries contribute the single
        largest-``|z|`` measurement with ``violates=False``.
    """
    results = _pmap(
        _collect_entry_backbone_outliers,
        [(eid, n_sigma, early_stop) for eid in entry_ids],
        n_jobs,
    )
    all_rows: list[dict[str, str | float | int]] = []
    for _, rows in results:
        all_rows.extend(rows)
    return pd.DataFrame(all_rows), _rows_to_pass_ids(results, entry_ids)


def filter_nonbackbone(
    entry_ids: list[str],
    n_sigma: float = 5.0,
    n_jobs: int | None = None,
    early_stop: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    """Stage 2 — non-backbone (side-chain) outliers.

    Checks non-backbone bonds (e.g. C=O, Cα–Cβ) and any 2-hop angle that
    involves at least one side-chain or carbonyl-oxygen atom (e.g. N–CA–CB,
    CA–C=O, CA–CB–CG).

    :param entry_ids: PDB IDs to process (typically the survivors of Stage 1).
    :param n_sigma: A bond/angle is an outlier when its z-score magnitude
        exceeds this value. Default ``5.0``.
    :param n_jobs: Number of parallel workers. Defaults to all available CPUs.
    :param early_stop: If ``True``, stop scanning an entry as soon as the first
        outlier is found. A scan with no outlier still runs to completion to
        find the largest. Default ``True``.
    :return: A pair ``(outliers_df, pass_ids)`` where *outliers_df* has one row
        per outlier side-chain bond/angle and *pass_ids* lists the entry IDs
        whose **every** chain is free of side-chain outliers.  Every row
        carries a ``violates`` bool; passing entries contribute the single
        largest-``|z|`` measurement with ``violates=False``.
    """
    results = _pmap(
        _collect_entry_sidechain_outliers,
        [(eid, n_sigma, early_stop) for eid in entry_ids],
        n_jobs,
    )
    all_rows: list[dict[str, str | float | int]] = []
    for _, rows in results:
        all_rows.extend(rows)
    return pd.DataFrame(all_rows), _rows_to_pass_ids(results, entry_ids)


def detect_atomic_clashes(
    entry_ids: list[str],
    radius: float = 4.0,
    defect_threshold: float = 0.0,
    n_jobs: int | None = None,
    early_stop: bool = True,
) -> pd.DataFrame:
    """Stage 3 — nonbonded clash detection across all polypeptide chains.

    Both atoms must belong to polypeptide chains; DNA/RNA and other
    non-polypeptide chains are ignored.  Pairs whose graph distance is ≤ 2
    (bonded or angle-constrained) are excluded.  The remaining pairs within
    *radius* Å are checked for van der Waals overlap:
    *overlap* = vdw_sum − distance > *defect_threshold*.  Last, the diameters
    of benzene rings (opposite atoms of an aromatic six-membered ring, e.g.
    CG–CZ of a Phe) are checked against :data:`RING_DIAMETER_MIN` instead:
    *overlap* = RING_DIAMETER_MIN − distance, in rows with
    ``clash_type="ring_diameter"``.

    :param entry_ids: PDB IDs to process (typically the survivors of Stages
        1–2).
    :param radius: KD-tree search radius in Angstrom.
    :param defect_threshold: Minimum vdW overlap to report (``0.0`` for a
        clashscore‑0 subset).
    :param n_jobs: Number of parallel workers.
    :return: One row per detected nonbonded clash.  Every row carries a
        ``violates`` bool; when an entry has no clash beyond
        *defect_threshold*, its single deepest vdW overlap is returned with
        ``violates=False``.
    """
    results = _pmap(
        _detect_clashes_entry,
        [(eid, radius, defect_threshold, early_stop) for eid in entry_ids],
        n_jobs,
    )
    all_clashes: list[dict[str, str | float | int]] = []
    for clashes in results:
        all_clashes.extend(clashes)
    return pd.DataFrame(all_clashes)


# ==================================================================
#  Full pipeline
# ==================================================================


def run_pipeline(
    entry_ids: list[str],
    n_sigma: float = 5.0,
    clash_radius: float = 4.0,
    defect_threshold: float = 0.4,
    n_jobs: int | None = None,
    early_stop: bool = True,
) -> dict[str, list[str] | pd.DataFrame]:
    """Run all stages and return DataFrames plus passing-ID lists.

    All stages are computed in a **single** CIF load per entry inside one
    persistent process pool, so this is far cheaper than calling
    :func:`filter_backbone`, :func:`filter_nonbackbone` and
    :func:`detect_atomic_clashes` separately.

    :param entry_ids: PDB IDs to process.
    :param n_sigma: Outlier z-score threshold for Stages 1–2. Default ``5.0``.
    :param clash_radius: KD-tree search radius (Å) for Stage 3 clash detection.
        Default ``4.0``.
    :param defect_threshold: Minimum van-der-Waals overlap to report a clash.
        Default ``0.4``.
    :param n_jobs: Number of parallel workers. Defaults to all available CPUs.
    :param early_stop: If ``True``, stop scanning each entry as soon as its
        first outlier is found. A scan with no outlier still runs to
        completion to find the largest. Default ``True``.
    :return: Dict with keys:

        - ``backbone_outliers`` / ``sidechain_outliers`` —
          :class:`pandas.DataFrame` of outlier records for each geometry stage.
          Every row carries a ``violates`` bool; entries that pass a stage
          contribute the single largest-``|z|`` measurement of that stage with
          ``violates=False``.
        - ``backbone_pass_ids`` / ``sidechain_pass_ids`` — entries that
          survived that cumulative stage (no violating row).
        - ``distant_clashes`` — :class:`pandas.DataFrame` of nonbonded clash
          records, with the same ``violates`` convention.
    """
    n_procs = n_jobs or mp.cpu_count()
    args = [
        (eid, n_sigma, early_stop, clash_radius, defect_threshold) for eid in entry_ids
    ]
    with mp.Pool(n_procs) as pool:
        results = pool.starmap(_process_entry_all_stages, args)

    bb_rows: list[dict[str, str | float | int]] = []
    side_rows: list[dict[str, str | float | int]] = []
    distant_rows: list[dict[str, str | float | int]] = []
    bb_fail: set[str] = set()
    side_fail: set[str] = set()

    for eid, r1, r2, r3, _stats in results:
        if any(r.get("violates", True) for r in r1):
            bb_fail.add(eid)
        if any(r.get("violates", True) for r in r2):
            side_fail.add(eid)
        bb_rows.extend(r1)
        side_rows.extend(r2)
        if r3:
            distant_rows.extend(r3)

    s1_pass = [eid for eid in entry_ids if eid not in bb_fail]
    s2_pass = [eid for eid in s1_pass if eid not in side_fail]

    return {
        "backbone_outliers": pd.DataFrame(bb_rows),
        "backbone_pass_ids": s1_pass,
        "sidechain_outliers": pd.DataFrame(side_rows),
        "sidechain_pass_ids": s2_pass,
        "distant_clashes": pd.DataFrame(distant_rows),
    }
