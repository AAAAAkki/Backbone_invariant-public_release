"""Invariant computation.

The **Backbone Rigid Invariant** (BRI) is a set of per-residue numbers that
describe the 3D shape of a protein backbone *independently of how the whole
structure is positioned or oriented in space*. Unlike a root-mean-square-deviation
comparison, BRI needs no prior superposition: two residues with the same BRI
have the same backbone geometry.

Each residue contributes 12 coordinate-based values (the columns in
:data:`BRI_COLUMNS`) that locate the backbone atoms (N, Cα, C) of the
*current* and *next* residue in a local frame anchored on the current residue.

From the backbone geometry one can also derive the **Length Angle Invariant**
(LAI) — bond lengths, bond angles, and torsion angles (columns in
:data:`LAI_COLUMNS`) — which :func:`get_invariant` computes from the
coordinates of the backbone atoms.

The most convenient entry point is :meth:`ProteinChain.get_invariant
<bri.structure.ProteinChain.get_invariant>`, which loads the chain and returns a
ready-to-use :class:`~pandas.DataFrame`. The lower-level :func:`get_invariant`
operates directly on an atom-coordinate DataFrame and is useful when the data
does not originate from a :class:`~bri.structure.ProteinChain`::

    >>> from bri.structure import ProteinChain
    >>> chain = ProteinChain.from_cif("1hho", model_id=1, chain_id="A")
    >>> bri = chain.get_invariant()                       # 12 BRI columns + metadata
    >>> lai = chain.get_invariant(invariant_type="lai")   # bond/torsion angles instead

.. seealso::

   :mod:`bri.structure` — the protein data model and the high-level
   :meth:`ProteinChain.get_invariant <bri.structure.ProteinChain.get_invariant>`
   method.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

from .base.math_base import (
    FloatArray,
    get_angle,
    get_dihedral_angle,
    get_third_side_length,
    in_frames,
    local_frames,
    vector_round,
)
from .structure.util import ONE_LETTER_CODES

#: Names of the backbone atoms that the invariants are computed from.
BACKBONE_ATOM_NAMES: tuple[str, ...] = ("N", "CA", "C")


def _first_items(items: list[int], shown: int = 5) -> str:
    """The first *shown* items, comma-separated, then "..." if there are more."""
    text = ", ".join(str(item) for item in items[:shown])
    return text + (", ..." if len(items) > shown else "")


BTP_ATTR = [
    "|C-N-A|",
    "|N-A-C|",
    "|A-C-N|",
    "TP(NA)_x",
    "TP(NA)_y",
    "TP(AC)_x",
    "TP(AC)_y",
    "TP(CN)_x",
    "TP(CN)_y",
]

#: Type alias for invariant types. ``"bri"`` selects the 12 coordinate-based
#: Backbone Rigid Invariant columns (:data:`BRI_COLUMNS_FULL`); ``"lai"`` selects
#: the Length Angle Invariant columns (:data:`LAI_COLUMNS`) of bond lengths, bond
#: angles, and torsion angles; ``"all"`` selects both, BRI first.
InvariantType = Literal["bri", "lai", "all"]

#: Metadata columns always included alongside BRI or LAI values. They identify
#: which chain and residue each row belongs to.
INVARIANT_META_COLUMNS = [
    "model_id",
    "chain_id",
    "residue_id",
    "residue_label",
    "chain_length",
]

#: Columns of the **Backbone Rigid Invariant** (BRI) — the 12 coordinate-based
#: values describing relative backbone atom positions in a per-residue local
#: frame. ``N``, ``A``, ``C`` denote the nitrogen, Cα, and carbonyl carbon;
#: a leading atom pair such as ``x(AN)`` is an intra-residue projected distance.
BRI_COLUMNS_FULL = [
    "x(AN)",
    "x(AC)",
    "y(AC)",
    "x(N)",
    "y(N)",
    "z(N)",
    "x(A)",
    "y(A)",
    "z(A)",
    "x(C)",
    "y(C)",
    "z(C)",
]

#: BRI columns used for structural comparison. The first three columns of
#: :data:`~bri.invariant.BRI_COLUMNS` (the intra-residue projected distances
#: ``x(AN)``, ``x(AC)``, ``y(AC)``) are local-only and excluded; the remaining
#: nine inter-residue coordinates carry the comparative backbone geometry.
BRI_COLUMNS = BRI_COLUMNS_FULL[3:]

#: Columns of the **Length Angle Invariant** (LAI) — bond lengths (Å), bond
#: angles (degrees), and torsion angles (degrees), which :func:`get_invariant`
#: computes from the coordinates of the backbone atoms. ``N``, ``A``, ``C``
#: denote the N–Cα, Cα–C, and peptide C–N bonds respectively.
LAI_COLUMNS = [
    "length(N)",
    "length(A)",
    "length(C)",
    "angle(N)",
    "angle(A)",
    "angle(C)",
    "tau(NA)",
    "tau(AC)",
    "tau(CN)",
]


def get_invariant(chain: pd.DataFrame, angle: bool = False) -> pd.DataFrame:
    """Compute the Backbone Rigid Invariant (BRI) of a single chain.

    This is the core computation. It takes an atom-coordinate DataFrame for one
    protein chain and returns a per-residue table of the 12 coordinate-based
    BRI values (:data:`BRI_COLUMNS`) plus the three bond-length columns, with
    identifying metadata (``model_id``, ``chain_id``, ``residue_id``,
    ``residue_label``, ``chain_length``). The BRI values and bond lengths are
    rounded to 3 decimals, the angles to 2.

    Most users should call the higher-level
    :meth:`ProteinChain.get_invariant <bri.structure.ProteinChain.get_invariant>`
    instead, which loads and validates the chain for you. Use this function
    directly only when the coordinates do not come from a
    :class:`~bri.structure.ProteinChain`.

    :param chain: A DataFrame representing one chain's backbone atoms, with at
        least the columns ``model_id``, ``chain_id``, ``residue_id``,
        ``residue_label``, ``atom`` (one of ``"N"``, ``"CA"``, ``"C"``) and the
        Cartesian coordinates ``x``, ``y``, ``z``. Such a DataFrame is produced
        by :meth:`ProteinChain.to_dataframe <bri.structure.ProteinChain.to_dataframe>`.
    :param angle: If ``True``, also add the bond-angle and torsion-angle
        columns of the Length Angle Invariant (:data:`LAI_COLUMNS`), computed
        from the coordinates like the bond lengths. Default ``False``.
    :return: One row per residue with the BRI columns, bond lengths, and (if
        ``angle=True``) the LAI angle columns. Empty if *chain* is empty.
        *chain* itself is not modified.
    :raises ValueError: A column is missing; a residue has more than one N,
        CA or C atom (alternate locations, which invariants do not handle);
        or the chain has no N, CA or C atom at all (e.g. a CA-only model).
    """
    if chain.empty:
        return pd.DataFrame()

    required = [
        "model_id",
        "chain_id",
        "residue_id",
        "residue_label",
        "atom",
        "x",
        "y",
        "z",
    ]
    missing = [column for column in required if column not in chain.columns]
    if missing:
        raise ValueError(f"Missing columns for the invariant: {', '.join(missing)}")
    # The backbone rows, as a copy: the caller's frame is not modified.
    chain = chain.loc[chain["atom"].isin(BACKBONE_ATOM_NAMES), required].copy()
    where = (
        f"chain {chain['chain_id'].iloc[0]} (model {chain['model_id'].iloc[0]})"
        if len(chain)
        else "the chain"
    )
    repeated = chain.duplicated(
        ["model_id", "chain_id", "residue_id", "atom"], keep=False
    )
    if repeated.any():
        residues = sorted(set(chain.loc[repeated, "residue_id"].tolist()))
        raise ValueError(
            f"Backbone atoms of {where} have alternate locations in residue(s) "
            + f"{_first_items(residues)}; invariants need one position per N, CA "
            + "and C atom."
        )
    absent = [name for name in BACKBONE_ATOM_NAMES if not chain["atom"].eq(name).any()]
    if absent:
        raise ValueError(
            f"No {', '.join(absent)} atoms in {where}; invariants need the N, CA "
            + "and C atoms of the backbone."
        )

    # One row per residue: its metadata and the coordinates of N, CA and C.
    chain["residue_label"] = chain["residue_label"].map(ONE_LETTER_CODES)
    chain["atom"] = chain["atom"].map({"CA": "A", "N": "N", "C": "C"})
    residue_table = chain.pivot(
        index=["model_id", "chain_id", "residue_id", "residue_label"],
        columns=["atom"],
        values=["x", "y", "z"],
    ).reset_index()
    residue_table.columns = [
        f"{col[0]}({col[1]})" if col[1] else col[0] for col in residue_table.columns
    ]
    residue_table = residue_table.sort_values("residue_id").reset_index(drop=True)
    xyz = residue_table.loc[:, _COORDINATE_COLUMNS].to_numpy(dtype=float)
    xyz = xyz.reshape(-1, 3, 3)

    meta = residue_table.loc[:, ["model_id", "chain_id", "residue_id", "residue_label"]]
    bri = pd.DataFrame(_bri_values(xyz), columns=BRI_COLUMNS_FULL)
    invariant = pd.concat([meta, bri], axis=1)
    lai = _lai_values(xyz)
    for name in LAI_COLUMNS[:3]:  # the bond lengths
        invariant[name] = lai[name]
    invariant["chain_length"] = len(invariant)
    if angle:
        for name in LAI_COLUMNS[3:]:  # the bond and torsion angles
            invariant[name] = lai[name]
    return invariant


#: Coordinate columns of the residue table, in the order of the ``(n, 3, 3)``
#: coordinate array: N, CA, C, each with x, y, z.
_COORDINATE_COLUMNS = [f"{axis}({atom})" for atom in ("N", "A", "C") for axis in "xyz"]


def _bri_values(xyz: FloatArray) -> FloatArray:
    """The 12 columns of :data:`BRI_COLUMNS_FULL` of every residue.

    ``x(AN)``, ``x(AC)`` and ``y(AC)`` place N and C of a residue in its own
    frame. The other nine place the bonds C(i-1)→N(i), N(i)→CA(i) and
    CA(i)→C(i) in the frame of the residue before; the first residue, which
    has none, places N, CA and C relative to its CA in its own frame.

    :param xyz: Coordinates of N, CA and C of every residue, ``(n, 3, 3)``.
    :return: An ``(n, 12)`` array, rounded to 3 decimals.
    """
    n_atom, ca, c_atom = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    frames = local_frames(ca, n_atom, c_atom)
    own_n = in_frames(n_atom - ca, frames)
    own_c = in_frames(c_atom - ca, frames)
    values = np.empty((len(xyz), 12))
    values[:, 0] = own_n[:, 0]
    values[:, 1:3] = own_c[:, :2]
    values[0, 3:6] = own_n[0]
    values[0, 6:9] = in_frames((ca - ca)[:1], frames[:1])[0]
    values[0, 9:12] = own_c[0]
    before = frames[:-1]
    values[1:, 3:6] = in_frames(n_atom[1:] - c_atom[:-1], before)
    values[1:, 6:9] = in_frames(ca[1:] - n_atom[1:], before)
    values[1:, 9:12] = in_frames(c_atom[1:] - ca[1:], before)
    return np.around(values, 3)


def _lai_values(xyz: FloatArray) -> dict[str, FloatArray]:
    """The :data:`LAI_COLUMNS` of every residue, from the coordinates.

    - ``length(N)``, ``length(A)``, ``length(C)``: the bonds C(i-1)–N(i),
      N(i)–CA(i) and CA(i)–C(i), in Å, rounded to 3 decimals.
    - ``angle(N)``, ``angle(A)``, ``angle(C)``: the bond angles
      C(i-1)–N(i)–CA(i), N(i)–CA(i)–C(i) and CA(i)–C(i)–N(i+1).
    - ``tau(NA)``, ``tau(AC)``, ``tau(CN)``: the torsion angles φ
      (C(i-1)–N(i)–CA(i)–C(i)), ψ (N(i)–CA(i)–C(i)–N(i+1)) and ω
      (CA(i)–C(i)–N(i+1)–CA(i+1)).

    Angles are in degrees, rounded to 2 decimals. Values that need the
    residue before the first or after the last are NaN.

    :param xyz: Coordinates of N, CA and C of every residue, ``(n, 3, 3)``.
    """
    n_atom, ca, c_atom = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    none = np.full((1, 3), np.nan)
    c_before = np.vstack([none, c_atom[:-1]])
    n_after = np.vstack([n_atom[1:], none])
    ca_after = np.vstack([ca[1:], none])
    peptide_before = n_atom - c_before  # C(i-1) -> N(i)
    n_ca = ca - n_atom
    ca_c = c_atom - ca
    peptide_after = n_after - c_atom  # C(i) -> N(i+1)
    lengths = {
        "length(N)": np.linalg.norm(peptide_before, axis=1),
        "length(A)": np.linalg.norm(n_ca, axis=1),
        "length(C)": np.linalg.norm(ca_c, axis=1),
    }
    angles = {
        "angle(N)": get_angle(-peptide_before, n_ca),
        "angle(A)": get_angle(-n_ca, ca_c),
        "angle(C)": get_angle(-ca_c, peptide_after),
        "tau(NA)": get_dihedral_angle(peptide_before, n_ca, ca_c),
        "tau(AC)": get_dihedral_angle(n_ca, ca_c, peptide_after),
        "tau(CN)": get_dihedral_angle(ca_c, peptide_after, ca_after - n_after),
    }
    rounded = {name: np.around(values, 3) for name, values in lengths.items()}
    rounded |= {name: np.around(values, 2) for name, values in angles.items()}
    return rounded


def get_invariant_summary(
    invariant: pd.DataFrame, bond_length: bool = True, min_and_max: bool = False
) -> pd.DataFrame:
    """Summarise a chain's BRI by its average and spread per column.

    Collapses a per-residue BRI DataFrame into a single one-row fingerprint of
    the chain: for every invariant column it reports the mean
    (``<col>_mean``) and the standard deviation (``<col>_dev``), and optionally
    the minimum and maximum (``<col>_min``, ``<col>_max``). A ``chain_length``
    column records the number of residues.

    The standard deviation is a useful flexibility indicator: small values
    mean the corresponding backbone geometry is repeated along the chain
    (typical of regular secondary structure), large values mean it varies
    (loops, turns).

    :param invariant: A BRI DataFrame for one chain (e.g. from
        :meth:`ProteinChain.get_invariant <bri.structure.ProteinChain.get_invariant>`).
    :param bond_length: Whether the input includes the bond-length columns
        (``length(N)``, ``length(A)``, ``length(C)``). Default ``True`` — set
        to ``False`` when the DataFrame was produced with ``angle=False``.
    :param min_and_max: If ``True``, also append ``<col>_min`` and
        ``<col>_max`` columns. Default ``False``.
    :return: One-row summary whose ``chain_length`` column gives the residue
        count.
    """
    columns = BRI_COLUMNS_FULL
    if bond_length:
        columns = BRI_COLUMNS_FULL + [
            "length(N)",
            "length(A)",
            "length(C)",
        ]
    invariant_data = invariant[columns].values.astype("float64")

    mean = vector_round(np.average(invariant_data[1:, 3:12], axis=0))
    dev = vector_round(np.std(invariant_data[1:, 3:12], axis=0))
    weak_mean = vector_round(np.average(invariant_data[:, 2:5], axis=0))
    weak_dev = vector_round(np.std(invariant_data[:, 2:5], axis=0))
    res = np.hstack((weak_mean, mean, weak_dev, dev)).reshape(1, -1)

    if bond_length:
        length_mean = np.average(invariant_data[:, 13:15], axis=0)
        length_mean = vector_round(
            np.hstack((np.average(invariant_data[1:, 12], axis=0), length_mean))
        )
        length_dev = np.std(invariant_data[:, 13:15], axis=0)
        length_dev = vector_round(
            np.hstack((np.std(invariant_data[1:, 12], axis=0), length_dev))
        )
        res = np.hstack(
            (weak_mean, mean, length_mean, weak_dev, dev, length_dev)
        ).reshape(1, -1)

    res_col = [col + "_mean" for col in columns] + [col + "_dev" for col in columns]

    if min_and_max:
        invariant_min = np.min(invariant_data[1:, 3:12], axis=0)
        invariant_max = np.max(invariant_data[1:, 3:12], axis=0)
        weak_invariant_min = np.min(invariant_data[:, 2:5], axis=0)
        weak_invariant_max = np.max(invariant_data[:, 2:5], axis=0)
        res = np.hstack(
            (res, weak_invariant_min, invariant_min, weak_invariant_max, invariant_max)
        ).reshape(1, -1)
        res_col = (
            res_col
            + [col + "_min" for col in columns]
            + [col + "_max" for col in columns]
        )

    summary = pd.DataFrame(data=res, columns=res_col)
    summary["chain_length"] = len(invariant)
    return summary
