# -*- coding = utf-8 -*-
# @File: invariant_compare_test.PY

"""Tests for :mod:`bri.invariant_compare`, on local files only."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from bri.invariant import BRI_COLUMNS
from bri.invariant_compare import (
    coordinate_value_reshape,
    get_e_lipschitz_constant,
    get_theo_lipschitz_constant,
    group_invariant_compare,
    neighbour_distance_search_ckdtree,
    neighbour_distance_search_RMSD,
)
from bri.structure import ProteinChain, ProteinEntry

test_data_directory = Path(__file__).parent / "test_data"

GROUND_TRUTH: dict[str, Any] = {
    # BRI of 2K4P models: x = models 1-3, y = models 18-20 (chain A, 65
    # residues each).
    "x_models": [1, 2, 3],
    "y_models": [18, 19, 20],
    # Pairs of models when x is compared with itself.
    "self_pairs": [(1, 2), (1, 3), (2, 3)],
    # Coordinate perturbation (Å) for the Lipschitz constants of 1HHO A.
    "perturbation": 0.1,
}


@pytest.fixture(scope="module")
def nmr() -> pd.DataFrame:
    """BRI of all 20 models of 2K4P, with ``pdb_id``."""
    return ProteinEntry.load(test_data_directory / "2k4p.pdb").get_entry_invariant()


def _models(nmr: pd.DataFrame, models: list[int]) -> pd.DataFrame:
    return nmr.loc[nmr["model_id"].isin(models), :].reset_index(drop=True)


def _distance(nmr: pd.DataFrame, first: int, second: int) -> float:
    """L-infinity BRI distance of two models, computed directly."""
    a = nmr.loc[nmr["model_id"] == first, BRI_COLUMNS].to_numpy(float)
    b = nmr.loc[nmr["model_id"] == second, BRI_COLUMNS].to_numpy(float)
    return float(np.abs(np.nan_to_num(a) - np.nan_to_num(b)).max())


def test_x_against_y_labels_each_side_from_its_own_table(nmr: pd.DataFrame) -> None:
    """Index 1 of a pair is a chain of x, index 2 a chain of y."""
    x = _models(nmr, GROUND_TRUTH["x_models"])
    y = _models(nmr, GROUND_TRUTH["y_models"])

    pairs = group_invariant_compare(x, y, seq_compare=True)

    assert len(pairs) == len(x["model_id"].unique()) * len(y["model_id"].unique())
    assert set(pairs["model_id1"]) == set(GROUND_TRUTH["x_models"])
    assert set(pairs["model_id2"]) == set(GROUND_TRUTH["y_models"])
    for first, second, distance in zip(
        pairs["model_id1"], pairs["model_id2"], pairs["distance"]
    ):
        assert distance == pytest.approx(_distance(nmr, int(first), int(second)))
    assert (pairs["seq_diff"] == 0).all()


def test_x_against_itself_gives_each_pair_once(nmr: pd.DataFrame) -> None:
    x = _models(nmr, GROUND_TRUTH["x_models"])

    pairs = group_invariant_compare(x, metric="rms")

    assert (
        sorted(zip(pairs["model_id1"], pairs["model_id2"]))
        == GROUND_TRUTH["self_pairs"]
    )


def test_inputs_are_not_modified(nmr: pd.DataFrame) -> None:
    x = _models(nmr, GROUND_TRUTH["x_models"])
    y = _models(nmr, GROUND_TRUTH["y_models"])
    before_x, before_y = x.copy(), y.copy()

    _ = group_invariant_compare(x, y, seq_compare=True)
    target = y.loc[y["model_id"] == GROUND_TRUTH["y_models"][0], :]
    _ = neighbour_distance_search_ckdtree(target, x, seq_compare=True)
    _ = neighbour_distance_search_RMSD(target, x, seq_compare=True)

    pd.testing.assert_frame_equal(x, before_x)
    pd.testing.assert_frame_equal(y, before_y)


def test_rows_of_a_chain_need_not_be_together(nmr: pd.DataFrame) -> None:
    """Vectors are built per chain key, not from runs of rows."""
    x = _models(nmr, GROUND_TRUTH["x_models"])
    interleaved = x.sort_values(["residue_id", "model_id"], kind="stable")

    assert np.array_equal(
        coordinate_value_reshape(interleaved, 65), coordinate_value_reshape(x, 65)
    )
    with pytest.raises(ValueError, match="rows, not"):
        _ = coordinate_value_reshape(x.iloc[1:], 65)


def test_mixed_lengths_and_unknown_metrics(nmr: pd.DataFrame) -> None:
    x = _models(nmr, GROUND_TRUTH["x_models"])
    shorter = x[x["model_id"] == 1].iloc[:-1].assign(chain_length=64)

    assert group_invariant_compare(x, shorter).empty
    with pytest.raises(ValueError, match="metric"):
        _ = group_invariant_compare(x, metric="euclidean")


def test_one_reference_chain(nmr: pd.DataFrame) -> None:
    """A tree of one chain (k=1) works for searches and comparisons."""
    x = _models(nmr, GROUND_TRUTH["x_models"])
    one = _models(nmr, GROUND_TRUTH["y_models"][:1])

    pairs = group_invariant_compare(x, one)
    neighbours = neighbour_distance_search_ckdtree(one, x.iloc[:65])

    assert len(pairs) == 3 and len(neighbours) == 1


def test_lipschitz_constants() -> None:
    """The theoretical constant bounds the empirical one."""
    chain = ProteinChain.from_cif(str(test_data_directory / "1hho.cif"), 1, "A")
    perturbed = chain.clone()
    perturbed.perturb(GROUND_TRUTH["perturbation"], np.random.default_rng(0))

    theoretical = get_theo_lipschitz_constant(chain, perturbed)
    empirical = float(get_e_lipschitz_constant(chain, perturbed))

    assert np.isfinite(theoretical) and theoretical >= empirical > 0
