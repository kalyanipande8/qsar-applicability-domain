"""Tests for splits, conformal coverage, and the applicability domain.

The conformal tests are the important ones: a conformal implementation that is
subtly wrong still produces plausible-looking prediction sets, and the only way
to catch it is to check coverage against the guarantee on data where
exchangeability genuinely holds.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qsar.applicability import (  # noqa: E402
    ApplicabilityDomain,
    abstention_analysis,
    nearest_neighbour_similarity,
    tanimoto_similarity_matrix,
)
from qsar.conformal import (  # noqa: E402
    calibrate_marginal,
    calibrate_mondrian,
    evaluate_sets,
    predict_sets,
)
from qsar.data import murcko_scaffold  # noqa: E402
from qsar.splits import random_split, scaffold_overlap, scaffold_split  # noqa: E402


# --- scaffolds --------------------------------------------------------------


def test_murcko_scaffold_strips_side_chains():
    """Two analogues differing only in a substituent share a scaffold."""
    a = murcko_scaffold("CCCc1ccccc1C(=O)O")
    b = murcko_scaffold("CCCCCCc1ccccc1C(=O)N")
    assert a == b == "c1ccccc1"


def test_acyclic_molecules_have_an_empty_scaffold():
    """Documents a real degeneracy: acyclic compounds collapse to one group.

    On Tox21 this puts a quarter of the library into a single 'scaffold', which
    is why the scaffold split is lumpy. Pinned so the behaviour is not mistaken
    for a bug later.
    """
    assert murcko_scaffold("CCCCO") == ""


def test_unparseable_smiles_returns_none():
    assert murcko_scaffold("not_a_molecule[[[") is None


# --- splits -----------------------------------------------------------------


def test_splits_are_disjoint_and_complete():
    for split in (
        random_split(500, seed=0),
        scaffold_split(pd.Series([f"s{i % 40}" for i in range(500)]), seed=0),
    ):
        idx = np.concatenate([split["train"], split["calib"], split["test"]])
        assert len(idx) == len(np.unique(idx))
        assert set(idx) == set(range(500))


def test_scaffold_split_shares_no_scaffold_between_train_and_test():
    """The property that makes it a scaffold split at all."""
    scaffolds = pd.Series([f"s{i % 60}" for i in range(900)])
    split = scaffold_split(scaffolds, seed=1)
    ov = scaffold_overlap(scaffolds, split)
    assert ov["n_shared_scaffolds"] == 0
    assert ov["test_compounds_with_seen_scaffold"] == 0


def test_random_split_does_share_scaffolds():
    """The contrast that explains the inflated random-split score."""
    scaffolds = pd.Series([f"s{i % 20}" for i in range(900)])
    ov = scaffold_overlap(scaffolds, random_split(900, seed=2))
    assert ov["frac_test_with_seen_scaffold"] > 0.9


# --- Tanimoto ---------------------------------------------------------------


def test_tanimoto_of_identical_fingerprints_is_one():
    fp = np.array([[1, 0, 1, 1], [0, 1, 1, 0]], dtype=np.uint8)
    sim = tanimoto_similarity_matrix(fp, fp)
    assert np.allclose(np.diag(sim), 1.0)


def test_tanimoto_matches_the_definition():
    a = np.array([[1, 1, 0, 0]], dtype=np.uint8)
    b = np.array([[1, 0, 1, 0]], dtype=np.uint8)
    # intersection 1, union 3
    assert tanimoto_similarity_matrix(a, b)[0, 0] == pytest.approx(1 / 3)


def test_disjoint_fingerprints_have_zero_similarity():
    a = np.array([[1, 1, 0, 0]], dtype=np.uint8)
    b = np.array([[0, 0, 1, 1]], dtype=np.uint8)
    assert tanimoto_similarity_matrix(a, b)[0, 0] == pytest.approx(0.0)


def test_self_similarity_excludes_the_perfect_self_match():
    """Without the exclusion every training compound looks maximally in-domain."""
    rng = np.random.default_rng(0)
    fp = (rng.random((50, 64)) > 0.7).astype(np.uint8)
    with_self = nearest_neighbour_similarity(fp, fp, k=1, exclude_self=False)
    without = nearest_neighbour_similarity(fp, fp, k=1, exclude_self=True)
    assert np.allclose(with_self, 1.0)
    assert (without < 1.0).mean() > 0.9


# --- conformal prediction ---------------------------------------------------


def _exchangeable_problem(n=6000, seed=0):
    """A well-specified, exchangeable problem where the guarantee must hold."""
    rng = np.random.default_rng(seed)
    p_true = rng.uniform(0.02, 0.98, n)
    y = rng.binomial(1, p_true)
    return p_true, y


@pytest.mark.parametrize("alpha", [0.05, 0.10, 0.20])
def test_marginal_conformal_achieves_nominal_coverage(alpha):
    """The guarantee, checked. Coverage must be at least 1 - alpha."""
    p, y = _exchangeable_problem(seed=1)
    cal, test = slice(0, 3000), slice(3000, 6000)
    q = calibrate_marginal(p[cal], y[cal], alpha)
    ev = evaluate_sets(predict_sets(p[test], q), y[test])
    assert ev["coverage"] >= (1 - alpha) - 0.02
    assert ev["coverage"] <= (1 - alpha) + 0.04


@pytest.mark.parametrize("alpha", [0.05, 0.10, 0.20])
def test_mondrian_conformal_achieves_coverage_within_each_class(alpha):
    """Class-conditional coverage is what marginal conformal does not promise."""
    p, y = _exchangeable_problem(seed=2)
    cal, test = slice(0, 3000), slice(3000, 6000)
    q = calibrate_mondrian(p[cal], y[cal], alpha)
    ev = evaluate_sets(predict_sets(p[test], q), y[test])
    for cls in (0, 1):
        assert ev[f"coverage_class{cls}"] >= (1 - alpha) - 0.04


def test_marginal_conformal_undercovers_the_minority_class_when_imbalanced():
    """The failure Mondrian exists to fix, demonstrated rather than asserted."""
    rng = np.random.default_rng(3)
    n = 8000
    y = rng.binomial(1, 0.1, n)
    # an informative but imperfect score
    p = np.clip(0.1 + 0.55 * y + rng.normal(0, 0.22, n), 0.001, 0.999)
    cal, test = slice(0, 4000), slice(4000, n)
    marg = evaluate_sets(predict_sets(p[test], calibrate_marginal(p[cal], y[cal], 0.1)), y[test])
    mond = evaluate_sets(predict_sets(p[test], calibrate_mondrian(p[cal], y[cal], 0.1)), y[test])
    assert marg["coverage_class1"] < 0.9
    assert mond["coverage_class1"] > marg["coverage_class1"]


def test_smaller_alpha_gives_larger_prediction_sets():
    p, y = _exchangeable_problem(seed=4)
    cal, test = slice(0, 3000), slice(3000, 6000)
    sizes = [
        evaluate_sets(predict_sets(p[test], calibrate_marginal(p[cal], y[cal], a)), y[test])[
            "mean_set_size"
        ]
        for a in (0.3, 0.2, 0.1, 0.05)
    ]
    assert sizes == sorted(sizes)


def test_finite_sample_correction_is_applied():
    """Without the (n+1) correction, small calibration sets undercover."""
    from qsar.conformal import _quantile_level

    assert _quantile_level(10, 0.1) == pytest.approx(1.0)
    assert _quantile_level(100, 0.1) > 0.9
    assert _quantile_level(1000, 0.05) == pytest.approx(np.ceil(1001 * 0.95) / 1000)


# --- applicability domain ---------------------------------------------------


def test_domain_threshold_is_set_without_labels():
    """A domain fitted on labels would be circular."""
    rng = np.random.default_rng(5)
    fp = (rng.random((200, 128)) > 0.8).astype(np.uint8)
    ad = ApplicabilityDomain(k=5, percentile=10).fit(fp)
    assert ad.threshold_ is not None
    assert 0 <= ad.threshold_ <= 1


def test_compounds_unlike_training_fall_outside_the_domain():
    rng = np.random.default_rng(6)
    # training chemistry concentrated in the first half of the bit space
    train = np.zeros((200, 128), dtype=np.uint8)
    train[:, :64] = (rng.random((200, 64)) > 0.7).astype(np.uint8)
    far = np.zeros((50, 128), dtype=np.uint8)
    far[:, 64:] = (rng.random((50, 64)) > 0.7).astype(np.uint8)

    ad = ApplicabilityDomain(k=5, percentile=10).fit(train)
    assert ad.in_domain(train).mean() > 0.85
    assert ad.in_domain(far).mean() < 0.05


def test_abstention_analysis_reports_both_blocks_and_their_gaps():
    rng = np.random.default_rng(7)
    n = 600
    y = rng.binomial(1, 0.3, n)
    p = np.clip(0.3 + 0.4 * y + rng.normal(0, 0.2, n), 0.01, 0.99)
    sim = rng.uniform(0, 1, n)
    res = abstention_analysis(y, p, sim, threshold=0.5)
    assert res["retained_n"] + res["abstained_n"] == n
    for key in ("retained_accuracy", "abstained_accuracy", "accuracy_gain",
                "retained_balanced_accuracy", "retained_auroc"):
        assert key in res


def test_balanced_accuracy_is_reported_because_accuracy_tracks_prevalence():
    """Pins the reason the README does not judge the domain on accuracy alone.

    Two blocks with the same useless classifier but different prevalence get
    very different raw accuracies and the same balanced accuracy.
    """
    y = np.array([0] * 95 + [1] * 5)
    p = np.full(100, 0.01)  # predicts negative for everything
    sim = np.zeros(100)
    res = abstention_analysis(y, p, sim, threshold=-1.0)  # everything retained
    assert res["retained_accuracy"] == pytest.approx(0.95)
    assert res["retained_balanced_accuracy"] == pytest.approx(0.5)
