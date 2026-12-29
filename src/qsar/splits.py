"""Random and scaffold splits.

The contrast between these two is the headline measurement of this repository.

A **random split** puts analogues of the same chemical series on both sides of
the split. A model can then score well by recognising a scaffold it has already
seen, which is not the task anyone wants a QSAR model for — the question is
always "what does this do for a *new* series".

A **scaffold split** assigns whole Bemis-Murcko scaffolds to one side or the
other, so no test scaffold appears in training. Performance drops, and the drop
is the part of the random-split number that was never real.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd


def random_split(
    n: int, frac_train: float = 0.6, frac_calib: float = 0.2, seed: int = 0
) -> dict[str, np.ndarray]:
    """Shuffle indices into train / calibration / test."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_train = int(round(frac_train * n))
    n_calib = int(round(frac_calib * n))
    return {
        "train": np.sort(idx[:n_train]),
        "calib": np.sort(idx[n_train : n_train + n_calib]),
        "test": np.sort(idx[n_train + n_calib :]),
    }


def scaffold_split(
    scaffolds: pd.Series,
    frac_train: float = 0.6,
    frac_calib: float = 0.2,
    seed: int = 0,
    balanced: bool = True,
) -> dict[str, np.ndarray]:
    """Assign whole scaffold groups to train / calibration / test.

    The deterministic MoleculeNet convention sorts scaffold groups from largest
    to smallest and fills training first, which puts every singleton scaffold in
    the test set and makes the split maximally hard. ``balanced=True`` instead
    shuffles the groups, which is the fairer comparison against a random split
    of the same sizes: it isolates "no shared scaffolds" from "test set is all
    singletons". Both are available and the difference is reported.
    """
    groups: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(scaffolds):
        groups[s].append(i)

    sets = list(groups.values())
    if balanced:
        rng = np.random.default_rng(seed)
        rng.shuffle(sets)
    else:
        sets.sort(key=len, reverse=True)

    n = len(scaffolds)
    n_train, n_calib = frac_train * n, frac_calib * n
    train, calib, test = [], [], []
    for grp in sets:
        if len(train) + len(grp) <= n_train:
            train.extend(grp)
        elif len(calib) + len(grp) <= n_calib:
            calib.extend(grp)
        else:
            test.extend(grp)

    return {
        "train": np.sort(np.array(train, dtype=int)),
        "calib": np.sort(np.array(calib, dtype=int)),
        "test": np.sort(np.array(test, dtype=int)),
    }


def scaffold_overlap(scaffolds: pd.Series, split: dict[str, np.ndarray]) -> dict:
    """How much scaffold structure the split actually shares.

    Reported so the claim "no shared scaffolds" is verified rather than
    asserted, and so the random split's overlap is on the record as the
    mechanism behind its inflated score.
    """
    s = np.asarray(scaffolds)
    train_scaf = set(s[split["train"]])
    test_scaf = set(s[split["test"]])
    shared = train_scaf & test_scaf
    n_test_in_train = int(np.isin(s[split["test"]], list(train_scaf)).sum())
    return {
        "n_train_scaffolds": len(train_scaf),
        "n_test_scaffolds": len(test_scaf),
        "n_shared_scaffolds": len(shared),
        "test_compounds_with_seen_scaffold": n_test_in_train,
        "frac_test_with_seen_scaffold": n_test_in_train / max(len(split["test"]), 1),
    }
