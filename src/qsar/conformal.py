"""Inductive conformal prediction for binary classification.

Conformal prediction converts a score into a *prediction set* with a finite-
sample coverage guarantee: for a nominal error rate alpha, the true label is in
the set at least 1 - alpha of the time. The guarantee needs only exchangeability
between calibration and test data — no distributional assumption, no belief that
the model is well specified.

Two variants are implemented because the difference matters on imbalanced data:

**Marginal.** One threshold from all calibration points. Coverage holds
*on average over both classes*, which on a 16%-positive assay it can satisfy by
covering the majority class well and the minority class badly. That is usually
the opposite of what a toxicity screen needs.

**Mondrian (class-conditional).** A separate threshold per class, so coverage
holds within each class. More conservative, and the honest choice when the
minority class is the one you care about.

The exchangeability requirement is also where conformal prediction meets the
scaffold split: under a scaffold split the test compounds are *not* exchangeable
with calibration compounds, so the guarantee is expected to degrade. This module
measures whether it does rather than assuming it holds.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _quantile_level(n: int, alpha: float) -> float:
    """The finite-sample corrected quantile level, ceil((n+1)(1-alpha))/n.

    The +1 is not a detail: without it coverage is below nominal at small
    calibration sizes, which is exactly where someone would want the guarantee.
    """
    return min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)


def calibrate_marginal(p_calib: np.ndarray, y_calib: np.ndarray, alpha: float) -> float:
    """Threshold on the nonconformity score 1 - p(true label)."""
    p_calib = np.asarray(p_calib, dtype=float)
    y_calib = np.asarray(y_calib, dtype=int)
    p_true = np.where(y_calib == 1, p_calib, 1 - p_calib)
    scores = 1.0 - p_true
    n = len(scores)
    return float(np.quantile(scores, _quantile_level(n, alpha), method="higher"))


def calibrate_mondrian(
    p_calib: np.ndarray, y_calib: np.ndarray, alpha: float
) -> dict[int, float]:
    """One threshold per class."""
    p_calib = np.asarray(p_calib, dtype=float)
    y_calib = np.asarray(y_calib, dtype=int)
    out = {}
    for cls in (0, 1):
        m = y_calib == cls
        if m.sum() == 0:
            out[cls] = 1.0
            continue
        p_true = p_calib[m] if cls == 1 else 1 - p_calib[m]
        scores = 1.0 - p_true
        out[cls] = float(np.quantile(scores, _quantile_level(int(m.sum()), alpha), method="higher"))
    return out


def predict_sets(p_test: np.ndarray, thresholds) -> np.ndarray:
    """Boolean (n, 2) matrix: is class k in the prediction set?

    ``thresholds`` is a float (marginal) or a {class: float} dict (Mondrian).
    """
    p_test = np.asarray(p_test, dtype=float)
    p_class = np.column_stack([1 - p_test, p_test])
    if isinstance(thresholds, dict):
        q = np.array([thresholds[0], thresholds[1]])
    else:
        q = np.array([thresholds, thresholds])
    return (1.0 - p_class) <= q[None, :]


def evaluate_sets(sets: np.ndarray, y_test: np.ndarray) -> dict:
    """Coverage and set-size summary, overall and per class.

    ``empty`` sets are the useful signal: the model found the compound
    unconformable with either class, which is an abstention the conformal
    framework produces on its own.
    """
    y_test = np.asarray(y_test, dtype=int)
    covered = sets[np.arange(len(y_test)), y_test]
    size = sets.sum(axis=1)
    out = {
        "coverage": float(covered.mean()),
        "mean_set_size": float(size.mean()),
        "frac_singleton": float((size == 1).mean()),
        "frac_empty": float((size == 0).mean()),
        "frac_both": float((size == 2).mean()),
        "n": int(len(y_test)),
    }
    for cls in (0, 1):
        m = y_test == cls
        out[f"coverage_class{cls}"] = float(covered[m].mean()) if m.any() else np.nan
        out[f"n_class{cls}"] = int(m.sum())
    return out


def coverage_sweep(
    p_calib: np.ndarray,
    y_calib: np.ndarray,
    p_test: np.ndarray,
    y_test: np.ndarray,
    alphas=(0.05, 0.10, 0.15, 0.20, 0.30),
) -> pd.DataFrame:
    """Empirical coverage against nominal, for both conformal variants."""
    rows = []
    for alpha in alphas:
        for name, cal in (
            ("marginal", calibrate_marginal),
            ("mondrian", calibrate_mondrian),
        ):
            q = cal(p_calib, y_calib, alpha)
            ev = evaluate_sets(predict_sets(p_test, q), y_test)
            rows.append(
                {
                    "method": name,
                    "alpha": alpha,
                    "nominal_coverage": 1 - alpha,
                    **ev,
                    "coverage_gap": ev["coverage"] - (1 - alpha),
                }
            )
    return pd.DataFrame(rows)
