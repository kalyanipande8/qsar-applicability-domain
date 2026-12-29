"""Applicability domain and abstention.

A QSAR model returns a number for any molecule it is handed, including molecules
utterly unlike anything it was trained on. The applicability domain is the
region where that number means something; outside it the model should decline.

Implemented measure: **Tanimoto similarity to the k nearest training
compounds**, on Morgan fingerprints. This is the measure a medicinal chemist
would recognise, and unlike a descriptor-space distance it does not depend on
arbitrary scaling choices.

The threshold is set from the *training set's own* nearest-neighbour similarity
distribution — a percentile of it — so it adapts to how densely the training
chemistry is covered rather than being a magic constant. Thresholds like
"Tanimoto 0.3" copied between papers describe different fractions of chemical
space on different datasets.

Crucially, the threshold is chosen without looking at test labels. A domain
tuned to maximise retained accuracy on the test set is circular, and would turn
this from a usable method into a number that only exists in the paper.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score


def tanimoto_similarity_matrix(A: np.ndarray, B: np.ndarray, block: int = 512) -> np.ndarray:
    """Pairwise Tanimoto between two binary fingerprint matrices.

    Computed blockwise: the full matrix for this dataset is ~5,800 x 3,500
    floats, which is fine, but blocking keeps peak memory flat if the dataset
    grows.
    """
    A = A.astype(np.float32)
    B = B.astype(np.float32)
    b_sum = B.sum(axis=1)
    out = np.empty((A.shape[0], B.shape[0]), dtype=np.float32)
    for start in range(0, A.shape[0], block):
        chunk = A[start : start + block]
        inter = chunk @ B.T
        union = chunk.sum(axis=1)[:, None] + b_sum[None, :] - inter
        out[start : start + block] = np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)
    return out


def nearest_neighbour_similarity(
    fp_query: np.ndarray, fp_train: np.ndarray, k: int = 5, exclude_self: bool = False
) -> np.ndarray:
    """Mean Tanimoto to the k most similar training compounds."""
    sims = tanimoto_similarity_matrix(fp_query, fp_train)
    if exclude_self:
        # Used when the query set *is* the training set: the perfect self-match
        # would otherwise make every compound look well inside the domain.
        np.fill_diagonal(sims, -1.0)
    k = min(k, sims.shape[1])
    part = np.partition(sims, -k, axis=1)[:, -k:]
    return part.mean(axis=1)


class ApplicabilityDomain:
    """Tanimoto k-NN applicability domain with a training-derived threshold."""

    def __init__(self, k: int = 5, percentile: float = 10.0):
        self.k = k
        self.percentile = percentile
        self.fp_train_: np.ndarray | None = None
        self.threshold_: float | None = None
        self.train_similarity_: np.ndarray | None = None

    def fit(self, fp_train: np.ndarray) -> "ApplicabilityDomain":
        """Set the threshold at a percentile of training self-similarity.

        No labels are used. The domain is a statement about chemical space
        coverage, not about where the model happens to be accurate.
        """
        self.fp_train_ = fp_train
        self.train_similarity_ = nearest_neighbour_similarity(
            fp_train, fp_train, k=self.k, exclude_self=True
        )
        self.threshold_ = float(np.percentile(self.train_similarity_, self.percentile))
        return self

    def similarity(self, fp: np.ndarray) -> np.ndarray:
        if self.fp_train_ is None:
            raise RuntimeError("fit the applicability domain before using it")
        return nearest_neighbour_similarity(fp, self.fp_train_, k=self.k)

    def in_domain(self, fp: np.ndarray) -> np.ndarray:
        return self.similarity(fp) >= self.threshold_


def abstention_analysis(
    y: np.ndarray,
    p: np.ndarray,
    similarity: np.ndarray,
    threshold: float,
) -> dict:
    """Does the model actually do better on the compounds it kept?

    The test that matters. An applicability domain that does not separate
    accurate predictions from inaccurate ones is decoration, and reporting the
    retained accuracy alone would hide that.
    """
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    inside = similarity >= threshold
    pred = (p >= 0.5).astype(int)

    def _block(mask, label):
        if mask.sum() == 0:
            return {f"{label}_n": 0}
        yy, pp, dd = y[mask], p[mask], pred[mask]
        out = {
            f"{label}_n": int(mask.sum()),
            f"{label}_frac": float(mask.mean()),
            f"{label}_accuracy": float((dd == yy).mean()),
            f"{label}_pos_rate": float(yy.mean()),
            f"{label}_mean_similarity": float(similarity[mask].mean()),
            f"{label}_brier": float(np.mean((pp - yy) ** 2)),
        }
        # Balanced accuracy and AUROC are reported alongside raw accuracy
        # because raw accuracy on a 4-16% positive set is dominated by
        # prevalence: a block with fewer actives scores higher simply by
        # predicting "inactive" more often. Judging an applicability domain on
        # accuracy alone can therefore reverse the conclusion.
        out[f"{label}_balanced_accuracy"] = (
            float(balanced_accuracy_score(yy, dd)) if len(np.unique(yy)) == 2 else np.nan
        )
        out[f"{label}_auroc"] = (
            float(roc_auc_score(yy, pp)) if len(np.unique(yy)) == 2 else np.nan
        )
        return out

    res = {"threshold": float(threshold)}
    res.update(_block(inside, "retained"))
    res.update(_block(~inside, "abstained"))
    if res.get("retained_n", 0) and res.get("abstained_n", 0):
        res["accuracy_gain"] = res["retained_accuracy"] - res["abstained_accuracy"]
        res["brier_gain"] = res["abstained_brier"] - res["retained_brier"]
        for metric in ("auroc", "balanced_accuracy"):
            a, b = res.get(f"retained_{metric}"), res.get(f"abstained_{metric}")
            if a is not None and b is not None and not (np.isnan(a) or np.isnan(b)):
                res[f"{metric}_gain"] = a - b
    return res


def similarity_bin_table(
    y: np.ndarray, p: np.ndarray, similarity: np.ndarray, n_bins: int = 5
) -> pd.DataFrame:
    """Accuracy as a function of distance from the training set.

    More informative than a single in/out threshold: it shows whether
    performance decays smoothly with chemical distance, which is the premise the
    whole idea of an applicability domain rests on.
    """
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    pred = (p >= 0.5).astype(int)
    edges = np.unique(np.quantile(similarity, np.linspace(0, 1, n_bins + 1)))
    idx = np.clip(np.digitize(similarity, edges[1:-1], right=True), 0, len(edges) - 2)

    rows = []
    for b in range(len(edges) - 1):
        m = idx == b
        if m.sum() == 0:
            continue
        yy = y[m]
        rows.append(
            {
                "bin": b + 1,
                "similarity_low": float(edges[b]),
                "similarity_high": float(edges[b + 1]),
                "n": int(m.sum()),
                "mean_similarity": float(similarity[m].mean()),
                "accuracy": float((pred[m] == yy).mean()),
                "pos_rate": float(yy.mean()),
                "auroc": float(roc_auc_score(yy, p[m])) if len(np.unique(yy)) == 2 else np.nan,
                "brier": float(np.mean((p[m] - yy) ** 2)),
            }
        )
    return pd.DataFrame(rows)
