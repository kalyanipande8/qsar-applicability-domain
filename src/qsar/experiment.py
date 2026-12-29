"""The three experiments: split comparison, conformal coverage, abstention."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    roc_auc_score,
)

from .applicability import (
    ApplicabilityDomain,
    abstention_analysis,
    similarity_bin_table,
)
from .conformal import coverage_sweep
from .data import DEFAULT_ENDPOINT, featurise, load_tox21
from .splits import random_split, scaffold_overlap, scaffold_split


def build_dataset(
    path="data/tox21.csv", endpoint: str = DEFAULT_ENDPOINT, cache: str | None = None
) -> dict:
    """Featurise Tox21, optionally caching the result.

    Descriptor computation (BertzCT in particular) takes a couple of minutes
    over 5,800 molecules, so the cache keeps repeated analysis runs cheap. The
    cache is keyed by endpoint and is not committed.
    """
    from pathlib import Path

    cache_path = Path(cache) if cache else None
    if cache_path and cache_path.exists():
        z = np.load(cache_path, allow_pickle=True)
        df = pd.DataFrame(
            {"mol_id": z["mol_id"], "smiles": z["smiles"],
             "y": z["y"], "scaffold": z["scaffold"]}
        )
        fps, descs = z["fps"], z["descs"]
        return {
            "df": df, "fps": fps, "descs": descs,
            "X": np.hstack([fps.astype(np.float32), descs.astype(np.float32)]),
            "y": z["y"], "endpoint": str(z["endpoint"]),
            "n_raw": int(z["n_raw"]), "n_parsed": len(df),
            "n_unparseable": int(z["n_raw"]) - len(df),
        }

    raw = load_tox21(path, endpoint=endpoint)
    df, fps, descs = featurise(raw)
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_path, mol_id=df["mol_id"].to_numpy(), smiles=df["smiles"].to_numpy(),
            y=df["y"].to_numpy(), scaffold=df["scaffold"].to_numpy(),
            fps=fps, descs=descs, endpoint=endpoint, n_raw=len(raw),
        )
    return {
        "df": df,
        "fps": fps,
        "descs": descs,
        "X": np.hstack([fps.astype(np.float32), descs.astype(np.float32)]),
        "y": df["y"].to_numpy(),
        "endpoint": endpoint,
        "n_raw": len(raw),
        "n_parsed": len(df),
        "n_unparseable": len(raw) - len(df),
    }


def make_model(seed: int = 0) -> RandomForestClassifier:
    """Random forest: the standard QSAR baseline, and it gives out-of-the-box
    probability estimates that conformal calibration can work with."""
    return RandomForestClassifier(
        n_estimators=500,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=seed,
    )


def _metrics(y, p) -> dict:
    pred = (p >= 0.5).astype(int)
    return {
        "n": int(len(y)),
        "pos_rate": float(np.mean(y)),
        "auroc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else np.nan,
        "average_precision": float(average_precision_score(y, p)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "accuracy": float(np.mean(pred == y)),
    }


def run_split_comparison(
    data: dict, seed: int = 0, n_repeats: int = 5
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Random vs scaffold split, repeated, with the overlap that explains it.

    Repeated over seeds because a single split of ~1,100 test compounds has
    enough sampling noise to make a one-shot gap unreliable. The spread across
    repeats is reported, not just the mean.
    """
    X, y = data["X"], data["y"]
    scaffolds = data["df"]["scaffold"]
    n = len(y)

    rows, overlaps = [], []
    for rep in range(n_repeats):
        s = seed + rep
        for name, split in (
            ("random", random_split(n, seed=s)),
            ("scaffold", scaffold_split(scaffolds, seed=s, balanced=True)),
            ("scaffold_deterministic", scaffold_split(scaffolds, seed=s, balanced=False)),
        ):
            # Train on train+calib so the split comparison is not handicapped
            # by the calibration holdout that only conformal prediction needs.
            tr = np.concatenate([split["train"], split["calib"]])
            model = make_model(seed=s).fit(X[tr], y[tr])
            p = model.predict_proba(X[split["test"]])[:, 1]
            rows.append({"split": name, "repeat": rep, **_metrics(y[split["test"]], p)})
            ov = scaffold_overlap(scaffolds, split)
            overlaps.append({"split": name, "repeat": rep, **ov})

    per_run = pd.DataFrame(rows)
    summary = (
        per_run.groupby("split")
        .agg(
            n_test=("n", "mean"),
            auroc_mean=("auroc", "mean"),
            auroc_sd=("auroc", "std"),
            ap_mean=("average_precision", "mean"),
            ap_sd=("average_precision", "std"),
            bal_acc_mean=("balanced_accuracy", "mean"),
            pos_rate=("pos_rate", "mean"),
        )
        .reset_index()
    )
    overlap = (
        pd.DataFrame(overlaps)
        .groupby("split")
        .agg(
            frac_test_with_seen_scaffold=("frac_test_with_seen_scaffold", "mean"),
            n_shared_scaffolds=("n_shared_scaffolds", "mean"),
            n_train_scaffolds=("n_train_scaffolds", "mean"),
        )
        .reset_index()
    )
    return summary.merge(overlap, on="split"), per_run


def run_conformal(data: dict, split_kind: str = "scaffold", seed: int = 0) -> dict:
    """Fit on train, calibrate on calib, measure coverage on test."""
    X, y = data["X"], data["y"]
    split = (
        scaffold_split(data["df"]["scaffold"], seed=seed, balanced=True)
        if split_kind.startswith("scaffold")
        else random_split(len(y), seed=seed)
    )
    model = make_model(seed=seed).fit(X[split["train"]], y[split["train"]])
    p_calib = model.predict_proba(X[split["calib"]])[:, 1]
    p_test = model.predict_proba(X[split["test"]])[:, 1]
    sweep = coverage_sweep(p_calib, y[split["calib"]], p_test, y[split["test"]])
    sweep.insert(0, "split", split_kind)
    return {"sweep": sweep, "split": split, "model": model, "p_test": p_test}


def run_applicability_repeats(
    data: dict, split_kind: str = "scaffold", seed: int = 0,
    n_repeats: int = 5, percentile: float = 10.0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Abstention analysis repeated over seeds.

    One split is not enough to judge this. Scaffold splits on Tox21 are
    unstable — see ``split_instability`` — so a single run's abstention gain
    can be dominated by which scaffolds happened to land in the test set.
    """
    rows = []
    for rep in range(n_repeats):
        r = run_applicability(
            data, split_kind=split_kind, seed=seed + rep, percentile=percentile
        )
        h = r["headline"]
        rows.append({
            "repeat": rep,
            "frac_test_in_domain": r["frac_test_in_domain"],
            "test_pos_rate": float(np.mean(r["y_test"])),
            **{k: v for k, v in h.items() if not isinstance(v, (list, np.ndarray))},
        })
    per_run = pd.DataFrame(rows)
    cols = [c for c in per_run.columns if c not in ("repeat",)]
    summary = (
        per_run[cols].agg(["mean", "std"]).T.reset_index()
        .rename(columns={"index": "metric"})
    )
    return summary, per_run


def split_instability(data: dict, seed: int = 0, n_repeats: int = 8) -> pd.DataFrame:
    """How much the test set itself moves between seeds, per split strategy.

    Reported because the scaffold split's wide performance spread turns out to
    be a property of the *split*, not of the model: Bemis-Murcko scaffolds on
    Tox21 are degenerate enough that the test set's active rate swings by a
    factor of several between seeds.
    """
    y = data["y"]
    scaffolds = data["df"]["scaffold"]
    rows = []
    for rep in range(n_repeats):
        s = seed + rep
        for name, split in (
            ("random", random_split(len(y), seed=s)),
            ("scaffold", scaffold_split(scaffolds, seed=s, balanced=True)),
        ):
            te = split["test"]
            rows.append({
                "split": name, "repeat": rep,
                "n_test": len(te), "test_pos_rate": float(y[te].mean()),
            })
    per = pd.DataFrame(rows)
    return (
        per.groupby("split")
        .agg(test_pos_rate_mean=("test_pos_rate", "mean"),
             test_pos_rate_sd=("test_pos_rate", "std"),
             test_pos_rate_min=("test_pos_rate", "min"),
             test_pos_rate_max=("test_pos_rate", "max"),
             n_test_sd=("n_test", "std"))
        .reset_index()
    )


def run_applicability(
    data: dict, split_kind: str = "scaffold", seed: int = 0, percentile: float = 10.0
) -> dict:
    """Fit the domain on training chemistry, then measure retained vs abstained."""
    X, y, fps = data["X"], data["y"], data["fps"]
    split = (
        scaffold_split(data["df"]["scaffold"], seed=seed, balanced=True)
        if split_kind.startswith("scaffold")
        else random_split(len(y), seed=seed)
    )
    tr = np.concatenate([split["train"], split["calib"]])
    model = make_model(seed=seed).fit(X[tr], y[tr])
    te = split["test"]
    p_test = model.predict_proba(X[te])[:, 1]

    ad = ApplicabilityDomain(k=5, percentile=percentile).fit(fps[tr])
    sim = ad.similarity(fps[te])

    rows = []
    for pct in (5.0, 10.0, 20.0, 30.0, 50.0):
        thr = float(np.percentile(ad.train_similarity_, pct))
        rows.append({"percentile": pct, **abstention_analysis(y[te], p_test, sim, thr)})

    return {
        "split_kind": split_kind,
        "threshold": ad.threshold_,
        "train_similarity_median": float(np.median(ad.train_similarity_)),
        "test_similarity_median": float(np.median(sim)),
        "frac_test_in_domain": float((sim >= ad.threshold_).mean()),
        "headline": abstention_analysis(y[te], p_test, sim, ad.threshold_),
        "sweep": pd.DataFrame(rows),
        "bins": similarity_bin_table(y[te], p_test, sim, n_bins=5),
        "similarity": sim,
        "y_test": y[te],
    }
