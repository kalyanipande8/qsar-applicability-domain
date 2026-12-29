#!/usr/bin/env python3
"""Run the three experiments and write result tables."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from qsar.experiment import (  # noqa: E402
    build_dataset,
    run_applicability,
    run_applicability_repeats,
    run_conformal,
    run_split_comparison,
    split_instability,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--endpoint", default="SR-MMP")
    ap.add_argument("--data", default=str(ROOT / "data" / "tox21.csv"))
    ap.add_argument("--cache", default=str(ROOT / "data" / "features_cache.npz"))
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", type=Path, default=ROOT / "results")
    args = ap.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)

    print(f"Loading Tox21, endpoint {args.endpoint} ...")
    data = build_dataset(args.data, endpoint=args.endpoint, cache=args.cache)
    print(
        f"  {data['n_parsed']} compounds ({data['n_unparseable']} unparseable SMILES "
        f"dropped), positive rate {data['y'].mean():.4f}, "
        f"{data['df'].scaffold.nunique()} Bemis-Murcko scaffolds"
    )

    # --- 1. random vs scaffold split -------------------------------------
    print(f"\n[1/3] Split comparison over {args.repeats} repeats ...")
    summary, per_run = run_split_comparison(data, seed=args.seed, n_repeats=args.repeats)
    summary.to_csv(args.outdir / "split_comparison.csv", index=False)
    per_run.to_csv(args.outdir / "split_comparison_per_run.csv", index=False)
    print(summary.to_string(index=False))

    rnd = summary[summary.split == "random"].iloc[0]
    scf = summary[summary.split == "scaffold"].iloc[0]
    gap = {
        "auroc_random": float(rnd.auroc_mean),
        "auroc_scaffold": float(scf.auroc_mean),
        "auroc_gap": float(rnd.auroc_mean - scf.auroc_mean),
        "ap_random": float(rnd.ap_mean),
        "ap_scaffold": float(scf.ap_mean),
        "ap_gap": float(rnd.ap_mean - scf.ap_mean),
        "ap_relative_drop": float((rnd.ap_mean - scf.ap_mean) / rnd.ap_mean),
    }
    print(f"\n  AUROC gap (random - scaffold): {gap['auroc_gap']:+.4f}")
    print(f"  Average-precision gap        : {gap['ap_gap']:+.4f} "
          f"({gap['ap_relative_drop']:.1%} relative)")

    # --- 2. conformal prediction -----------------------------------------
    print("\n[2/3] Conformal coverage ...")
    sweeps = []
    for kind in ("random", "scaffold"):
        res = run_conformal(data, split_kind=kind, seed=args.seed)
        sweeps.append(res["sweep"])
    sweep = pd.concat(sweeps, ignore_index=True)
    sweep.to_csv(args.outdir / "conformal_coverage.csv", index=False)
    print(
        sweep[
            ["split", "method", "alpha", "nominal_coverage", "coverage",
             "coverage_class0", "coverage_class1", "mean_set_size", "frac_empty"]
        ].to_string(index=False)
    )

    # --- 2b. how stable is the split itself -------------------------------
    print("\n[2b] Split stability across seeds ...")
    instab = split_instability(data, seed=args.seed, n_repeats=8)
    instab.to_csv(args.outdir / "split_instability.csv", index=False)
    print(instab.to_string(index=False))

    # --- 3. applicability domain and abstention ---------------------------
    print(f"\n[3/3] Applicability domain over {args.repeats} scaffold splits ...")
    ad_summary, ad_runs = run_applicability_repeats(
        data, split_kind="scaffold", seed=args.seed, n_repeats=args.repeats
    )
    ad_summary.to_csv(args.outdir / "abstention_summary.csv", index=False)
    ad_runs.to_csv(args.outdir / "abstention_per_run.csv", index=False)
    keep = [
        "frac_test_in_domain", "test_pos_rate", "retained_n", "abstained_n",
        "retained_accuracy", "abstained_accuracy",
        "retained_balanced_accuracy", "abstained_balanced_accuracy",
        "retained_auroc", "abstained_auroc",
        "accuracy_gain", "balanced_accuracy_gain", "auroc_gain", "brier_gain",
    ]
    print(ad_summary[ad_summary.metric.isin(keep)].to_string(index=False))

    ad = run_applicability(data, split_kind="scaffold", seed=args.seed)
    ad["sweep"].to_csv(args.outdir / "abstention_sweep.csv", index=False)
    ad["bins"].to_csv(args.outdir / "similarity_bins.csv", index=False)
    print("\n  single-split accuracy by similarity bin:")
    print(ad["bins"].to_string(index=False))

    def _stat(name):
        row = ad_summary[ad_summary.metric == name]
        return (float(row["mean"].iloc[0]), float(row["std"].iloc[0])) if len(row) else (float("nan"),) * 2

    summary_json = {
        "endpoint": args.endpoint,
        "n_compounds": int(data["n_parsed"]),
        "n_unparseable": int(data["n_unparseable"]),
        "positive_rate": float(data["y"].mean()),
        "n_scaffolds": int(data["df"].scaffold.nunique()),
        "split_gap": gap,
        "split_instability": instab.to_dict(orient="records"),
        "abstention": {
            name: dict(zip(("mean", "sd"), _stat(name)))
            for name in keep
        },
    }
    (args.outdir / "summary.json").write_text(json.dumps(summary_json, indent=2, default=float))
    print(f"\nwrote {args.outdir}")


if __name__ == "__main__":
    main()
