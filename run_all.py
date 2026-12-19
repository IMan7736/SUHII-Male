"""Run the complete Stage 2 pipeline and write tables + figures to outputs/.

    python run_all.py                      # real panel at data/panel.parquet
    python run_all.py --synthetic          # synthetic panel (pipeline test only - results are meaningless)
    SUHI_FAST=1 python run_all.py --synthetic    # quick smoke test (about a minute)
    python run_all.py --only clustering,regression
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
import warnings

import pandas as pd

from suhi import config as C
from suhi import data as Dt
from suhi import viz
from suhi.nn import set_seed

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(line_buffering=True)          # logs appear as the run goes, also when piped to a file
STEPS = ["eda", "clustering", "classification", "regression", "sequence", "gapfill", "sensitivity"]


def save(df: pd.DataFrame, name: str):
    C.TAB_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.TAB_DIR / f"{name}.csv", index=False)


def load(synthetic: bool, n_dates: int, point_scale: float) -> pd.DataFrame:
    if synthetic:
        from suhi.synthetic import make_synthetic
        print("!! SYNTHETIC DATA - for testing the code only; do not interpret the numbers !!")
        return make_synthetic(n_dates=n_dates, point_scale=point_scale)
    return Dt.load_panel(C.PANEL_PATH)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--synthetic-dates", type=int, default=60)
    ap.add_argument("--synthetic-scale", type=float, default=1.0)
    ap.add_argument("--only", default=",".join(STEPS))
    ap.add_argument("--modes", default="spatial,temporal", help="comma list of spatial,temporal,spatiotemporal")
    args = ap.parse_args(argv)
    todo = [s for s in args.only.split(",") if s in STEPS]
    modes = args.modes.split(",")
    set_seed(C.SEED)
    t_all = time.time()

    raw = load(args.synthetic, args.synthetic_dates, args.synthetic_scale)
    D = Dt.prepare_panel(raw)
    A = Dt.analysis_frame(D)
    print(f"panel: {len(raw):,} rows -> {len(D):,} land rows -> {len(A):,} valid SUHII pixel-dates, "
          f"{A['island'].nunique()} islands, {A['date'].nunique()} dates, train cut-off {D['date'][D['train_period']].max().date()}")
    summary = {"rows_raw": len(raw), "rows_valid": len(A), "n_dates": int(A["date"].nunique()),
               "n_islands": int(A["island"].nunique()), "synthetic": bool(args.synthetic), "fast": C.FAST,
               "seeds": list(C.SEEDS), "provenance": provenance()}

    if "eda" in todo:
        s = Dt.island_summary(A); save(s, "00_island_summary"); print(s.to_string(index=False))
        viz.timeseries(A); viz.suhii_maps(A)

    if "clustering" in todo:
        print("\n== Analysis 1: deep embedded clustering ==")
        r = run_clustering_step(A)
        summary["clustering"] = r["summary"].round(4).to_dict(orient="records")

    if "classification" in todo:
        print("\n== Analysis 2: CNN classification ==")
        from suhi.analysis_classification import run_classification
        for mode in modes:
            folds, pool, cms, thr = run_classification(A, mode)
            save(folds, f"02_classification_folds_{mode}"); save(pool, f"02_classification_{mode}")
            save(pool.attrs["per_seed"], f"02_classification_per_seed_{mode}")
            print(show(pool, ["OA", "macroF1", "OA_urban"])); print(pool.attrs.get("CNN_minus_RF_pp"))
            summary.setdefault("classification", {})[mode] = brief(pool, ["OA", "macroF1", "OA_urban"])
            viz.confusion_matrices(cms, thr, f"04_confusion_{mode}")
        folds, pool, _, _ = run_classification(A, modes[0], include_lst=True, tag="with_same_date_LST")
        save(pool, "02_classification_leakage_ablation")

    if "regression" in todo:
        print("\n== Analysis 3: DNN regression ==")
        from suhi.analysis_regression import group_ablation, run_regression, tree_importance
        for mode in modes:
            preds, folds, pool = run_regression(A, mode)
            save(folds, f"03_regression_folds_{mode}"); save(pool, f"03_regression_{mode}")
            save(pool.attrs["per_seed"], f"03_regression_per_seed_{mode}")
            print(show(pool, ["R2", "RMSE", "fold_R2_min", "fold_R2_max"]))
            summary.setdefault("regression", {})[mode] = brief(pool, ["R2", "RMSE", "MAE", "fold_R2_min"])
            best = pool.iloc[0]["model"]
            viz.pred_vs_obs(preds[preds["seed"] == C.SEEDS[0]], best, f"05_pred_vs_obs_{mode}")
        _, _, leak = run_regression(A, modes[0], include_lst=True, tag="with_same_date_LST", verbose=False)
        save(leak, "03_regression_leakage_ablation")
        abl, imp = group_ablation(A, modes[0]), tree_importance(A)
        summary["group_ablation"] = abl.round(4).to_dict(orient="records")
        save(abl, "03_group_ablation"); save(imp, "03_tree_importance"); viz.importance(imp, abl)

    if "sequence" in todo:
        print("\n== Analysis 4: LSTM + model zoo ==")
        from suhi.analysis_sequence import run_sequence
        for mode in modes:
            r = run_sequence(A, mode)
            save(r["pooled"], f"04_zoo_{mode}"); save(r["per_island"], f"04_zoo_per_island_{mode}")
            save(r["per_seed"], f"04_zoo_per_seed_{mode}")
            print(show(r["pooled"], ["R2", "RMSE", "skill_vs_persistence"]), "\nbest static:", r["best_static"])
            summary.setdefault("zoo", {})[mode] = brief(r["pooled"], ["R2", "RMSE", "skill_vs_persistence"])
            if mode == modes[0]:
                viz.model_zoo(r["per_island"], r["pooled"])

    gap = None
    if "gapfill" in todo or "sensitivity" in todo:
        print("\n== Gap-filling CNN (Section 3.9) ==")
        from suhi.analysis_gapfill import run_gapfill
        gap = run_gapfill(D)
        save(gap["per_island"], "05_gapfill_per_island")
        print(pd.Series(gap["pooled"]).round(3).to_string(), f"\nfilled share: {gap['share_filled']:.1%}")
        viz.gapfill_maps(gap["frame"], gap["per_island"]); viz.gapfill_accuracy(gap["per_island"])
        summary["gapfill"] = gap["pooled"]

    if "sensitivity" in todo:
        print("\n== Bias and sensitivity analysis (Section 3.11) ==")
        from suhi.analysis_sensitivity import run_sensitivity
        s = run_sensitivity(D, gap)
        save(s["summary"], "06_sensitivity_summary"); save(s["island_means"], "06_sensitivity_island_means")
        save(s["season_table"], "06_season_table"); save(s["reference_sets"], "06_reference_sets")
        print(s["summary"][["test", "variant", "metric", "value", "baseline", "delta_pct"]].round(3).to_string(index=False))
        viz.sensitivity(s["summary"])

    with open(C.OUT_DIR / "run_summary.json", "w") as f:
        json.dump({**summary, "minutes": round((time.time() - t_all) / 60, 1)}, f, indent=2, default=float)
    print(f"\nDone in {(time.time() - t_all) / 60:.1f} min. Tables: {C.TAB_DIR}  Figures: {C.FIG_DIR}")


def show(pool, metrics) -> str:
    from suhi.metrics import pm
    t = pool[["model"]].copy()
    for m in metrics:
        if m in pool and f"{m}_sd" in pool:
            t[m] = pm(pool, m)
    t["n_seeds"] = pool["n_seeds"]
    return t.to_string(index=False)


def brief(pool, metrics) -> dict:
    out = {}
    for _, r in pool.iterrows():
        out[r["model"]] = {m: round(float(r[m]), 4) for m in metrics if m in r} | \
                          {f"{m}_sd": round(float(r[f"{m}_sd"]), 4) for m in metrics if f"{m}_sd" in r} | {"n_seeds": int(r["n_seeds"])}
    return out


def provenance() -> dict:
    """Code and package versions, so every output can be tied to the code that made it."""
    import hashlib
    from pathlib import Path
    import numpy, pandas, sklearn, torch, xgboost                       # noqa: E401
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip() or None
    except Exception:                                                   # noqa: BLE001
        commit = None
    files = sorted(Path(__file__).parent.glob("suhi/*.py")) + sorted(Path(__file__).parent.glob("stage1_local/*.py")) + [Path(__file__)]
    h = hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest()[:16]
    return {"git_commit": commit, "code_sha256_16": h, "python": platform.python_version(),
            "numpy": numpy.__version__, "pandas": pandas.__version__, "scikit-learn": sklearn.__version__,
            "xgboost": xgboost.__version__, "torch": torch.__version__,
            "panel": str(C.PANEL_PATH), "started": time.strftime("%Y-%m-%d %H:%M:%S")}


def run_clustering_step(A):
    from suhi.analysis_clustering import run_clustering
    r = run_clustering(A)
    save(r["scores"], "01_cluster_scores"); save(r["profiles"].reset_index(), "01_cluster_profiles")
    save(r["by_island"].reset_index(), "01_cluster_by_island"); save(r["stability"], "01_cluster_stability")
    save(r["summary"], "01_cluster_summary"); print(r["summary"].round(3).to_string(index=False))
    print(r["scores"].round(3).to_string(index=False)); print(f"chosen k: DEC={r['k_dec']}  k-means={r['k_kmeans']}")
    print(r["stability"].mean().round(3).to_string())
    viz.clusters(r); viz.cluster_scores(r)
    return r


if __name__ == "__main__":
    C.OUT_DIR.mkdir(exist_ok=True)
    main()
