"""Generate suhi_stage2.ipynb (the single shareable notebook of Section 3.14).

    python make_notebook.py
    jupyter nbconvert --to notebook --execute suhi_stage2.ipynb --output suhi_stage2_executed.ipynb

By default the notebook loads the real panel, prints its size, and shows the tables and figures written by the last
`python run_all.py` (fast to execute). Set RECOMPUTE = True in the first code cell to re-run every analysis inside
the notebook instead (several hours on a desktop CPU, because every model is fitted once per seed).
Synthetic data are used only if you set SUHI_ALLOW_SYNTHETIC=1 and no real panel exists.
"""
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md("""# Deep learning for satellite-derived surface urban heat island intensity - Malé, Maldives
**Stage 2 notebook** (UFCFUR-15-3, Advanced Artificial Intelligence). Runs from the analysis-ready panel; no raw imagery needed.

* Input: `data/panel.parquet` produced by Stage 1 (`python -m stage1_local.build_panel`).
* `RECOMPUTE = False` (default): shows the tables and figures of the last `python run_all.py`, after checking the panel.
* `RECOMPUTE = True`: re-runs every analysis here. Seed-dependent models are fitted once per seed in `C.SEEDS` and reported as mean ± sd."""))

cells.append(code("""RECOMPUTE = False

import os, json, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from IPython.display import Image, display
from suhi import config as C, data as Dt, viz
from suhi.metrics import pm
from suhi.nn import set_seed
set_seed(C.SEED)
pd.set_option("display.width", 160, "display.max_columns", 40)

if C.PANEL_PATH.exists():
    raw = Dt.load_panel(C.PANEL_PATH)
elif os.environ.get("SUHI_ALLOW_SYNTHETIC") == "1":
    from suhi.synthetic import make_synthetic
    print("!! SYNTHETIC DATA - code test only, never quote these numbers !!")
    raw = make_synthetic(n_dates=40 if C.FAST else 60, point_scale=0.4 if C.FAST else 1.0)
else:
    raise FileNotFoundError(f"No panel at {C.PANEL_PATH}. Build it with python -m stage1_local.build_panel")
D = Dt.prepare_panel(raw)            # derived features, land-only rows, train/test period flag
A = Dt.analysis_frame(D)             # baseline variant: FVC emissivity, QC on, clear-sky, all reference islands
print(f"panel: {len(raw):,} rows -> {len(A):,} valid SUHII pixel-dates | islands: {A['island'].nunique()} | dates: {A['date'].nunique()}")
print("training period ends", D.loc[D['train_period'], 'date'].max().date(), "| seeds:", C.SEEDS)

T = lambda name: pd.read_csv(C.TAB_DIR / f"{name}.csv")
def show(p): display(Image(str(p)))
def fig(name): show(C.FIG_DIR / f"{name}.png")
def ms(df, metrics):
    out = df[["model"]].copy()
    for m in metrics:
        out[m] = pm(df, m)
    out["n_seeds"] = df["n_seeds"]
    return out
if not RECOMPUTE:
    s = json.load(open(C.OUT_DIR / "run_summary.json"))
    print("results from run_all.py:", s.get("provenance", {}).get("started"), "| code", s.get("provenance", {}).get("code_sha256_16"),
          "| panel rows", f"{s['rows_raw']:,} -> {s['rows_valid']:,}")
    assert s["rows_valid"] == len(A), "outputs/ were made from a different panel - re-run python run_all.py" """))

cells.append(md("## 0. Exploratory view\nSUHII(pixel, date) = LST(pixel, date) − median LST(reference islands, date). Reference islands should sit near zero."))
cells.append(code("""display(Dt.island_summary(A))
show(viz.timeseries(A)); show(viz.suhii_maps(A))"""))

cells.append(md("""## 1. Deep embedded clustering vs k-means (thermal regimes)
k is chosen for **both** methods in the same raw, standardised feature space (like-for-like). DEC's separation is also shown in its own latent space, where it is always higher; stability is the adjusted Rand index over re-trained resamples. Better separated and more stable are different claims."""))
cells.append(code("""if RECOMPUTE:
    from suhi.analysis_clustering import run_clustering
    cl = run_clustering(A, verbose=False)
    summary, scores, profiles = cl["summary"], cl["scores"], cl["profiles"].reset_index()
    show(viz.clusters(cl)); show(viz.cluster_scores(cl))
else:
    summary, scores, profiles = T("01_cluster_summary"), T("01_cluster_scores"), T("01_cluster_profiles")
    fig("03_clusters"); fig("03b_cluster_selection")
display(summary.round(3)); display(scores.round(3)); display(profiles)"""))

cells.append(md("## 2. CNN classification of heat-risk classes\nClasses = SUHII tertiles from the **training period only**. CNN (multi-block: patch convolutions + weather block) vs random forest and XGBoost. Mean ± sd over seeds."))
cells.append(code("""for mode in ("spatial", "temporal"):
    if RECOMPUTE:
        from suhi.analysis_classification import run_classification
        folds, pool, cms, thr = run_classification(A, mode, verbose=False)
        show(viz.confusion_matrices(cms, thr, f"04_confusion_{mode}"))
    else:
        pool = T(f"02_classification_{mode}"); fig(f"04_confusion_{mode}")
    print(f"--- {mode} hold-out ---"); display(ms(pool, ["OA", "macroF1", "OA_urban"]))"""))

cells.append(md("## 3. DNN regression of continuous SUHII\nBaselines: multiple linear regression, random forest, XGBoost. `fold_R2_min` exposes a single collapsed fold. Variable influence is **predictive, not causal** (Mullainathan & Spiess, 2017)."))
cells.append(code("""for mode in ("spatial", "temporal"):
    if RECOMPUTE:
        from suhi.analysis_regression import run_regression
        preds, folds, pool = run_regression(A, mode, verbose=False)
    else:
        pool, folds = T(f"03_regression_{mode}"), T(f"03_regression_folds_{mode}")
    print(f"--- {mode} hold-out ---"); display(ms(pool, ["R2", "RMSE", "MAE", "fold_R2_min", "fold_R2_max"]))
    display(folds.pivot_table(index="fold", columns="model", values="R2", aggfunc=["mean", "std"]).round(3))
if RECOMPUTE:
    from suhi.analysis_regression import group_ablation, tree_importance
    abl, imp = group_ablation(A, "spatial"), tree_importance(A); show(viz.importance(imp, abl))
else:
    abl, imp = T("03_group_ablation"), T("03_tree_importance"); fig("05_pred_vs_obs_spatial"); fig("06_importance")
display(abl.round(3)); display(imp.head(10).round(3))"""))

cells.append(md("""**Leakage ablation.** SUHII = LST − reference median, so adding the *same-date LST anomaly* makes the target almost a function of an input. It is reported only to show how much that inflates the scores; the main results above exclude it."""))
cells.append(code("""if RECOMPUTE:
    from suhi.analysis_regression import run_regression
    _, _, leak = run_regression(A, "spatial", include_lst=True, tag="with_same_date_LST", verbose=False)
else:
    leak = T("03_regression_leakage_ablation")
display(ms(leak, ["R2", "RMSE"]))"""))

cells.append(md("## 4. LSTM next-acquisition forecast and the full model zoo\nAll models are scored on the same pixel-dates; the persistence baseline (next = previous) is reported alongside. Do not read a ranking into overlapping mean ± sd."))
cells.append(code("""for mode in ("spatial", "temporal"):
    if RECOMPUTE:
        from suhi.analysis_sequence import run_sequence
        r = run_sequence(A, mode, verbose=False); pool = r["pooled"]
        if mode == "spatial": show(viz.model_zoo(r["per_island"], pool))
    else:
        pool = T(f"04_zoo_{mode}")
    print(f"--- {mode} hold-out ---"); display(ms(pool, ["R2", "RMSE", "skill_vs_persistence"]))
if not RECOMPUTE:
    fig("07_model_zoo")"""))

cells.append(md("## 5. CNN gap-filling of cloud-masked LST\nSeed ensemble trained on valid pixels, evaluated on held-out islands (leave-one-island-out). Criterion of Kustura et al. (2025): share of pixel errors within ±3 K (target ≥ 80%)."))
cells.append(code("""if RECOMPUTE:
    from suhi.analysis_gapfill import run_gapfill
    gap = run_gapfill(D, verbose=False); per_island, pooled = gap["per_island"], gap["pooled"]
    show(viz.gapfill_maps(gap["frame"])); show(viz.gapfill_accuracy(per_island))
else:
    per_island, pooled = T("05_gapfill_per_island"), json.load(open(C.OUT_DIR / "run_summary.json"))["gapfill"]
    fig("08_gapfill_before_after"); fig("08b_gapfill_accuracy")
display(per_island.round(3)); print({k: round(v, 3) for k, v in pooled.items()})"""))

cells.append(md("## 6. Bias and sensitivity analysis\nHow much does the estimated intensity change with clear-sky sampling, QC flags, emissivity model, reference islands, season and mixed pixels?"))
cells.append(code("""if RECOMPUTE:
    from suhi.analysis_sensitivity import run_sensitivity
    sens = run_sensitivity(D, gap, verbose=False); summ, season = sens["summary"], sens["season_table"]
    show(viz.sensitivity(summ))
else:
    summ, season = T("06_sensitivity_summary"), T("06_season_table"); fig("09_sensitivity")
display(summ[["test", "variant", "metric", "value", "baseline", "delta", "delta_pct"]].round(3)); display(season.round(3))"""))

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbf.write(nb, "suhi_stage2.ipynb")
print("wrote suhi_stage2.ipynb")
