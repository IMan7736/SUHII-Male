"""Generate suhi_stage2.ipynb, the companion notebook to the report.

    python make_notebook.py
    python -m nbconvert --to notebook --execute suhi_stage2.ipynb --output suhi_stage2_executed.ipynb

By default the notebook loads the real panel, checks that it matches the saved outputs, and shows the tables and
figures written by the last `python run_all.py` (fast to execute). Set RECOMPUTE = True in the first code cell to
re-run every analysis inside the notebook instead (about 4-4.5 hours on a desktop CPU, because every stochastic model
is fitted once per seed). Synthetic data are used only if SUHI_ALLOW_SYNTHETIC=1 is set and no real panel exists.
"""
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md("""# Deep learning for satellite-derived surface urban heat island intensity in Malé, Maldives
**Companion notebook** to the report for UFCFUR-15-3 Advanced Artificial Intelligence (University of the West of England).
Ali Raaish Rasheed, Aiman Ahmed and Abdulla Mumin Mohamed.

This notebook reproduces the results in Section 4 of the report from the analysis-ready panel (`data/panel.parquet`,
740,344 pixel-dates for 5 urban and 7 reference islands, 2013-2025). The sections follow the report:

| Notebook section | Report |
|---|---|
| 0. SUHII by island | Table 1, Figure 1 |
| 1. Clustering: DEC vs k-means | Section 4 (clustering) |
| 2. Heat-risk classification | Table 2 |
| 3. SUHII regression | Table 2 |
| 4. Next-acquisition prediction | Table 2, Figure 2 |
| 5. Gap-filling | Figure 4 |
| 6. Sensitivity analysis | Figure 3 |
| 7. Summary | Abstract, Section 6 |

**Validation.** *Spatial*: each urban island is held out in turn (leave-one-island-out). *Temporal*: the latest 30% of
acquisition dates are held out and scored across all twelve islands. Stochastic models use seeds 42, 43 and 44 and are
reported as mean ± sd; MLR and persistence are deterministic.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IMan7736/SUHII-Male/blob/main/suhi_stage2_executed.ipynb)

**How it runs.** In Google Colab, run the setup cell first: it clones the
[GitHub repository](https://github.com/IMan7736/SUHII-Male) (code, panel and saved outputs, about 330 MB) and
works from it. Locally it does nothing. With `RECOMPUTE = False` (default) the notebook loads the panel, checks that it is the panel the saved
results came from, and displays the tables and figures from `python run_all.py`, the run reported in the paper. With
`RECOMPUTE = True` it re-fits every model here instead (about 4-4.5 hours on a desktop CPU)."""))

cells.append(code("""# Setup for Google Colab: fetch the code, panel and saved outputs from GitHub (skipped when run locally)
import os, sys, subprocess
IN_COLAB = "google.colab" in sys.modules
REPO = "https://github.com/IMan7736/SUHII-Male.git"
if IN_COLAB and not os.path.isdir("suhi"):
    if not os.path.isdir("/content/SUHII-Male"):
        subprocess.run(["git", "clone", "-q", "--depth", "1", REPO, "/content/SUHII-Male"], check=True)
    os.chdir("/content/SUHII-Male")
if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())
print("running in", "Google Colab" if IN_COLAB else "a local copy of the repository")"""))

cells.append(code("""RECOMPUTE = False

import os, json, warnings
warnings.filterwarnings("ignore", category=FutureWarning)   # pandas deprecation notices only
warnings.filterwarnings("ignore", message=".*tight_layout.*")   # matplotlib layout notice on the map figure
import numpy as np, pandas as pd
from IPython.display import Image, Markdown, display
from suhi import config as C, data as Dt, viz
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
A = Dt.analysis_frame(D)             # baseline: FVC emissivity, QC on, clear-sky, all reference islands
print(f"panel: {len(raw):,} rows -> {len(A):,} valid SUHII pixel-dates | islands: {A['island'].nunique()} | dates: {A['date'].nunique()}")
print("training period ends", D.loc[D['train_period'], 'date'].max().date(), "| seeds:", C.SEEDS)

T = lambda name: pd.read_csv(C.TAB_DIR / f"{name}.csv")
def show(p): display(Image(str(p)))
def fig(name): show(C.FIG_DIR / f"{name}.png")
def head(text): display(Markdown(f"**{text}**"))
def pm(df, m):
    # mean ± sd over seeds to 3 dp; deterministic models (one run) show the value only
    sd = df[f"{m}_sd"] if f"{m}_sd" in df else 0.0
    return [f"{v:.3f}" if n == 1 or not np.isfinite(e) else f"{v:.3f} ± {e:.3f}"
            for v, e, n in zip(df[m], np.broadcast_to(sd, len(df)), df["n_seeds"])]
def ms(df, metrics):
    out = df[["model"]].copy()
    for m in metrics:
        out[m] = pm(df, m)
    out["n_seeds"] = df["n_seeds"]
    return out
R = {}                               # results kept for the summary in Section 7
if not RECOMPUTE:
    s = json.load(open(C.OUT_DIR / "run_summary.json"))
    print("results from run_all.py:", s.get("provenance", {}).get("started"), "| code", s.get("provenance", {}).get("code_sha256_16"),
          "| panel rows", f"{s['rows_raw']:,} -> {s['rows_valid']:,}")
    assert s["rows_valid"] == len(A), "outputs/ were made from a different panel - re-run python run_all.py" """))

cells.append(md("""## 0. SUHII by island (Table 1, Figure 1)
SUHII(pixel, date) = LST(pixel, date) − median LST(reference pixels, date), on dates with at least 20 valid reference
pixels. Reference islands should therefore sit near zero."""))
cells.append(code("""isl = Dt.island_summary(A).sort_values(["is_reference", "mean"], ascending=[True, False])
display(isl.rename(columns={"mean": "mean (K)", "median": "median (K)", "sd": "sd (K)"}).reset_index(drop=True))
R["urban_mean"] = float(A.loc[A["is_reference"] == 0, "suhii"].mean())
print(f"observation-weighted mean urban SUHII: {R['urban_mean']:.2f} K")
show(viz.timeseries(A)); show(viz.suhii_maps(A))"""))

cells.append(md("""## 1. Clustering: deep embedded clustering vs k-means
k (2-8) is chosen for **both** methods in the same raw, standardised feature space. DEC's separation is also shown in its
own latent space, where it is always higher; stability is the adjusted Rand index (ARI) over five re-trained resamples.
SUHII is itself an input, so the partition is descriptive."""))
cells.append(code("""if RECOMPUTE:
    from suhi.analysis_clustering import run_clustering
    cl = run_clustering(A, verbose=False)
    summary, scores, profiles = cl["summary"], cl["scores"], cl["profiles"].reset_index()
    show(viz.clusters(cl)); show(viz.cluster_scores(cl))
else:
    summary, scores, profiles = T("01_cluster_summary"), T("01_cluster_scores"), T("01_cluster_profiles")
    fig("03_clusters"); fig("03b_cluster_selection")
R["cluster"] = summary
head("Separation and stability at the chosen k"); display(summary.round(3))
head("Scores by k"); display(scores.round(3))
head("Cluster profiles"); display(profiles)"""))

cells.append(md("""## 2. Heat-risk classification: CNN vs random forest and XGBoost (Table 2)
Classes are SUHII tertiles (Low, Moderate, High) with cut-points 1.83 and 5.19 K, computed once on the training period
over all islands. The CNN uses 5 × 5 patches plus a weather block. OA = overall accuracy; mean ± sd over three seeds."""))
cells.append(code("""for mode in ("spatial", "temporal"):
    if RECOMPUTE:
        from suhi.analysis_classification import run_classification
        folds, pool, cms, thr = run_classification(A, mode, verbose=False)
    head(f"{mode.capitalize()} hold-out")
    if RECOMPUTE:
        show(viz.confusion_matrices(cms, thr, f"04_confusion_{mode}"))
    else:
        pool = T(f"02_classification_{mode}"); fig(f"04_confusion_{mode}")
    R[f"cls_{mode}"] = pool
    display(ms(pool, ["OA", "macroF1", "OA_urban"]))"""))

cells.append(md("""## 3. SUHII regression: DNN vs MLR, random forest and XGBoost (Table 2)
`fold_R2_min` and `fold_R2_max` show the weakest and strongest held-out fold, so a single collapsed fold is visible.
Variable influence (group ablation, tree importance) is **predictive, not causal** (Mullainathan and Spiess, 2017)."""))
cells.append(code("""for mode in ("spatial", "temporal"):
    if RECOMPUTE:
        from suhi.analysis_regression import run_regression
        preds, folds, pool = run_regression(A, mode, verbose=False)
    else:
        pool, folds = T(f"03_regression_{mode}"), T(f"03_regression_folds_{mode}")
    R[f"reg_{mode}"] = pool
    head(f"{mode.capitalize()} hold-out")
    display(ms(pool, ["R2", "RMSE", "MAE", "fold_R2_min", "fold_R2_max"]))
    display(folds.pivot_table(index="fold", columns="model", values="R2", aggfunc=["mean", "std"]).round(3))
if RECOMPUTE:
    from suhi.analysis_regression import group_ablation, tree_importance
    abl, imp = group_ablation(A, "spatial"), tree_importance(A); show(viz.importance(imp, abl))
else:
    abl, imp = T("03_group_ablation"), T("03_tree_importance"); fig("05_pred_vs_obs_spatial"); fig("06_importance")
head("Feature-group ablation (spatial)"); display(abl.round(3))
head("Top 10 tree importances"); display(imp.head(10).round(3))"""))

cells.append(md("""**Leakage ablation.** SUHII = LST − reference median, so adding the *same-date LST anomaly* makes the target almost
a function of an input. It is reported only to show how much that inflates the scores; the main results exclude it."""))
cells.append(code("""if RECOMPUTE:
    from suhi.analysis_regression import run_regression
    _, _, leak = run_regression(A, "spatial", include_lst=True, tag="with_same_date_LST", verbose=False)
else:
    leak = T("03_regression_leakage_ablation")
display(ms(leak, ["R2", "RMSE"]))"""))

cells.append(md("""## 4. Next-acquisition prediction: LSTM and the model zoo (Table 2, Figure 2)
Each model predicts SUHII at the next acquisition from the four previous acquisitions plus target-date composite indices,
meteorology and calendar terms, so this is retrospective prediction, not an operational forecast. All models are scored
on the same pixel-dates, with persistence (next = previous) as the reference. Overlapping mean ± sd is not a ranking."""))
cells.append(code("""for mode in ("spatial", "temporal"):
    if RECOMPUTE:
        from suhi.analysis_sequence import run_sequence
        r = run_sequence(A, mode, verbose=False); pool = r["pooled"]
    else:
        pool = T(f"04_zoo_{mode}")
    R[f"zoo_{mode}"] = pool
    head(f"{mode.capitalize()} hold-out")
    display(ms(pool, ["R2", "RMSE", "skill_vs_persistence"]))
    if RECOMPUTE and mode == "spatial":
        show(viz.model_zoo(r["per_island"], pool))
if not RECOMPUTE:
    fig("07_model_zoo")"""))

cells.append(md("""## 5. CNN gap-filling of cloud-masked LST (Figure 4)
A regression CNN on 5 × 5 patches, trained on valid (clear, QC-passed) pixels and tested on held-out valid pixels of each
of the twelve islands in turn. The reconstruction is the mean of the three seed models. Criterion of Kustura et al. (2025):
share of pixel errors within ±3 K.

*Scope.* The tests use observed clear-sky pixels, so they measure reconstruction of clear-sky values, not cloud-time LST.
The imputer is trained over all dates before any temporal split, so results on the completed surface (Section 6)
describe agreement, not independent future skill."""))
cells.append(code("""if RECOMPUTE:
    from suhi.analysis_gapfill import run_gapfill
    gap = run_gapfill(D, verbose=False); per_island, pooled = gap["per_island"], gap["pooled"]
    show(viz.gapfill_maps(gap["frame"])); show(viz.gapfill_accuracy(per_island))
else:
    per_island, pooled = T("05_gapfill_per_island"), json.load(open(C.OUT_DIR / "run_summary.json"))["gapfill"]
    fig("08_gapfill_before_after"); fig("08b_gapfill_accuracy")

def gap_row(g, label):
    w = g["n_valid_test"]
    return {"islands": label, "n_tests": int(w.sum()),
            **{f"within ±{k} K (%)": 100 * np.average(g[f"within_{k}K"], weights=w) for k in (1, 2, 3)},
            "bias (K)": np.average(g["bias"], weights=w), "RMSE (K)": np.sqrt(np.average(g["RMSE"] ** 2, weights=w)),
            "MAE (K)": np.average(g["MAE"], weights=w), "mean island R²": np.average(g["R2"], weights=w)}
urban = ~per_island["island"].isin(A.loc[A["is_reference"] == 1, "island"].unique())
gtab = pd.DataFrame([gap_row(per_island, "all 12"), gap_row(per_island[urban], "5 urban")])
R["gap"] = gtab.iloc[0]
head("Pooled accuracy (three-seed ensemble)"); display(gtab.round(3))
print(f"single-seed models: {100 * pooled['within_3K_single_seed_mean']:.1f}% within ±3 K "
      f"(sd {100 * pooled['within_3K_single_seed_sd']:.2f} percentage points), RMSE {pooled['RMSE_single_seed_mean']:.2f} ± {pooled['RMSE_single_seed_sd']:.3f} K")
head("By held-out island")
display(per_island[["island", "n_valid_test", "n_gap", "within_3K", "bias", "RMSE", "R2"]].sort_values("within_3K").round(3).reset_index(drop=True))"""))

cells.append(md("""## 6. Bias and sensitivity analysis (Figure 3)
How much does the mean urban SUHII change with clear-sky sampling, quality control, the emissivity model, the reference
set, season and mixed pixels? The "gap-filled vs cloud-free" rows use the completed surface from Section 5, so the
temporal hold-out there is not independent of later dates."""))
cells.append(code("""if RECOMPUTE:
    from suhi.analysis_sensitivity import run_sensitivity
    sens = run_sensitivity(D, gap, verbose=False); summ, season = sens["summary"], sens["season_table"]
    show(viz.sensitivity(summ))
else:
    summ, season = T("06_sensitivity_summary"), T("06_season_table"); fig("09_sensitivity")
head("Sensitivity tests"); display(summ[["test", "variant", "metric", "value", "baseline", "delta", "delta_pct"]].round(3))
head("By season"); display(season.round(3))"""))

cells.append(md("""## 7. Summary
Headline results, taken from the tables above (they match the abstract and Section 6 of the report)."""))
cells.append(code("""def best(df, metric):
    r = df.sort_values(metric, ascending=False).iloc[0]
    return r["model"], pm(df[df["model"] == r["model"]], metric)[0]
rows = [("Mean urban SUHII (observation-weighted)", "", f"{R['urban_mean']:.2f} K", "Table 1")]
for key, label, metric, ref in [("cls_spatial", "Classification, unseen islands", "OA", "Table 2"),
                                ("cls_temporal", "Classification, future dates", "OA", "Table 2"),
                                ("reg_spatial", "Regression, unseen islands", "R2", "Table 2"),
                                ("reg_temporal", "Regression, future dates", "R2", "Table 2"),
                                ("zoo_spatial", "Next-acquisition, unseen islands", "R2", "Table 2, Figure 2"),
                                ("zoo_temporal", "Next-acquisition, future dates", "R2", "Table 2")]:
    m, v = best(R[key], metric)
    rows.append((label, m, f"{metric} {v}", ref))
rows.append(("Gap-filling, all 12 islands", "CNN ensemble", f"{R['gap']['within ±3 K (%)']:.1f}% within ±3 K", "Figure 4"))
cs = R["cluster"].set_index("method")
rows.append(("Clustering stability (ARI)", "k-means vs DEC",
             f"{cs.loc['k-means', 'stability_ARI_mean']:.2f} vs {cs.loc['DEC', 'stability_ARI_mean']:.2f} ± {cs.loc['DEC', 'stability_ARI_sd']:.2f}", "Section 4"))
display(pd.DataFrame(rows, columns=["result", "best model", "value", "report"]))"""))

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbf.write(nb, "suhi_stage2.ipynb")
print("wrote suhi_stage2.ipynb")
