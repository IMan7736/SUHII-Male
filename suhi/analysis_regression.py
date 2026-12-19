"""Analysis 3 - DNN regression of continuous SUHII against MLR / random forest / XGBoost (Section 3.7)."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch.nn as nn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from . import config as C
from . import data as Dt
from . import nn as N
from .metrics import reg_metrics, seed_summary, seeds_for

MODELS = ("MLR", "RF", "XGB", "DNN")


def feature_cols(include_lst: bool = False, drop_group: str | None = None) -> list[str]:
    cols = list(Dt.TAB_BASE)
    if drop_group:
        cols = [c for c in cols if c not in Dt.FEATURE_GROUPS[drop_group]]
    if include_lst:
        cols.append("lst_anom")
    return cols


def fit_predict(name: str, Xtr, ytr, Xva, yva, Xte, seed=C.SEED) -> tuple[np.ndarray, dict]:
    """Fit one regressor; return test predictions + {train_time_s, size}."""
    sc = StandardScaler().fit(Xtr)
    Xtr_s, Xva_s, Xte_s = sc.transform(Xtr), sc.transform(Xva), sc.transform(Xte)
    t0 = time.time()
    if name == "MLR":
        m = LinearRegression().fit(Xtr_s, ytr)
        info = {"size": Xtr.shape[1] + 1}
        pred = m.predict(Xte_s)
    elif name == "RF":
        m = RandomForestRegressor(C.rf_trees(), min_samples_leaf=5, max_features=0.5, n_jobs=-1, random_state=seed)
        m.fit(Xtr_s, ytr)
        info = {"size": int(sum(e.tree_.node_count for e in m.estimators_))}
        pred = m.predict(Xte_s)
    elif name == "XGB":
        m = XGBRegressor(n_estimators=C.xgb_trees(), max_depth=6, learning_rate=0.05, subsample=0.8,
                         colsample_bytree=0.8, tree_method="hist", n_jobs=-1, random_state=seed,
                         early_stopping_rounds=30)
        m.fit(Xtr_s, ytr, eval_set=[(Xva_s, yva)], verbose=False)
        info = {"size": int(m.get_booster().trees_to_dataframe().shape[0])}
        pred = m.predict(Xte_s)
    elif name == "DNN":
        mu, sd = float(ytr.mean()), float(ytr.std() + 1e-6)
        model = nn.Sequential(N.MLP(Xtr.shape[1], 1))
        h = N.fit(model, (N.T(Xtr_s), N.T((ytr - mu) / sd)[:, None]), (N.T(Xva_s), N.T((yva - mu) / sd)[:, None]),
                  nn.functional.mse_loss, C.epochs("dnn"), seed=seed)
        pred = N.predict(model, (N.T(Xte_s),)).ravel() * sd + mu
        info = {"size": h["n_params"]}
    else:
        raise ValueError(name)
    info["train_time_s"] = time.time() - t0
    return np.asarray(pred, dtype=float), info


def run_regression(A: pd.DataFrame, mode: str = "spatial", models=MODELS, include_lst: bool = False,
                   drop_group: str | None = None, tag: str = "main", verbose: bool = True):
    """Returns (predictions, per-fold metrics, pooled metrics).

    Each seed-dependent model is fitted once per seed in C.SEEDS on the same splits. The pooled table holds the
    mean across seeds (R2, RMSE, MAE) with '_sd', '_min', '_max' columns, and the per-fold R2 range (fold_R2_min /
    fold_R2_max, averaged over seeds) so a single collapsed fold is visible (see 03_regression_folds_<mode>.csv).

    include_lst=True adds the same-date LST anomaly as an input. Because SUHII = LST - reference median,
    this makes the target almost a function of an input; it is reported ONLY as a labelled leakage ablation.
    """
    cols = feature_cols(include_lst, drop_group)
    X = Dt.feature_matrix(A, cols)
    y = A["suhii"].to_numpy(dtype=np.float32)
    rng = np.random.default_rng(C.SEED)
    preds, rows = [], []
    for fold, tr, te in Dt.iter_splits(A, mode):
        if te.sum() < 10 or tr.sum() < 100:
            continue
        fit_m, va_m = Dt.inner_split(A, tr, "spatial" if mode == "spatial" else "temporal", rng)
        for name in models:
            for seed in seeds_for(name):
                p, info = fit_predict(name, X[fit_m], y[fit_m], X[va_m], y[va_m], X[te], seed=seed)
                rows.append({"tag": tag, "mode": mode, "fold": fold, "model": name, "seed": seed,
                             **reg_metrics(y[te], p), **info})
                preds.append(pd.DataFrame({"tag": tag, "mode": mode, "fold": fold, "model": name, "seed": seed,
                                           "row": np.flatnonzero(te), "island": A["island"].to_numpy()[te],
                                           "y_true": y[te], "y_pred": p}))
        if verbose:
            print(f"  [{tag}/{mode}] fold {fold}: done", flush=True)
    preds = pd.concat(preds, ignore_index=True)
    folds = pd.DataFrame(rows)
    per_seed = []
    for (m_, sd_), g in preds.groupby(["model", "seed"]):
        f = folds[(folds.model == m_) & (folds.seed == sd_)]
        per_seed.append({"tag": tag, "mode": mode, "model": m_, "seed": sd_, **reg_metrics(g["y_true"], g["y_pred"]),
                         "fold_R2_min": f["R2"].min(), "fold_R2_max": f["R2"].max(),
                         "train_time_s": f["train_time_s"].mean(), "size": f["size"].mean()})
    per_seed = pd.DataFrame(per_seed)
    pool = seed_summary(per_seed, ["tag", "mode", "model"], ["R2", "RMSE", "MAE", "fold_R2_min", "fold_R2_max"],
                        sort_by="RMSE")
    pool["n"] = per_seed.groupby("model")["n"].first().reindex(pool["model"]).to_numpy()
    pool.attrs["per_seed"] = per_seed
    return preds, folds, pool


def group_ablation(A: pd.DataFrame, mode: str = "spatial", model: str = "DNN") -> pd.DataFrame:
    """Variable influence by retraining without one feature group (Section 3.12). Predictive, not causal.

    Mean +- sd over C.SEEDS; delta_R2 is computed per seed (same seed with and without the group)."""
    _, _, base = run_regression(A, mode, models=(model,), tag="all", verbose=False)
    b = base.attrs["per_seed"].set_index("seed")["R2"]
    out = []
    for g in Dt.FEATURE_GROUPS:
        _, _, p = run_regression(A, mode, models=(model,), drop_group=g, tag=f"-{g}", verbose=False)
        w = p.attrs["per_seed"].set_index("seed")["R2"]
        d = (b - w).dropna()
        out.append({"model": model, "group_removed": g, "R2_without": float(w.mean()), "R2_without_sd": float(w.std(ddof=1)) if len(w) > 1 else 0.0,
                    "R2_all": float(b.mean()), "R2_all_sd": float(b.std(ddof=1)) if len(b) > 1 else 0.0,
                    "delta_R2": float(d.mean()), "delta_R2_sd": float(d.std(ddof=1)) if len(d) > 1 else 0.0,
                    "n_seeds": int(len(d))})
    return pd.DataFrame(out).sort_values("delta_R2", ascending=False)


def tree_importance(A: pd.DataFrame) -> pd.DataFrame:
    """Impurity importance from RF and XGBoost fitted on the training period (descriptive only)."""
    cols = feature_cols()
    X, y = Dt.feature_matrix(A, cols), A["suhii"].to_numpy(dtype=np.float32)
    tr = A["train_period"].to_numpy()
    rf = RandomForestRegressor(C.rf_trees(), min_samples_leaf=5, max_features=0.5, n_jobs=-1, random_state=C.SEED).fit(X[tr], y[tr])
    xg = XGBRegressor(n_estimators=C.xgb_trees(), max_depth=6, learning_rate=0.05, subsample=0.8, tree_method="hist",
                      n_jobs=-1, random_state=C.SEED).fit(X[tr], y[tr])
    return pd.DataFrame({"feature": cols, "RF": rf.feature_importances_, "XGB": xg.feature_importances_}).sort_values("RF", ascending=False)
