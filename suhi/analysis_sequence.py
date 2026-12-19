"""Analysis 4 - LSTM next-acquisition forecast and the full model zoo (Sections 3.8)."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch.nn as nn

from . import config as C
from . import data as Dt
from . import nn as N
from .analysis_regression import fit_predict
from .metrics import reg_metrics, seed_summary, seeds_for

ZOO = ("Persistence", "MLR", "RF", "XGB", "DNN", "CNN", "LSTM")


def _fit_lstm(S, tr, va, te, seed=C.SEED):
    Xs, Xa, y = S["X_seq"], S["X_aux"], S["y"]
    mu_s, sd_s = Xs[tr].mean((0, 1), keepdims=True), Xs[tr].std((0, 1), keepdims=True) + 1e-6
    mu_a, sd_a = Xa[tr].mean(0, keepdims=True), Xa[tr].std(0, keepdims=True) + 1e-6
    mu, sd = float(y[tr].mean()), float(y[tr].std() + 1e-6)
    f = lambda m: (N.T((Xs[m] - mu_s) / sd_s), N.T((Xa[m] - mu_a) / sd_a))   # noqa: E731
    model = N.SeqNet(Xs.shape[2], Xa.shape[1])
    h = N.fit(model, (*f(tr), N.T((y[tr] - mu) / sd)[:, None]), (*f(va), N.T((y[va] - mu) / sd)[:, None]),
              nn.functional.mse_loss, C.epochs("lstm"), seed=seed)
    return N.predict(model, f(te)).ravel() * sd + mu, {"size": h["n_params"], "train_time_s": h["train_time_s"]}


def _fit_cnn_reg(Xp, Xa, y, tr, va, te, seed=C.SEED):
    mu_c, sd_c = Xp[tr].mean((0, 2, 3), keepdims=True), Xp[tr].std((0, 2, 3), keepdims=True) + 1e-6
    mu_a, sd_a = Xa[tr].mean(0, keepdims=True), Xa[tr].std(0, keepdims=True) + 1e-6
    mu, sd = float(y[tr].mean()), float(y[tr].std() + 1e-6)
    f = lambda m: (N.T((Xp[m] - mu_c) / sd_c), N.T((Xa[m] - mu_a) / sd_a))   # noqa: E731
    model = N.PatchNet(Xp.shape[1], Xa.shape[1], 1)
    h = N.fit(model, (*f(tr), N.T((y[tr] - mu) / sd)[:, None]), (*f(va), N.T((y[va] - mu) / sd)[:, None]),
              nn.functional.mse_loss, C.epochs("cnn"), seed=seed)
    return N.predict(model, f(te)).ravel() * sd + mu, {"size": h["n_params"], "train_time_s": h["train_time_s"]}


def run_sequence(A: pd.DataFrame, mode: str = "temporal", models=ZOO, verbose: bool = True):
    """All models are scored on the SAME rows: pixel-dates that have L previous valid acquisitions.

    Static models (MLR/RF/XGB/DNN/CNN) see only the target date's surface + weather, the LSTM additionally
    sees the previous L acquisitions. The persistence baseline (next = previous value) is reported with every split.
    """
    S = Dt.build_sequences(A)
    meta, y = S["meta"], S["y"]
    Xtab = Dt.feature_matrix(meta, Dt.TAB_BASE)
    Xp, Xa = Dt.patch_tensor(meta), Dt.feature_matrix(meta, Dt.AUX)
    rng = np.random.default_rng(C.SEED)
    preds, rows = [], []
    for fold, tr, te in Dt.iter_splits(meta, mode):
        if te.sum() < 10 or tr.sum() < 100:
            continue
        fit_m, va_m = Dt.inner_split(meta, tr, "spatial" if mode == "spatial" else "temporal", rng)
        for name in models:
            for seed in seeds_for(name):
                if name == "Persistence":
                    p, info = meta["suhii_prev"].to_numpy()[te], {"size": 0, "train_time_s": 0.0}
                elif name == "LSTM":
                    p, info = _fit_lstm(S, fit_m, va_m, te, seed=seed)
                elif name == "CNN":
                    p, info = _fit_cnn_reg(Xp, Xa, y, fit_m, va_m, te, seed=seed)
                else:
                    p, info = fit_predict(name, Xtab[fit_m], y[fit_m], Xtab[va_m], y[va_m], Xtab[te], seed=seed)
                rows.append({"mode": mode, "fold": fold, "model": name, "seed": seed, **reg_metrics(y[te], p), **info})
                preds.append(pd.DataFrame({"mode": mode, "fold": fold, "model": name, "seed": seed,
                                           "island": meta["island"].to_numpy()[te], "y_true": y[te], "y_pred": p}))
        if verbose:
            print(f"  [sequence/{mode}] fold {fold}: done", flush=True)
    preds = pd.concat(preds, ignore_index=True)
    folds = pd.DataFrame(rows)
    per_seed = []
    for (m, sd_), g in preds.groupby(["model", "seed"]):
        sub = folds[(folds.model == m) & (folds.seed == sd_)]
        per_seed.append({"mode": mode, "model": m, "seed": sd_, **reg_metrics(g["y_true"], g["y_pred"]),
                         "train_time_s": sub["train_time_s"].mean(), "size": sub["size"].mean()})
    per_seed = pd.DataFrame(per_seed)
    rmse_p = float(per_seed.loc[per_seed.model == "Persistence", "RMSE"].iloc[0]) if "Persistence" in set(per_seed.model) else np.nan
    per_seed["skill_vs_persistence"] = 1 - per_seed["RMSE"] / rmse_p
    pool = seed_summary(per_seed, ["mode", "model"], ["R2", "RMSE", "MAE", "skill_vs_persistence"], sort_by="RMSE")
    pool["n"] = per_seed.groupby("model")["n"].first().reindex(pool["model"]).to_numpy()
    static = pool[pool.model.isin(["MLR", "RF", "XGB", "DNN", "CNN"])]
    best_static = static.iloc[0]["model"] if len(static) else None
    return {"preds": preds, "folds": folds, "pooled": pool, "per_seed": per_seed, "best_static": best_static,
            "per_island": _per_island(preds), "n_rows": int(len(meta))}


def _per_island(preds: pd.DataFrame) -> pd.DataFrame:
    """Per model and island: metrics per seed, then mean +- sd across seeds."""
    rows = []
    for (m, isl, sd_), g in preds.groupby(["model", "island", "seed"]):
        rows.append({"model": m, "island": isl, "seed": sd_, **reg_metrics(g["y_true"], g["y_pred"])})
    return seed_summary(pd.DataFrame(rows), ["model", "island"], ["R2", "RMSE", "MAE"])
