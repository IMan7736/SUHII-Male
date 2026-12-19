"""Analysis 2 - CNN classification of heat-risk classes (Section 3.6)."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from . import config as C
from . import data as Dt
from . import nn as N
from .metrics import cls_metrics, confusion, seed_summary, seeds_for

MODELS = ("CNN", "RF", "XGB")


def _inputs(A: pd.DataFrame, include_lst: bool):
    Xp = Dt.patch_tensor(A, include_lst=include_lst)                        # (N, C, 5, 5)
    Xa = Dt.feature_matrix(A, Dt.AUX)                                       # met + calendar
    return Xp, Xa


def fit_predict_cls(name, Xp_tr, Xa_tr, y_tr, Xp_va, Xa_va, y_va, Xp_te, Xa_te, seed=C.SEED):
    t0 = time.time()
    mu_c = Xp_tr.mean(axis=(0, 2, 3), keepdims=True)
    sd_c = Xp_tr.std(axis=(0, 2, 3), keepdims=True) + 1e-6
    mu_a, sd_a = Xa_tr.mean(0, keepdims=True), Xa_tr.std(0, keepdims=True) + 1e-6
    f_p = lambda x: (x - mu_c) / sd_c      # noqa: E731
    f_a = lambda x: (x - mu_a) / sd_a      # noqa: E731
    if name == "CNN":
        cnt = np.bincount(y_tr, minlength=3).astype(np.float32)
        w = N.T(cnt.sum() / (3 * np.maximum(cnt, 1)))
        model = N.PatchNet(Xp_tr.shape[1], Xa_tr.shape[1], 3)
        loss = lambda out, y: nn.functional.cross_entropy(out, y, weight=w.to(out.device))   # noqa: E731
        h = N.fit(model, (N.T(f_p(Xp_tr)), N.T(f_a(Xa_tr)), N.T(y_tr, dtype=N.torch.long)),
                  (N.T(f_p(Xp_va)), N.T(f_a(Xa_va)), N.T(y_va, dtype=N.torch.long)), loss, C.epochs("cnn"), seed=seed)
        pred = N.predict(model, (N.T(f_p(Xp_te)), N.T(f_a(Xa_te)))).argmax(1)
        info = {"size": h["n_params"]}
    else:
        flat = lambda xp, xa: np.concatenate([xp.reshape(len(xp), -1), xa], axis=1)    # noqa: E731
        Xtr, Xva, Xte = flat(Xp_tr, Xa_tr), flat(Xp_va, Xa_va), flat(Xp_te, Xa_te)
        if name == "RF":
            m = RandomForestClassifier(C.rf_trees(), min_samples_leaf=3, class_weight="balanced", n_jobs=-1,
                                       random_state=seed).fit(Xtr, y_tr)
            info = {"size": int(sum(e.tree_.node_count for e in m.estimators_))}
        else:
            m = XGBClassifier(n_estimators=C.xgb_trees(), max_depth=6, learning_rate=0.05, subsample=0.8,
                              colsample_bytree=0.8, tree_method="hist", n_jobs=-1, random_state=seed,
                              early_stopping_rounds=30)
            m.fit(Xtr, y_tr, eval_set=[(Xva, y_va)], verbose=False)
            info = {"size": int(m.get_booster().trees_to_dataframe().shape[0])}
        pred = m.predict(Xte)
    info["train_time_s"] = time.time() - t0
    return np.asarray(pred, dtype=int), info


def run_classification(A: pd.DataFrame, mode: str = "spatial", models=MODELS, include_lst: bool = False,
                       tag: str = "main", verbose: bool = True):
    """Returns (per-fold metrics, pooled metrics, pooled confusion matrices, thresholds).

    Every model is fitted once per seed in C.SEEDS; pooled metrics are the mean across seeds with '_sd' columns,
    and the confusion matrix is the one of the first seed."""
    thr = Dt.risk_thresholds(A)
    y = Dt.risk_class(A["suhii"].to_numpy(), thr)
    urban = (A["built_frac"].to_numpy() >= C.URBAN_BUILT_THRESHOLD) & (A["is_reference"].to_numpy() == 0)
    Xp, Xa = _inputs(A, include_lst)
    rng = np.random.default_rng(C.SEED)
    rows = []
    store = {(m, sd): {"y": [], "p": [], "u": []} for m in models for sd in seeds_for(m)}
    for fold, tr, te in Dt.iter_splits(A, mode):
        if te.sum() < 10 or tr.sum() < 100:
            continue
        fit_m, va_m = Dt.inner_split(A, tr, "spatial" if mode == "spatial" else "temporal", rng)
        for name in models:
            for seed in seeds_for(name):
                p, info = fit_predict_cls(name, Xp[fit_m], Xa[fit_m], y[fit_m], Xp[va_m], Xa[va_m], y[va_m],
                                          Xp[te], Xa[te], seed=seed)
                rows.append({"tag": tag, "mode": mode, "fold": fold, "model": name, "seed": seed,
                             **cls_metrics(y[te], p, urban[te]), **info})
                st = store[(name, seed)]
                st["y"].append(y[te]); st["p"].append(p); st["u"].append(urban[te])
        if verbose:
            print(f"  [{tag}/{mode}] fold {fold}: done", flush=True)
    folds = pd.DataFrame(rows)
    per_seed, cms = [], {}
    for (name, seed), s_ in store.items():
        if not s_["y"]:
            continue
        yy, pp, uu = np.concatenate(s_["y"]), np.concatenate(s_["p"]), np.concatenate(s_["u"])
        sub = folds[(folds.model == name) & (folds.seed == seed)]
        per_seed.append({"tag": tag, "mode": mode, "model": name, "seed": seed, **cls_metrics(yy, pp, uu),
                         "train_time_s": sub["train_time_s"].mean(), "size": sub["size"].mean()})
        if seed == seeds_for(name)[0]:
            cms[name] = confusion(yy, pp)
    per_seed = pd.DataFrame(per_seed)
    metric_cols = [c for c in per_seed.columns if c.startswith(("OA", "macroF1", "acc_class"))]
    pool = seed_summary(per_seed, ["tag", "mode", "model"], metric_cols, sort_by="OA", ascending=False)
    pool["n"] = per_seed.groupby("model")["n"].first().reindex(pool["model"]).to_numpy() if "n" in per_seed else np.nan
    pool.attrs["per_seed"] = per_seed
    if {"CNN", "RF"} <= set(models):       # mirrors the CNN-vs-RF gains reported by Yoo et al. (2019)
        c, r = pool.set_index("model").loc["CNN"], pool.set_index("model").loc["RF"]
        pool.attrs["CNN_minus_RF_pp"] = {"overall": 100 * (c.OA - r.OA), "urban": 100 * (c.OA_urban - r.OA_urban)}
    return folds, pool, cms, thr
