"""Section 3.9 - CNN reconstruction of cloud-masked LST (regression CNN on 5 x 5 patches).

Training reference. The draft names ECOSTRESS, which is not in the Earth Engine catalogue. The default here is
self-supervised: the network is trained and validated on the Landsat pixels that ARE valid (clear, QC-passed) and then
asked to predict the pixels that are not. Evaluation is always on held-out valid pixels of an island the model
never saw (leave-one-island-out). Caveat: a model trained only on clear-sky pixels learns the clear-sky relation, so
unless the weather inputs carry the cloud signal it cannot recover cloud-related cooling - see the README.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch.nn as nn

from . import config as C
from . import data as Dt
from . import nn as N
from .metrics import reg_metrics

GAP_BANDS = ("ndvi", "ndwi", "ndbi", "bsi", "lc")
GAP_AUX = Dt.AUX + Dt.LANDCOVER


def run_gapfill(D: pd.DataFrame, variant: Dt.Variant = Dt.Variant(), verbose: bool = True) -> dict:
    X = Dt.with_suhii(D, variant)
    Xp = Dt.patch_tensor(X, bands=GAP_BANDS)
    Xa = Dt.feature_matrix(X, GAP_AUX)
    lst = X["lst"].to_numpy(dtype=np.float32)
    valid = X["valid"].to_numpy()
    isl = X["island"].to_numpy()
    rng = np.random.default_rng(C.SEED)

    pred_all = np.full(len(X), np.nan, dtype=np.float32)
    rows, seed_rows = [], []
    for name in sorted(np.unique(isl)):
        te_all = isl == name
        tr = valid & ~te_all
        if tr.sum() < 200 or (valid & te_all).sum() < 5:
            continue
        fit_m, va_m = Dt.inner_split(X, tr, "spatial", rng)
        mu_c, sd_c = Xp[fit_m].mean((0, 2, 3), keepdims=True), Xp[fit_m].std((0, 2, 3), keepdims=True) + 1e-6
        mu_a, sd_a = Xa[fit_m].mean(0, keepdims=True), Xa[fit_m].std(0, keepdims=True) + 1e-6
        mu, sd = float(lst[fit_m].mean()), float(lst[fit_m].std() + 1e-6)
        f = lambda m: (N.T((Xp[m] - mu_c) / sd_c), N.T((Xa[m] - mu_a) / sd_a))   # noqa: E731
        ps = []
        for seed in C.SEEDS:                       # seed ensemble: the reconstruction is the mean over seeds
            model = N.PatchNet(Xp.shape[1], Xa.shape[1], 1)
            N.fit(model, (*f(fit_m), N.T((lst[fit_m] - mu) / sd)[:, None]), (*f(va_m), N.T((lst[va_m] - mu) / sd)[:, None]),
                  nn.functional.huber_loss, C.epochs("gap"), seed=seed)
            ps.append(N.predict(model, f(te_all)).ravel() * sd + mu)
        p = np.mean(ps, axis=0)
        pred_all[te_all] = p
        ok = valid[te_all]
        for seed, p_s in zip(C.SEEDS, ps):          # accuracy of each single-seed model on held-out valid pixels
            e = p_s[ok] - lst[te_all][ok]
            seed_rows.append({"island": name, "seed": seed, "n_valid_test": int(ok.sum()),
                              f"within_{C.GAP_TOL_K:g}K": float((np.abs(e) <= C.GAP_TOL_K).mean()),
                              "RMSE": float(np.sqrt(np.mean(e ** 2)))})
        err = p[ok] - lst[te_all][ok]
        rows.append({"island": name, "n_valid_test": int(ok.sum()), "n_gap": int((~ok).sum()),
                     "within_1K": float((np.abs(err) <= 1).mean()), "within_2K": float((np.abs(err) <= 2).mean()),
                     f"within_{C.GAP_TOL_K:g}K": float((np.abs(err) <= C.GAP_TOL_K).mean()),
                     "bias": float(err.mean()), **{k: v for k, v in reg_metrics(lst[te_all][ok], p[ok]).items() if k != "n"}})
        if verbose:
            print(f"  [gap-fill] {name}: within {C.GAP_TOL_K:g} K = {rows[-1][f'within_{C.GAP_TOL_K:g}K']:.2f}")
    per_island = pd.DataFrame(rows)
    tol = f"within_{C.GAP_TOL_K:g}K"
    w = per_island["n_valid_test"]
    pooled = {c: float(np.average(per_island[c], weights=w)) for c in ["within_1K", "within_2K", tol, "bias", "RMSE", "MAE", "R2"]}
    sr = pd.DataFrame(seed_rows)                    # spread of single-seed models (pooled over islands, per seed)
    per_seed = sr.groupby("seed").apply(lambda g: pd.Series({tol: np.average(g[tol], weights=g["n_valid_test"]),
                                                             "RMSE": np.average(g["RMSE"], weights=g["n_valid_test"])}))
    pooled.update({f"{tol}_single_seed_mean": float(per_seed[tol].mean()), f"{tol}_single_seed_sd": float(per_seed[tol].std(ddof=1)) if len(per_seed) > 1 else 0.0,
                   "RMSE_single_seed_mean": float(per_seed["RMSE"].mean()), "RMSE_single_seed_sd": float(per_seed["RMSE"].std(ddof=1)) if len(per_seed) > 1 else 0.0,
                   "n_seeds": int(len(per_seed))})

    lst_gf = np.where(valid, lst, pred_all)
    X["lst_gf"] = lst_gf
    X["gap_filled"] = (~valid) & np.isfinite(pred_all)
    allsky = Dt.with_suhii(D, variant, lst=lst_gf, valid=np.isfinite(lst_gf))
    allsky["gap_filled"] = X["gap_filled"].to_numpy()
    return {"per_island": per_island, "pooled": pooled, "frame": X, "allsky": allsky,
            "share_filled": float(X["gap_filled"].mean())}
