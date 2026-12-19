"""Analysis 1 - deep embedded clustering vs k-means for thermal regimes (Section 3.5)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from . import config as C
from . import data as Dt
from . import nn as N

CLUSTER_FEATURES = Dt.TAB_BASE + ["lst_anom", "suhii"]


def _sil(X, labels, rng):
    if len(np.unique(labels)) < 2:
        return np.nan
    n = min(C.SILHOUETTE_SAMPLE, len(X))
    idx = rng.choice(len(X), n, replace=False)
    if len(np.unique(labels[idx])) < 2:
        return np.nan
    return float(silhouette_score(X[idx], labels[idx]))


def _fit_deep(X, k, seed):
    m = N.train_dec(X, k, seed=seed)
    return m


def run_clustering(A: pd.DataFrame, k_range=C.K_RANGE, verbose: bool = True) -> dict:
    rng = np.random.default_rng(C.SEED)
    B = A.dropna(subset=CLUSTER_FEATURES).reset_index(drop=True)
    X = StandardScaler().fit_transform(Dt.feature_matrix(B, CLUSTER_FEATURES)).astype(np.float32)
    sub = rng.choice(len(X), min(len(X), C.CLUSTER_MAX_ROWS), replace=False)
    Xs = X[sub]

    rows = []
    models = {}
    for k in k_range:
        km = KMeans(k, n_init=10, random_state=C.SEED).fit(Xs)
        lab_km = km.predict(X)
        dec = _fit_deep(Xs, k, C.SEED)
        z, lab_dec = N.dec_embed_predict(dec, X)
        for meth, lab, space in (("k-means", lab_km, X), ("DEC", lab_dec, X)):
            rows.append({"method": meth, "k": k, "space": "raw",
                         "silhouette": _sil(space, lab, rng),
                         "davies_bouldin": float(davies_bouldin_score(space, lab)) if len(np.unique(lab)) > 1 else np.nan})
        rows.append({"method": "DEC", "k": k, "space": "latent", "silhouette": _sil(z, lab_dec, rng),
                     "davies_bouldin": float(davies_bouldin_score(z, lab_dec)) if len(np.unique(lab_dec)) > 1 else np.nan})
        models[k] = {"km": km, "dec": dec, "lab_km": lab_km, "lab_dec": lab_dec, "z": z}
        if verbose:
            print(f"  clustering k={k} done")
    scores = pd.DataFrame(rows)

    # k is chosen for BOTH methods in the same (raw, standardised feature) space so the comparison is like for like.
    # DEC's separation is also reported in its own latent space, where it is always higher, and its stability is
    # reported separately: "better separated" and "more stable" are different claims (see 01_cluster_summary.csv).
    def choose(meth):                       # rank-sum of silhouette (high) and Davies-Bouldin (low), raw space
        s = scores[(scores.method == meth) & (scores.space == "raw")].copy()
        s["rank"] = s["silhouette"].rank(ascending=False) + s["davies_bouldin"].rank(ascending=True)
        return int(s.sort_values(["rank", "silhouette"], ascending=[True, False]).iloc[0]["k"])

    k_km, k_dec = choose("k-means"), choose("DEC")
    best = models[k_dec]
    B["cluster_dec"], B["cluster_km"] = best["lab_dec"], models[k_km]["lab_km"]

    prof_cols = ["built_frac", "ndvi", "ndbi", "tree_frac", "lst_anom", "suhii", "t2m_c"]
    profiles = B.groupby("cluster_dec").agg(n=("suhii", "size"), **{c: (c, "mean") for c in prof_cols}).round(3)
    profiles["share_reference"] = B.groupby("cluster_dec")["is_reference"].mean().round(3)
    by_island = pd.crosstab(B["island"], B["cluster_dec"], normalize="index").round(3)

    # ---- stability: re-train on resampled subsets, compare labels on a fixed evaluation set (ARI)
    ev = rng.choice(len(X), min(len(X), 5000), replace=False)
    stab = []
    for b in range(C.N_STABILITY):
        rs = np.random.default_rng(C.SEED + 100 + b)
        bs = rs.choice(len(X), min(len(Xs), int(0.8 * len(X))), replace=False)
        km_b = KMeans(k_km, n_init=5, random_state=b).fit(X[bs])
        dec_b = _fit_deep(X[bs], k_dec, C.SEED + 100 + b)
        _, lab_b = N.dec_embed_predict(dec_b, X[ev])
        stab.append({"resample": b,
                     "ARI_kmeans": adjusted_rand_score(models[k_km]["lab_km"][ev], km_b.predict(X[ev])),
                     "ARI_DEC": adjusted_rand_score(best["lab_dec"][ev], lab_b)})
    stability = pd.DataFrame(stab)

    def _score(meth, space, k):
        r = scores[(scores.method == meth) & (scores.space == space) & (scores.k == k)]
        return (float(r["silhouette"].iloc[0]), float(r["davies_bouldin"].iloc[0])) if len(r) else (np.nan, np.nan)
    summary = []
    for meth, k, col in (("k-means", k_km, "ARI_kmeans"), ("DEC", k_dec, "ARI_DEC")):
        sil_raw, db_raw = _score(meth, "raw", k)
        sil_lat, db_lat = _score(meth, "latent", k) if meth == "DEC" else (np.nan, np.nan)
        summary.append({"method": meth, "k_chosen": k, "selection_space": "raw (standardised features)",
                        "silhouette_raw": sil_raw, "davies_bouldin_raw": db_raw,
                        "silhouette_latent": sil_lat, "davies_bouldin_latent": db_lat,
                        "stability_ARI_mean": float(stability[col].mean()), "stability_ARI_sd": float(stability[col].std(ddof=1)),
                        "stability_ARI_min": float(stability[col].min()), "n_resamples": int(len(stability))})
    summary = pd.DataFrame(summary)

    z2 = PCA(2, random_state=C.SEED).fit_transform(best["z"])
    return {"scores": scores, "k_dec": k_dec, "k_kmeans": k_km, "frame": B, "profiles": profiles,
            "by_island": by_island, "stability": stability, "summary": summary, "latent2d": z2}
