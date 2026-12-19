"""Figures listed in Section 3.13 (matplotlib only). Every function saves a PNG and returns its path."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import config as C  # noqa: E402
from . import data as Dt  # noqa: E402

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False,
                     "axes.spines.right": False})


def _save(fig, name):
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = C.FIG_DIR / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def timeseries(A):
    fig, ax = plt.subplots(figsize=(9, 3.8))
    g = A[A["is_reference"] == 0].groupby(["island", "date"])["suhii"].mean().reset_index()
    for isl, d in g.groupby("island"):
        ax.plot(d["date"], d["suhii"], "o-", ms=3, lw=0.8, label=isl)
    ax.axhline(0, c="k", lw=0.6)
    ax.set(ylabel="mean SUHII (K)", title="Surface urban heat island intensity by island (daytime)")
    ax.legend(ncol=4, fontsize=8)
    return _save(fig, "01_suhii_timeseries")


def suhii_maps(A, n_dates=4):
    dates = A.groupby("date").size().sort_values(ascending=False).index[:n_dates]
    fig, axes = plt.subplots(1, len(dates), figsize=(3.6 * len(dates), 3.4), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    vmax = np.nanpercentile(A["suhii"], 97)
    for ax, d in zip(axes, sorted(dates)):
        g = A[A["date"] == d]
        sc = ax.scatter(g["lon"], g["lat"], c=g["suhii"], s=6, cmap="RdYlBu_r", vmin=-vmax, vmax=vmax)
        ax.set_title(str(pd.Timestamp(d).date()), fontsize=9)
    fig.colorbar(sc, ax=axes, shrink=0.8, label="SUHII (K)")
    return _save(fig, "02_suhii_maps")


def clusters(res):
    B, z2, k = res["frame"], res["latent2d"], res["k_dec"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    sc = ax[0].scatter(z2[:, 0], z2[:, 1], c=B["cluster_dec"], s=4, cmap="tab10")
    ax[0].set(title=f"DEC latent space (PCA), k={k}", xlabel="PC1", ylabel="PC2")
    prof = res["profiles"].drop(columns=["n", "share_reference"], errors="ignore")
    z = (prof - prof.mean()) / (prof.std(ddof=0) + 1e-9)
    im = ax[1].imshow(z.T.to_numpy(), aspect="auto", cmap="coolwarm", vmin=-2, vmax=2)
    ax[1].set_xticks(range(len(z))); ax[1].set_xticklabels([f"C{i}" for i in z.index])
    ax[1].set_yticks(range(z.shape[1])); ax[1].set_yticklabels(z.columns, fontsize=8)
    ax[1].set_title("Cluster profiles (z-scored means)"); ax[1].grid(False)
    fig.colorbar(im, ax=ax[1], shrink=0.8)
    return _save(fig, "03_clusters")


def cluster_scores(res):
    s = res["scores"]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for (m, sp), g in s.groupby(["method", "space"]):
        ax[0].plot(g["k"], g["silhouette"], "o-", label=f"{m} ({sp})")
        ax[1].plot(g["k"], g["davies_bouldin"], "o-", label=f"{m} ({sp})")
    ax[0].set(title="Silhouette (higher = better)", xlabel="k"); ax[1].set(title="Davies-Bouldin (lower = better)", xlabel="k")
    ax[0].legend(fontsize=7)
    return _save(fig, "03b_cluster_selection")


def confusion_matrices(cms, thr, name="04_confusion"):
    fig, axes = plt.subplots(1, len(cms), figsize=(3.6 * len(cms), 3.4))
    axes = np.atleast_1d(axes)
    for ax, (m, cm) in zip(axes, cms.items()):
        pct = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(pct, cmap="Blues", vmin=0, vmax=1); ax.grid(False)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{pct[i, j]:.2f}\n({cm[i, j]})", ha="center", va="center", fontsize=8)
        ax.set_xticks(range(3)); ax.set_xticklabels(Dt.CLASS_NAMES); ax.set_yticks(range(3)); ax.set_yticklabels(Dt.CLASS_NAMES)
        ax.set(title=m, xlabel="predicted", ylabel="observed")
    fig.suptitle(f"Heat-risk classes (SUHII tertiles {thr[0]:.2f} / {thr[1]:.2f} K)", y=1.02, fontsize=10)
    return _save(fig, name)


def pred_vs_obs(preds, model, name="05_pred_vs_obs"):
    g = preds[preds["model"] == model]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
    ax[0].hexbin(g["y_true"], g["y_pred"], gridsize=40, cmap="viridis", mincnt=1)
    lim = [g["y_true"].min(), g["y_true"].max()]
    ax[0].plot(lim, lim, "r--", lw=1); ax[0].set(xlabel="observed SUHII (K)", ylabel="predicted (K)", title=f"{model}: predicted vs observed")
    ax[1].hist(g["y_pred"] - g["y_true"], bins=50, color="#4c78a8")
    ax[1].set(xlabel="residual (K)", title="Residuals")
    return _save(fig, name)


def importance(tree_imp, ablation):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    t = tree_imp.head(12).iloc[::-1]
    ax[0].barh(t["feature"], t["RF"], label="RF", alpha=0.8); ax[0].barh(t["feature"], t["XGB"], label="XGB", alpha=0.5)
    ax[0].set_title("Tree-model importance (predictive, not causal)"); ax[0].legend(fontsize=8)
    ax[1].barh(ablation["group_removed"], ablation["delta_R2"], color="#e45756")
    ax[1].set(title="DNN: R$^2$ lost when a feature group is removed", xlabel=r"$\Delta R^2$")
    return _save(fig, "06_importance")


def model_zoo(per_island, pooled):
    piv = per_island.pivot(index="island", columns="model", values="RMSE")
    order = pooled["model"].tolist()
    piv = piv[[m for m in order if m in piv.columns]]
    fig, ax = plt.subplots(figsize=(9, 4))
    piv.plot.bar(ax=ax, width=0.85); ax.set(ylabel="RMSE (K)", title="Model zoo: next-acquisition SUHII RMSE by island")
    ax.legend(fontsize=7, ncol=4); plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    return _save(fig, "07_model_zoo")


def gapfill_maps(frame, per_island=None):
    """Before/after map for the date whose urban pixels are closest to half gap-filled."""
    u = frame[frame["is_reference"] == 0]
    share = u.groupby("date")["gap_filled"].mean()
    n = u.groupby("date").size()
    share = share[n >= 0.5 * n.max()]
    d = (share - 0.5).abs().sort_values().index[0] if len(share) else u["date"].iloc[0]
    g = u[u["date"] == d]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharex=True, sharey=True)
    vmin, vmax = np.nanpercentile(g["lst_gf"], [2, 98])
    ax[0].scatter(g["lon"], g["lat"], c="lightgrey", s=8)
    ax[0].scatter(g["lon"], g["lat"], c=g["lst"], s=8, cmap="inferno", vmin=vmin, vmax=vmax)
    ax[0].set_title(f"Observed (grey = masked), {pd.Timestamp(d).date()}", fontsize=9)
    sc = ax[1].scatter(g["lon"], g["lat"], c=g["lst_gf"], s=8, cmap="inferno", vmin=vmin, vmax=vmax)
    ax[1].set_title("After CNN gap-filling", fontsize=9)
    fig.colorbar(sc, ax=ax.tolist(), shrink=0.8, label="LST (K)")
    fig.savefig(C.FIG_DIR / "08_gapfill_before_after.png", bbox_inches="tight") if C.FIG_DIR.exists() else None
    plt.close(fig)
    return C.FIG_DIR / "08_gapfill_before_after.png"


def gapfill_accuracy(per_island):
    col = f"within_{C.GAP_TOL_K:g}K"
    fig, ax = plt.subplots(figsize=(7, 3.4))
    g = per_island.sort_values(col)
    ax.barh(g["island"], g[col], color="#54a24b")
    ax.axvline(0.8, c="r", ls="--", lw=1, label="80% (Kustura et al., 2025)")
    ax.set(xlim=(0, 1), xlabel=f"share of held-out pixels with |error| <= {C.GAP_TOL_K:g} K",
           title="Gap-filling CNN: leave-one-island-out accuracy")
    ax.legend(fontsize=8)
    return _save(fig, "08b_gapfill_accuracy")


def sensitivity(summary):
    s = summary[summary["metric"].str.startswith("mean urban SUHII") & ~summary["metric"].str.contains("range")].copy()
    s = s.dropna(subset=["delta_pct"])
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(s) + 1.5))
    lab = s["test"] + ": " + s["variant"].str.slice(0, 48)
    ax.barh(lab.iloc[::-1], s["delta_pct"].iloc[::-1], color=np.where(s["delta_pct"].iloc[::-1] >= 0, "#e45756", "#4c78a8"))
    ax.axvline(0, c="k", lw=0.8)
    ax.set(xlabel="change in mean urban SUHII vs baseline (%)", title="Sensitivity of the estimate to processing choices")
    ax.tick_params(axis="y", labelsize=7)
    return _save(fig, "09_sensitivity")
