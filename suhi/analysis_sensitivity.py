"""Section 3.11 - how much does the estimated heat island intensity depend on processing choices?

Every test recomputes SUHII under one changed choice and compares it with the baseline
(FVC emissivity, QC on, clear-sky pixels, all reference islands). Published effects from the draft's
literature review are shown next to our numbers for orientation; they are NOT targets.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from . import data as Dt
from .analysis_regression import run_regression

LIT = {
    "clear-sky sampling": "Yang et al. (2024): clear-sky sampling inflates tropical daytime SUHII by ~30%",
    "quality control": "Lai et al. (2018): QC flags shift SUHII by 24.3% (day) / 29.9% (night)",
    "emissivity model": "Garzon et al. (2021): explained variance 0.78 -> 0.26 across emissivity models",
    "reference choice": "design test - no published benchmark",
    "seasonal coverage": "Lai et al. (2018): largest QC differences in transitional seasons",
    "gap-filled vs cloud-free": "Kustura et al. (2025) gap-filling; Yang et al. (2024) clear-sky bias",
    "mixed pixels": "design test - no published benchmark",
}


def _urban(X: pd.DataFrame) -> pd.DataFrame:
    return X[X["valid"] & (X["is_reference"] == 0) & np.isfinite(X["suhii"])]


def _mean(X) -> tuple[float, int]:
    u = _urban(X)
    return float(u["suhii"].mean()) if len(u) else np.nan, int(len(u))


def _frame(X: pd.DataFrame) -> pd.DataFrame:
    return X[X["valid"] & np.isfinite(X["suhii"])].reset_index(drop=True)


def _r2(A: pd.DataFrame, models=("MLR", "RF")) -> dict:
    _, _, pool = run_regression(A, "temporal", models=models, verbose=False, tag="sens")
    return dict(zip(pool["model"], pool["R2"]))


def run_sensitivity(D: pd.DataFrame, gap: dict | None = None, verbose: bool = True) -> dict:
    rows, islands = [], []

    base_X = Dt.with_suhii(D, Dt.Variant())
    base_mean, base_n = _mean(base_X)
    A_base = _frame(base_X)

    def add(test, variant, metric, value, base, n=None, pct=True, note=""):
        d = value - base if np.isfinite(value) and np.isfinite(base) else np.nan
        rows.append({"test": test, "variant": variant, "metric": metric, "value": value, "baseline": base, "delta": d,
                     "delta_pct": 100 * d / abs(base) if pct and np.isfinite(d) and base else np.nan, "n": n,
                     "note": note, "literature": LIT.get(test, "")})

    def island_means(X, label):
        u = _urban(X)
        for isl, g in u.groupby("island"):
            islands.append({"variant": label, "island": isl, "mean_suhii": float(g["suhii"].mean()), "n": len(g)})

    island_means(base_X, "baseline")
    M = "mean urban SUHII (K)"
    if verbose:
        print(f"  baseline mean urban SUHII = {base_mean:.3f} K (n={base_n:,})")

    # ---- 1. clear-sky sampling ------------------------------------------------------------------
    clear_share = 1 - D.groupby(["date", "is_urban"])["cloud_any"].mean().unstack()
    if {True, False} <= set(clear_share.columns):
        ok = clear_share.index[(clear_share[True] >= 0.8) & (clear_share[False] >= 0.8)]
        sub = base_X[base_X["date"].isin(ok)]
        m, n = _mean(sub)
        add("clear-sky sampling", "near-clear dates only (>=80% clear in urban AND reference)", M, m, base_mean, n,
            note=f"{len(ok)} of {clear_share.shape[0]} dates")
        cloudy = clear_share.index[clear_share[True] < 0.5]
        m, n = _mean(base_X[base_X["date"].isin(cloudy)])
        add("clear-sky sampling", "cloudy dates only (<50% of urban pixels clear)", M, m, base_mean, n,
            note=f"{len(cloudy)} dates; surviving pixels are a biased subset")
    if gap is not None:
        m, n = _mean(gap["allsky"])
        add("clear-sky sampling", "all-sky (cloud gaps filled by CNN)", M, m, base_mean, n,
            note=f"{100 * gap['share_filled']:.0f}% of pixel-dates reconstructed")

    # ---- 2. quality control -----------------------------------------------------------------------
    X = Dt.with_suhii(D, Dt.Variant(qc=False)); m, n = _mean(X)
    add("quality control", "QC off (cloud mask only)", M, m, base_mean, n); island_means(X, "QC off")

    # ---- 3. emissivity ----------------------------------------------------------------------------
    X = Dt.with_suhii(D, Dt.Variant(emis="alt")); m, n = _mean(X)
    add("emissivity model", "class-based (WorldCover) emissivity", M, m, base_mean, n); island_means(X, "class-based emissivity")
    r_base, r_prod = _r2(A_base), _r2(_frame(X))
    for mod in r_base:
        add("emissivity model", f"{mod}: class-based emissivity", f"R2 of SUHII ~ surface+weather ({mod}, temporal hold-out)",
            r_prod[mod], r_base[mod], pct=False)

    # ---- 4. reference choice ------------------------------------------------------------------------
    refs = sorted(D.loc[D["is_reference"] == 1, "island"].unique())
    ref_rows = []
    if len(refs) >= 3:
        rng = np.random.default_rng(C.SEED)
        sets = [tuple(r for r in refs if r != out) for out in refs]
        for _ in range(C.N_REF_SUBSETS):
            k = int(rng.integers(max(2, len(refs) // 2), len(refs)))
            sets.append(tuple(sorted(rng.choice(refs, k, replace=False))))
        for s in sets:
            X = Dt.with_suhii(D, Dt.Variant(ref_islands=s))
            m, n = _mean(X)
            ref_rows.append({"n_ref_islands": len(s), "reference_set": ",".join(s), "mean_urban_suhii": m})
        rr = pd.DataFrame(ref_rows)
        add("reference choice", f"range over {len(rr)} reference subsets (max-min)", M + " range",
            float(rr["mean_urban_suhii"].max() - rr["mean_urban_suhii"].min()), 0.0, len(rr), pct=False,
            note=f"min {rr['mean_urban_suhii'].min():.2f}, max {rr['mean_urban_suhii'].max():.2f} K; baseline {base_mean:.2f} K")
    ref_table = pd.DataFrame(ref_rows)

    # ---- 5. seasonal coverage -----------------------------------------------------------------------
    u_all = D[D["is_reference"] == 0]
    season_rows = []
    for s, g in base_X[base_X["is_reference"] == 0].groupby("season"):
        n_all = int((u_all["season"] == s).sum())
        gv = g[g["valid"] & np.isfinite(g["suhii"])]
        season_rows.append({"season": s, "pixel_dates": n_all, "valid": len(gv),
                            "valid_share": len(gv) / max(n_all, 1),
                            "cloud_free_share": 1 - float(u_all.loc[u_all["season"] == s, "cloud_any"].mean()),
                            "mean_suhii": float(gv["suhii"].mean()) if len(gv) else np.nan})
    season_table = pd.DataFrame(season_rows)
    tr = base_X[base_X["season"].isin(C.TRANSITIONAL)]
    m, n = _mean(tr)
    add("seasonal coverage", "transitional seasons only", M, m, base_mean, n,
        note="share of valid pixel-dates by season in season_table")

    # ---- 6. gap-filled vs cloud-free regression ------------------------------------------------------
    if gap is not None:
        A_all = _frame(gap["allsky"])
        r_cf = _r2(A_base, ("RF", "DNN"))
        r_gf = _r2(A_all, ("RF", "DNN"))
        for mod in r_cf:
            add("gap-filled vs cloud-free", f"{mod}: all-sky (gap-filled) surface",
                f"R2 of SUHII ~ surface+weather ({mod}, temporal hold-out)", r_gf[mod], r_cf[mod], pct=False,
                note=f"cloud-free n={len(A_base):,}; all-sky n={len(A_all):,}")

    # ---- 7. mixed pixels ---------------------------------------------------------------------------------
    X = Dt.with_suhii(D, Dt.Variant(purity=0.9)); m, n = _mean(X)
    add("mixed pixels", "land share >= 90% in the central 3x3", M, m, base_mean, n,
        note="100 m thermal footprint covers ~3x3 of the 30 m grid"); island_means(X, "pure-land pixels")

    return {"summary": pd.DataFrame(rows), "island_means": pd.DataFrame(islands), "season_table": season_table,
            "reference_sets": ref_table, "baseline_mean": base_mean}
