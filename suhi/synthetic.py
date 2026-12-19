"""Synthetic panel with exactly the schema Stage 1 produces.

FOR PIPELINE TESTING ONLY. The numbers have no scientific meaning: the generator bakes in a
plausible structure (urban islands warmer, more cloud over built-up land, QC noise, emissivity
offset) so that every analysis has something to find, but any "result" is an artefact of the
generator. Use it to check the code runs, not to write the report.

    python -m suhi.synthetic            # writes data/panel_synthetic.parquet
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .data import PATCH_BANDS, patch_columns

ISLANDS = {   # name: (is_reference, n_points, lon, lat, mean built share)
    "Male": (0, 200, 73.509, 4.177, 0.70),
    "Hulhumale": (0, 200, 73.545, 4.225, 0.50),
    "Hulhule": (0, 120, 73.530, 4.190, 0.40),
    "Vilimale": (0, 100, 73.485, 4.166, 0.45),
    **{f"Ref{i:02d}": (1, 90, 73.40 + 0.04 * i, 4.35 + 0.01 * i, 0.02) for i in range(1, 7)},
}


def make_synthetic(n_dates: int = 60, seed: int = C.SEED, point_scale: float = 1.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    # ---------------- points
    pts = []
    for name, (is_ref, n, lon, lat, bmean) in ISLANDS.items():
        n = max(30, int(n * point_scale))
        built = np.clip(rng.beta(4 * bmean + 0.2, 4 * (1 - bmean) + 0.2, n) + (0 if is_ref else 0.05), 0, 1)
        tree = np.clip((1 - built) * rng.uniform(0.3, 0.8, n), 0, 1)
        veg = np.clip(1 - built - tree, 0, 1) * rng.uniform(0.2, 0.7, n)
        water = np.clip(rng.beta(1, 8, n), 0, 0.5)
        pts.append(
            pd.DataFrame(
                {
                    "point_id": [f"{name.lower()}_{i:04d}" for i in range(n)],
                    "island": name, "is_reference": is_ref,
                    "lon": lon + rng.normal(0, 0.004, n), "lat": lat + rng.normal(0, 0.004, n),
                    "built_frac": built, "tree_frac": tree, "veg_frac": veg,
                    "bare_frac": np.clip(1 - built - tree - veg, 0, 1) * 0.5, "water_frac": water,
                    "edge_density": np.clip(rng.beta(2, 5, n) + 0.2 * built, 0, 1),
                    "class_richness": rng.integers(1, 6, n).astype(float),
                    "ndvi_base": 0.65 - 0.85 * built + rng.normal(0, 0.05, n),
                }
            )
        )
    P = pd.concat(pts, ignore_index=True)
    n_pt = len(P)

    # ---------------- dates (roughly the Landsat 8/9 cadence over 2014-2025)
    all_days = pd.date_range("2014-01-01", "2025-12-31", freq="D")
    dates = np.sort(rng.choice(all_days.values, size=n_dates, replace=False))
    dates = pd.to_datetime(dates)
    doy = dates.dayofyear.to_numpy()
    season = np.sin(2 * np.pi * (doy - 80) / 365.25)
    cloud_d = np.clip(rng.beta(2, 3, n_dates) + 0.15 * (season < -0.3) , 0, 0.97)
    t2m = 300.4 + 0.8 * season + rng.normal(0, 0.5, n_dates)
    wind = np.abs(rng.normal(4.5, 1.8, n_dates))
    rain = rng.exponential(2.0, n_dates) * cloud_d ** 2 * 6

    def bc(x):  # (n_dates,) -> (n_pt, n_dates)
        return np.broadcast_to(x[None, :], (n_pt, n_dates))

    built = P["built_frac"].to_numpy()[:, None]
    ndvi_b = P["ndvi_base"].to_numpy()[:, None]
    ndvi = ndvi_b + 0.04 * bc(season) + rng.normal(0, 0.03, (n_pt, n_dates))

    sunny = 1 - bc(cloud_d)
    lst_true = (bc(t2m) + 3.5 + 5.0 * sunny
                + built * (1.0 + 2.6 * sunny) * (1 - 0.05 * bc(wind))
                - 1.8 * ndvi + rng.normal(0, 0.4, (n_pt, n_dates)))
    # cloud: more obscuring over built-up pixels; cloud-top contamination
    p_cloud = np.clip(bc(cloud_d) * (1 + 0.5 * built) + 0.02, 0, 0.98)
    u = rng.random((n_pt, n_dates))
    cloud = u < p_cloud
    shadow = (~cloud) & (rng.random((n_pt, n_dates)) < 0.03 * bc(cloud_d))
    cirrus = rng.random((n_pt, n_dates)) < 0.03
    dilated = (~cloud) & (rng.random((n_pt, n_dates)) < 0.25 * bc(cloud_d))
    bad = cloud | shadow | cirrus | dilated
    lst_obs = np.where(cloud, lst_true - rng.uniform(5, 12, (n_pt, n_dates)), lst_true)
    st_qa = 0.6 + rng.gamma(2.0, 0.30 + 0.35 * bc(cloud_d), (n_pt, n_dates))
    poor = st_qa > C.BTD_RANGE[1]
    lst_fvc = lst_obs + rng.normal(0, 0.15, (n_pt, n_dates)) + np.where(poor, rng.normal(0.8, 1.5, poor.shape), 0)
    lst_prod = lst_fvc + 0.3 + 0.8 * built - 0.4 * ndvi_b + rng.normal(0, 0.1, (n_pt, n_dates))

    d = {}
    d["point_id"] = np.repeat(P["point_id"].to_numpy(), n_dates)
    for c in ["island", "is_reference", "lon", "lat", "built_frac", "tree_frac", "veg_frac", "bare_frac",
              "water_frac", "edge_density", "class_richness"]:
        d[c] = np.repeat(P[c].to_numpy(), n_dates)
    d["date"] = np.tile(dates.to_numpy(), n_pt)
    d["scene_id"] = np.tile([f"LC08_143057_{x:%Y%m%d}" for x in dates], n_pt)
    d["sensor"] = np.where(np.tile(dates.year.to_numpy(), n_pt) >= 2022, "LANDSAT_9", "LANDSAT_8")
    f = lambda a: np.asarray(a, dtype=np.float32).reshape(-1)  # noqa: E731
    d["lst_alt_k"], d["lst_fvc_k"], d["btd_k"] = f(lst_prod), f(lst_fvc), f(st_qa)
    d["emis_alt"] = f(0.975 + 0.012 * (1 - built) + 0 * lst_fvc)
    d["emis_fvc"] = f(0.986 + 0.004 * np.clip((ndvi - 0.2) / 0.3, 0, 1) ** 2)
    d["fvc_source"] = f((bc(dates.year.to_numpy()) >= 2017).astype(float))
    d["qa_cloud"], d["qa_shadow"], d["qa_cirrus"], d["qa_dilated"] = f(cloud), f(shadow), f(cirrus), f(dilated)
    d["qa_radsat"] = f(rng.random((n_pt, n_dates)) < 0.001)
    d["ndvi"] = f(ndvi)
    d["ndwi"] = f(-0.35 + 0.1 * built - 0.2 * ndvi + rng.normal(0, 0.03, (n_pt, n_dates)))
    d["ndbi"] = f(-0.15 + 0.55 * built + rng.normal(0, 0.03, (n_pt, n_dates)))
    d["bsi"] = f(-0.25 + 0.35 * built + rng.normal(0, 0.04, (n_pt, n_dates)))
    lc_c = np.where(built > 0.5, 6, np.where(P["tree_frac"].to_numpy()[:, None] > 0.4, 1, 2)).astype(float)
    lc_c = np.where(rng.random((n_pt, n_dates)) < P["water_frac"].to_numpy()[:, None] * 0.25, 0, lc_c)
    d["lc"] = f(np.broadcast_to(lc_c, (n_pt, n_dates)))
    d["era5_t2m_k"] = f(bc(t2m))
    d["era5_td_k"] = f(bc(t2m) - (2.5 + 6 * sunny))
    d["era5_u10"], d["era5_v10"] = f(bc(wind * 0.8)), f(bc(wind * 0.6))
    d["era5_sp_pa"] = f(bc(101000 + 150 * season))
    d["era5_p0"] = f(bc(rain))
    d["era5_p7"] = f(bc(rain * 3.5))

    # ---------------- 5 x 5 patches: centre value + neighbour noise
    Pn = C.PATCH
    for band in PATCH_BANDS:
        cols = patch_columns(band)
        if band == "lst":
            base = f(lst_fvc)[:, None] + rng.normal(0, 0.6, (n_pt * n_dates, Pn * Pn)).astype(np.float32)
            nan_m = (f(bad)[:, None] > 0) & (rng.random((n_pt * n_dates, Pn * Pn)) < 0.85)
            base[nan_m] = np.nan
            base[:, Pn * Pn // 2] = np.where(f(bad) > 0, np.nan, f(lst_fvc))
        elif band == "lc":
            c = d["lc"][:, None]
            water_n = rng.random((n_pt * n_dates, Pn * Pn)) < d["water_frac"][:, None] * 0.3
            base = np.where(water_n, 0, c).astype(np.float32)
            base[:, Pn * Pn // 2] = d["lc"]
        else:
            sd = {"ndvi": 0.05, "ndwi": 0.04, "ndbi": 0.04, "bsi": 0.04}[band]
            base = np.clip(d[band][:, None] + rng.normal(0, sd, (n_pt * n_dates, Pn * Pn)), -1, 1).astype(np.float32)
        for j, col in enumerate(cols):
            d[col] = base[:, j].astype(np.float32)

    df = pd.DataFrame(d)
    df["date"] = pd.to_datetime(df["date"])
    df["island"] = df["island"].astype(str)
    return df.sort_values(["point_id", "date"]).reset_index(drop=True)


if __name__ == "__main__":
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    out = make_synthetic()
    out.to_parquet(C.SYNTHETIC_PATH, index=False)
    print(f"wrote {C.SYNTHETIC_PATH}  rows={len(out):,} cols={out.shape[1]}")
