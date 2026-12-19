"""Step 2 - pixel x date panel from the local Landsat 8/9 L2 scenes, ERA5 and (optional) thermal bands.

    python -m stage1_local.build_panel [--limit N] [--thermal-dir DIR]

Writes data/panel.parquet in the schema suhi/data.py expects. Without thermal bands (see thermal.py) the LST columns
are NaN: everything else is still built, but SUHII cannot be computed and Stage 2 will stop with a clear message.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import warnings
warnings.filterwarnings("ignore", message="All-NaN slice")
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from suhi import config as C
from . import common as K
from . import thermal as T
from .indices import indices as spectral_indices, trailing_window

P = C.PATCH
R = C.PATCH_RADIUS
BANDS = ["lst", "ndvi", "ndwi", "ndbi", "bsi", "lc"]
F16 = np.float16


def load_era5():
    f = K.RAW / "era5_hourly" / "era5_hourly_male_2013_2025.csv"
    d = pd.read_csv(f, skiprows=3)
    d.columns = ["time", "t2m", "rh", "td", "ws", "wd", "sw", "cloud", "precip", "sp"]
    d["time"] = pd.to_datetime(d["time"])
    d["u"] = -d.ws / 3.6 * np.sin(np.deg2rad(d.wd))
    d["v"] = -d.ws / 3.6 * np.cos(np.deg2rad(d.wd))
    return d.set_index("time")


def era5_at(E, ts: pd.Timestamp) -> dict:
    t = E.index.values.astype("datetime64[s]").astype("int64")
    x = int(ts.value // 10**9)
    g = lambda col: float(np.interp(x, t, E[col].to_numpy(dtype=float)))          # noqa: E731
    cs = E["precip"].fillna(0).to_numpy().cumsum()
    i = int(np.searchsorted(t, x, side="right")) - 1

    def prec(h):
        return float(cs[i] - cs[max(i - h, 0)])
    return dict(era5_t2m_k=g("t2m") + 273.15, era5_td_k=g("td") + 273.15, era5_u10=g("u"), era5_v10=g("v"),
                era5_sp_pa=g("sp") * 100.0, era5_p0=prec(24), era5_p7=prec(168),
                era5_sw_wm2=g("sw"), era5_cloud_pct=g("cloud"), td_c=g("td"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--thermal-dir", default=None)
    ap.add_argument("--out", default=str(C.PANEL_PATH))
    ap.add_argument("--part", default=None, help="phase 2 only: 'i/n' writes chunk i of n to <out>/part_i.parquet (out becomes a folder)")
    ap.add_argument("--phase", choices=["1", "2", "all"], default="all", help="1 = read scenes and cache, 2 = composites + write panel (lets you split a long run)")
    a = ap.parse_args()

    pts = pd.read_csv(K.POINTS)
    st = np.load(K.STATIC)
    fr, lc_static = st["fr"], st["lc"]
    n = len(pts)
    off = np.arange(-R, R + 1)
    PR = pts.row.to_numpy()[:, None, None] + off[None, :, None] + 0 * off[None, None, :]
    PC = pts.col.to_numpy()[:, None, None] + 0 * off[None, :, None] + off[None, None, :]
    cr, cc = pts.row.to_numpy(), pts.col.to_numpy()
    lc_patch = lc_static[PR, PC].astype("float32")
    emis_alt_patch = sum(fr[g][PR, PC] * K.LC_EMIS[g] for g in range(8)).astype("float32")

    sc = K.list_scenes()
    nq = int((~sc.has_qa).sum())
    sc = sc[sc.has_qa].reset_index(drop=True)
    if a.limit:
        sc = sc.iloc[:: max(1, len(sc) // a.limit)].head(a.limit).reset_index(drop=True)
    print(f"{len(sc)} scenes with QA_PIXEL ({nq} skipped: QA_PIXEL missing); {n} points", flush=True)
    E = load_era5()

    cache = C.DATA_DIR / "_pass1.pkl"
    # ---------------- pass 1: per-scene extraction
    S, bad_ids = [], []
    have_thermal = 0
    for k, r in (sc.iterrows() if a.phase != "2" else []):
      try:
          d, stem = r.dir, r.stem
          qa = K.read_dn(d, stem, "QA_PIXEL")
          try:
              rad = K.read_dn(d, stem, "QA_RADSAT")
          except Exception:                                                     # noqa: BLE001
              rad = np.zeros_like(qa)
          b2, b3, b4, b5, b6 = (K.sr(K.read_dn(d, stem, f"SR_B{i}")) for i in (2, 3, 4, 5, 6))
          ix = spectral_indices(blue=b2, red=b4, nir=b5, swir1=b6, green=b3)      # NaN-guarded, clipped to [-1, 1]
          bad = (qa & 0b11111) != 0                                              # fill, dilated cloud, cirrus, cloud, shadow
          bt = T.find_bt(r.date.strftime("%Y%m%d"), a.thermal_dir)
          have_thermal += bt is not None
          t10 = bt[0] if bt else np.full((K.H, K.W), np.nan, "float32")
          t11 = bt[1] if bt else np.full((K.H, K.W), np.nan, "float32")
          clr = ~bad[PR, PC]
          item = dict(
              clr=clr,
              flags={nm: ((qa >> b) & 1)[cr, cc].astype("float32") for nm, b in
                     [("qa_dilated", 1), ("qa_cirrus", 2), ("qa_cloud", 3), ("qa_shadow", 4)]},
              radsat=(((rad >> 9) & 3) != 0)[cr, cc].astype("float32"),
              idx={nm: np.where(clr, a_[PR, PC], np.nan).astype(F16) for nm, a_ in ix.items()},
              t10=t10[PR, PC].astype("float32"), t11=t11[PR, PC].astype("float32"),
          )
          S.append(item)
      except Exception as ex:                                                   # noqa: BLE001
          print(f"  SKIP {r.scene_id}: {type(ex).__name__} {str(ex)[:80]}", flush=True)
          bad_ids.append(r.scene_id)
      if k % 25 == 0:
            print(f"  read {k + 1}/{len(sc)}  {r.scene_id}", flush=True)
    if a.phase != "2":
        print(f"thermal available for {have_thermal}/{len(sc)} scenes", flush=True)
        import pickle
        pickle.dump((S, have_thermal, bad_ids), open(cache, "wb"), protocol=4)
    if a.phase == "1":
        return
    import pickle
    S, have_thermal, bad_ids = pickle.load(open(cache, "rb"))
    sc = sc[~sc.scene_id.isin(bad_ids)].reset_index(drop=True)
    print(f"{len(bad_ids)} unreadable scenes dropped: {bad_ids}", flush=True)

    # ---------------- pass 2: clear-sky composites, LST, rows
    days = ((sc.date - pd.Timestamp("2000-01-01")).dt.days).to_numpy()
    writer = None
    ks = list(range(len(sc)))
    if a.part:
        i_, n_ = map(int, a.part.split("/"))
        ks = [k for k in ks if k * n_ // len(sc) == i_]
        Path(a.out).mkdir(parents=True, exist_ok=True)
        a.out = str(Path(a.out) / f"part_{i_:02d}.parquet")
    for k in ks:
        r = sc.iloc[k]
        win = trailing_window(days, k)                                   # scenes from t-45 d to t only
        comp = {nm: np.clip(np.nanmedian(np.stack([S[j]["idx"][nm].astype("float32") for j in win]), axis=0), -1, 1)
                for nm in ("ndvi", "ndwi", "ndbi", "bsi")}
        # fall back to this scene's own values where the window had no clear observation
        lc = np.where(comp["ndwi"] > C.WATER_NDWI, 0, lc_patch).astype("float32")
        lc = np.where(np.isfinite(comp["ndwi"]), lc, lc_patch)
        s = S[k]
        em = era5_at(E, r.date + pd.Timedelta(hours=float(r.hour_utc) if np.isfinite(r.hour_utc) else 5.33))
        w = T.water_vapour(em.pop("td_c"), r.date.month)
        water = lc == 0
        e10, e11 = T.band_emissivities_fvc(np.nan_to_num(comp["ndvi"], nan=0.0), water=water)
        e_fvc = (0.5 * (e10 + e11)).astype("float32")
        d_e = (e10 - e11).astype("float32")                              # delta-emissivity term of the split window
        e_alt = np.where(water, T.EMIS_WATER[0], emis_alt_patch).astype("float32")
        with np.errstate(invalid="ignore"):
            lst_f = T.split_window(s["t10"], s["t11"], e_fvc, w, d_e)
            lst_a = T.split_window(s["t10"], s["t11"], e_alt, w, d_e)       # class-based mean emissivity, same delta-e
        lst_patch = np.where(s["clr"], lst_f, np.nan)
        cols = dict(point_id=pts.point_id.to_numpy().astype("int32"), island=pts.island.astype(str).to_numpy(),
                    is_reference=pts.is_reference.to_numpy().astype("int8"), lon=pts.lon.to_numpy(), lat=pts.lat.to_numpy(),
                    date=np.full(n, r.date.to_datetime64()), scene_id=np.full(n, r.scene_id), sensor=np.full(n, r.sensor),
                    fvc_source=np.zeros(n, "float32"))
        f32 = lambda x: np.asarray(x, dtype="float32")                         # noqa: E731
        cols.update(lst_alt_k=f32(lst_a[:, R, R]), lst_fvc_k=f32(lst_f[:, R, R]), btd_k=f32(s["t10"][:, R, R] - s["t11"][:, R, R]),
                    emis_alt=e_alt[:, R, R], emis_fvc=e_fvc[:, R, R], **{k_: v for k_, v in s["flags"].items()},
                    qa_radsat=s["radsat"], ndvi=f32(comp["ndvi"][:, R, R]), ndwi=f32(comp["ndwi"][:, R, R]),
                    ndbi=f32(comp["ndbi"][:, R, R]), bsi=f32(comp["bsi"][:, R, R]), lc=lc[:, R, R],
                    era5_tcwv_cm=np.full(n, w, "float32"), composite_n_scenes=np.full(n, len(win), "int16"),
                    composite_first_date=np.full(n, sc.date.iloc[win[0]].to_datetime64()))
        for c in ["built_frac", "tree_frac", "veg_frac", "bare_frac", "water_frac", "edge_density", "class_richness"]:
            cols[c] = pts[c].to_numpy("float32")
        cols.update({kk: np.full(n, v, "float32") for kk, v in em.items()})
        for b, arr in zip(BANDS, [lst_patch, comp["ndvi"], comp["ndwi"], comp["ndbi"], comp["bsi"], lc]):
            for i in range(P):
                for j in range(P):
                    cols[K_pcol(b, i, j)] = f32(arr[:, i, j])
        tab = pa.Table.from_pandas(pd.DataFrame(cols), preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(a.out, tab.schema, compression="zstd")
        writer.write_table(tab.cast(writer.schema))
        if k % 25 == 0:
            print(f"  wrote {k + 1}/{len(sc)}", flush=True)
    writer.close()
    print("done ->", a.out)
    if have_thermal == 0:
        print("\nNOTE: no thermal bands found, so every LST/SUHII value is NaN. See README 'Thermal data'.")


def K_pcol(b, i, j):
    return f"p_{b}_{i}_{j}"


if __name__ == "__main__":
    sys.exit(main())
