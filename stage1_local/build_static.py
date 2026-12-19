"""Step 1 - islands, land cover and the fixed sample pixels, from the local dataset folder.

    python -m stage1_local.build_static

Reads ESA WorldCover 2021, OpenStreetMap island outlines and Overture building footprints; writes
  data/static.npz, data/points.csv, data/islands_summary.csv, data/islands_unmatched.csv
CHECK islands_summary.csv (urban islands found? reference islands really uninhabited?) before running build_panel.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import rasterio
import shapely.wkb
from rasterio.features import rasterize
from rasterio.transform import Affine
from scipy import ndimage as ndi
from shapely.geometry import Polygon, mapping
from shapely.ops import polygonize, transform as sh_transform, unary_union

from suhi import config as C
from . import common as K

GROUPS = ["water", "tree", "grass", "flooded", "crops", "shrub", "built", "bare"]     # = lc codes 0..7
WC_CODE_OF_GROUP = {0: [80], 1: [10], 2: [30], 3: [90, 95], 4: [40], 5: [20], 6: [50], 7: [60]}


def worldcover_fractions():
    p = sorted((K.RAW / "esa_worldcover").glob("*2021*/*_Map.tif"))[0]
    with rasterio.open(p) as src:
        a = src.read(1)
        tr, crs = src.transform, src.crs
    fr = np.stack([K.array_to_grid(np.isin(a, WC_CODE_OF_GROUP[g]).astype("float32"), tr, crs) for g in range(8)])
    fr = np.nan_to_num(fr, nan=0.0)
    s = fr.sum(0)
    fr = np.where(s > 0, fr / np.maximum(s, 1e-6), 0)
    fr[0][s == 0] = 1.0                                   # outside the WorldCover tile = water
    return fr.astype("float32")


def osm_islands():
    el = json.loads((K.RAW / "openstreetmap" / "osm_islands.json").read_text())["elements"]
    out = {}
    for e in el:
        try:
            if e["type"] == "way":
                g = Polygon([K.TO_UTM.transform(p["lon"], p["lat"]) for p in e["geometry"]])
            else:
                lines = [[K.TO_UTM.transform(p["lon"], p["lat"]) for p in m["geometry"]]
                         for m in e.get("members", []) if m.get("role") == "outer" and m.get("geometry")]
                from shapely.geometry import LineString
                g = unary_union(list(polygonize(unary_union([LineString(l) for l in lines if len(l) > 1]))))
            if g.is_empty:
                continue
            if not g.is_valid:
                g = g.buffer(0)
            out[(e["type"], e["id"])] = (e.get("tags", {}).get("name") or "", g)
        except Exception as ex:                                     # noqa: BLE001
            print("skip", e["type"], e["id"], ex)
    return out


def building_cover():
    """Overture footprints -> (coverage fraction per 30 m pixel, building centroids in UTM)."""
    import pyarrow.parquet as pq
    f = next((K.RAW / "overture_buildings").glob("*.parquet"))
    geoms = pq.read_table(f, columns=["geometry"]).column("geometry").to_pylist()
    polys = [sh_transform(K.TO_UTM.transform, shapely.wkb.loads(g)) for g in geoms if g is not None]
    f6 = 6
    tr = Affine(C.GRID_RES / f6, 0, C.GRID_ORIGIN[0], 0, -C.GRID_RES / f6, C.GRID_ORIGIN[1])
    m = rasterize([(g, 1) for g in polys if not g.is_empty], out_shape=(K.H * f6, K.W * f6), transform=tr, fill=0, dtype="uint8")
    cov = m.reshape(K.H, f6, K.W, f6).mean(axis=(1, 3)).astype("float32")
    cen = np.array([[g.centroid.x, g.centroid.y] for g in polys if not g.is_empty])
    return cov, cen


def main():
    C.DATA_DIR.mkdir(exist_ok=True, parents=True)
    fr = worldcover_fractions()
    land_frac = 1 - fr[0]
    land = land_frac >= 0.5
    lc_static = np.argmax(fr, axis=0).astype("int8")
    bcov, bcen = building_cover()
    print("WorldCover + buildings ok:", int(land.sum()), "land pixels,", len(bcen), "buildings")

    polys = osm_islands()
    keys = list(polys)
    iid = {k: i + 1 for i, k in enumerate(keys)}
    order = sorted(keys, key=lambda k: -polys[k][1].area)            # big first so nested islets overwrite
    isl = rasterize([(polys[k][1].buffer(20), iid[k]) for k in order], out_shape=(K.H, K.W), transform=K.TRANSFORM, fill=0, dtype="int32")
    isl = np.where(land, isl, 0).astype("int32")

    urban_ids = {}
    for name, key in C.URBAN_OSM.items():
        if key in iid:
            urban_ids[name] = iid[key]
        else:
            print("WARNING: urban island not found in osm_islands.json:", name, key)
    extra_id = max(iid.values()) + 1                                  # (unused id; kept for the table below)

    # per-island statistics
    rows = []
    bi, bj = K.xy_to_rc(bcen[:, 0], bcen[:, 1])
    inb = (bi >= 0) & (bi < K.H) & (bj >= 0) & (bj < K.W)
    bl = np.zeros(extra_id + 1, int)
    np.add.at(bl, isl[bi[inb], bj[inb]], 1)
    rr, cc = np.indices(isl.shape)
    for key, i in list(iid.items()):
        m = isl == i
        n = int(m.sum())
        if n == 0:
            continue
        name = polys[key][0]
        rows.append(dict(osm=f"{key[0]}/{key[1]}", name=name, island_id=i, n_px=n, area_km2=n * 900 / 1e6,
                         built_wc=float(fr[6][m].mean()), tree_wc=float(fr[1][m].mean()), bldg_cover=float(bcov[m].mean()),
                         n_buildings=int(bl[i]), cx=float(cc[m].mean()), cy=float(rr[m].mean())))
    S = pd.DataFrame(rows)
    um = np.zeros(len(S), bool)
    for n_, i in urban_ids.items():
        um |= (S.island_id == i).to_numpy()
    urban_mask = np.isin(isl, list(urban_ids.values()))
    dist = ndi.distance_transform_edt(~urban_mask) * C.GRID_RES
    S["dist_urban_m"] = [float(dist[isl == i].min()) for i in S.island_id]
    S["role"] = np.where(um, "urban", "other")
    S["urban_name"] = [next((n_ for n_, v in urban_ids.items() if v == i), "") for i in S.island_id]
    ok = ((S.role == "other") & S.area_km2.between(*C.REF_AREA_KM2) & (S.built_wc <= C.REF_MAX_BUILT_FRAC)
          & (S.tree_wc >= C.REF_MIN_TREE_FRAC)
          & (S.dist_urban_m >= C.REF_MIN_DIST_URBAN_M) & (S.n_px >= 25)
          & ~S.osm.str.split("/").str[1].astype(int).isin(C.NEVER_REFERENCE_OSM))
    S["ref_candidate"] = ok
    ref = S[ok].sort_values("n_px", ascending=False).head(C.N_REFERENCE)
    S.loc[ref.index, "role"] = "reference"
    S.to_csv(C.DATA_DIR / "islands_summary.csv", index=False)
    print(S[S.role != "other"][["name", "urban_name", "role", "area_km2", "built_wc", "bldg_cover", "n_buildings", "dist_urban_m"]].round(3).to_string())
    print(f"{int(ok.sum())} candidate reference islands, {len(ref)} selected")

    # land components not covered by any OSM polygon (reported for checking; none are expected)
    lab, nl = ndi.label(land)
    un = []
    for k in range(1, nl + 1):
        m = lab == k
        if m.sum() >= 20 and (isl[m] == 0).mean() > 0.5:
            lon, lat = K.rc_to_lonlat(rr[m].mean(), cc[m].mean())
            un.append(dict(lon=float(lon), lat=float(lat), area_km2=m.sum() * 9e-4, built_wc=float(fr[6][m].mean())))
    pd.DataFrame(un).to_csv(C.DATA_DIR / "islands_unmatched.csv", index=False)
    print(len(un), "unmatched land components -> data/islands_unmatched.csv")

    # fixed sample pixels
    rng = np.random.RandomState(C.SEED)
    R = C.PATCH_RADIUS
    inner = np.zeros_like(land)
    inner[R:-R, R:-R] = True
    sel = [(n_, i, 0) for n_, i in urban_ids.items()] + [(r.name_ or f"ref{int(r.island_id)}", int(r.island_id), 1)
                                                         for r in ref.assign(name_=ref["name"].where(ref["name"].map(lambda t: t.isascii() and t != ""), None)).itertuples()]
    size = 2 * C.CONFIG_RADIUS_PX + 1
    sm = np.stack([ndi.uniform_filter(f, size=size, mode="nearest") for f in fr])
    diff = np.zeros(land.shape, "float32")
    diff[:, :-1] += lc_static[:, :-1] != lc_static[:, 1:]
    diff[:-1, :] += lc_static[:-1, :] != lc_static[1:, :]
    edge = ndi.uniform_filter(diff / 2, size=size, mode="nearest")
    rich = (sm >= 0.05).sum(0)
    pts, seen = [], {}
    for name, i, isref in sel:
        pix = np.argwhere((isl == i) & inner & (land_frac >= 0.5))
        n = C.POINTS_PER_REF_ISLAND if isref else C.POINTS_PER_URBAN_ISLAND
        if len(pix) > n:
            pix = pix[rng.choice(len(pix), n, replace=False)]
        seen[name] = seen.get(name, 0) + 1
        label = name if seen[name] == 1 else f"{name}_{seen[name]}"
        for r, c in pix:
            lon, lat = K.rc_to_lonlat(r, c)
            pts.append(dict(island=label, is_reference=isref, row=int(r), col=int(c), lon=float(lon), lat=float(lat),
                            built_frac=sm[6, r, c], tree_frac=sm[1, r, c], veg_frac=sm[[2, 3, 4, 5], r, c].sum(),
                            bare_frac=sm[7, r, c], water_frac=sm[0, r, c], edge_density=edge[r, c], class_richness=float(rich[r, c])))
    P = pd.DataFrame(pts)
    P.insert(0, "point_id", np.arange(len(P)))
    P.to_csv(K.POINTS, index=False)
    np.savez_compressed(K.STATIC, fr=fr, lc=lc_static, land=land, isl=isl)
    print(P.groupby(["island", "is_reference"]).size().to_string())


if __name__ == "__main__":
    main()
