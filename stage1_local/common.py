"""Shared helpers: the common Landsat grid, scene catalogue and raster readers (windowless: the grid is only 960 x 816)."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject

from suhi import config as C

RAW = C.RAW_DIR
H, W = C.GRID_SHAPE
TRANSFORM = from_origin(C.GRID_ORIGIN[0], C.GRID_ORIGIN[1], C.GRID_RES, C.GRID_RES)
TO_UTM = Transformer.from_crs("EPSG:4326", C.GRID_CRS, always_xy=True)
TO_LL = Transformer.from_crs(C.GRID_CRS, "EPSG:4326", always_xy=True)
STATIC = C.DATA_DIR / "static.npz"
POINTS = C.DATA_DIR / "points.csv"

# Dynamic-World style land-cover codes used by Stage 2 (0 water, 1 tree, 2 grass, 3 flooded veg, 4 crops, 5 shrub, 6 built, 7 bare)
WC_TO_LC = {10: 1, 20: 5, 30: 2, 40: 4, 50: 6, 60: 7, 80: 0, 90: 3, 95: 3}
# surface emissivity for the class-based alternative (broadband TIR; literature mid-values)
LC_EMIS = {0: 0.991, 1: 0.990, 2: 0.985, 3: 0.988, 4: 0.985, 5: 0.987, 6: 0.960, 7: 0.965}


def xy_to_rc(x, y):
    col = np.floor((np.asarray(x) - C.GRID_ORIGIN[0]) / C.GRID_RES).astype(int)
    row = np.floor((C.GRID_ORIGIN[1] - np.asarray(y)) / C.GRID_RES).astype(int)
    return row, col


def rc_to_lonlat(row, col):
    x = C.GRID_ORIGIN[0] + (np.asarray(col) + 0.5) * C.GRID_RES
    y = C.GRID_ORIGIN[1] - (np.asarray(row) + 0.5) * C.GRID_RES
    return TO_LL.transform(x, y)


def to_grid(path, resampling=Resampling.bilinear, band=1, dtype="float32", src_nodata=None):
    """Read one band of any raster and resample it onto the common Landsat grid (retries flaky reads)."""
    import time
    for attempt in range(4):
        try:
            return _to_grid(path, resampling, band, dtype, src_nodata)
        except (rasterio.errors.RasterioIOError, rasterio.errors.WarpOperationError):
            if attempt == 3:
                raise
            time.sleep(1.5)


def _to_grid(path, resampling, band, dtype, src_nodata):
    with rasterio.open(path) as src:
        if src.shape == (H, W) and src.crs == C.GRID_CRS and tuple(src.transform)[:6] == tuple(TRANSFORM)[:6]:
            a = src.read(band).astype(dtype)                       # already on the grid: no warp needed
            if src.nodata is not None and dtype.startswith("float"):
                a[a == src.nodata] = np.nan
            return a
        dst = np.full((H, W), np.nan if dtype.startswith("float") else 0, dtype=dtype)
        reproject(rasterio.band(src, band), dst, dst_transform=TRANSFORM, dst_crs=C.GRID_CRS,
                  resampling=resampling, src_nodata=src_nodata if src_nodata is not None else src.nodata,
                  dst_nodata=np.nan if dtype.startswith("float") else 0)
    return dst


def array_to_grid(arr, transform, crs, resampling=Resampling.average):
    dst = np.full((H, W), np.nan, dtype="float32")
    reproject(arr.astype("float32"), dst, src_transform=transform, src_crs=crs, dst_transform=TRANSFORM,
              dst_crs=C.GRID_CRS, resampling=resampling, dst_nodata=np.nan)
    return dst


# ------------------------------------------------------------------ Landsat scene catalogue
_NAME = re.compile(r"^(LC0[89])_L2SR_145057_(\d{8})_")


def list_scenes() -> pd.DataFrame:
    rows = []
    for d in sorted((RAW / "landsat_8_9_c2_l2").iterdir()):
        m = _NAME.match(d.name)
        if not m or not d.is_dir():
            continue
        b4 = list(d.glob("*_SR_B4.TIF"))
        qa = list(d.glob("*_QA_PIXEL.TIF"))
        mtl = list(d.glob("*_MTL.txt"))
        if not b4:
            continue
        hour = np.nan
        if mtl:
            t = re.search(r'SCENE_CENTER_TIME = "(\d+):(\d+):(\d+)', mtl[0].read_text())
            if t:
                hour = int(t[1]) + int(t[2]) / 60 + int(t[3]) / 3600
        rows.append(dict(scene_id=d.name, dir=str(d), sensor="LANDSAT_8" if m[1] == "LC08" else "LANDSAT_9",
                         date=pd.Timestamp(m[2]), hour_utc=hour, has_qa=bool(qa),
                         stem=b4[0].name[:-len("_SR_B4.TIF")]))
    df = pd.DataFrame(rows)
    return df[(df.date >= C.STUDY_START) & (df.date <= C.STUDY_END)].reset_index(drop=True)


def read_dn(scene_dir, stem, name):
    p = Path(scene_dir) / f"{stem}_{name}.TIF"
    import time
    for attempt in range(4):                       # reads from network/Windows mounts fail now and then
        try:
            with rasterio.open(p) as src:
                a = src.read(1)
            break
        except rasterio.errors.RasterioIOError:
            if attempt == 3:
                raise
            time.sleep(1.5)
    if a.shape != (H, W):
        raise ValueError(f"{p.name}: unexpected shape {a.shape}")
    return a


def sr(dn):
    """Collection 2 Level-2 surface reflectance; DN 0 = fill."""
    out = dn.astype("float32") * 0.0000275 - 0.2
    out[dn == 0] = np.nan
    return out
