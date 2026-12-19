"""OPTIONAL helper: export Landsat 8/9 B10/B11 brightness temperature (K) for every scene date in the dataset
from Earth Engine on the exact grid of the dataset, to Google Drive.

    pip install earthengine-api
    python -c "import ee; ee.Authenticate()"
    python -m stage1_local.export_thermal_gee --project YOUR_CLOUD_PROJECT
    python -m stage1_local.export_thermal_gee --project YOUR_CLOUD_PROJECT --only-missing landsat_thermal_dir   # retry failures

Tries Tier 1 TOA first, then Tier 2 TOA (very cloudy scenes are often only in Tier 2).
Download the Drive folder 'suhi_thermal' into SUHI_THERMAL (default <dataset folder>/landsat_thermal).
"""
import argparse
from pathlib import Path

import ee
import pandas as pd

from suhi import config as C
from . import common as K


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--folder", default="suhi_thermal")
    ap.add_argument("--dates", nargs="*", help="only these YYYYMMDD dates")
    ap.add_argument("--only-missing", metavar="DIR", help="skip dates that already have a BT_<date>*.tif in DIR")
    a = ap.parse_args()
    ee.Initialize(project=a.project)
    sc = K.list_scenes()
    if a.dates:
        sc = sc[sc.date.dt.strftime("%Y%m%d").isin(a.dates)]
    if a.only_missing:
        have = {p.name[3:11] for p in Path(a.only_missing).glob("BT_*.tif")}
        sc = sc[~sc.date.dt.strftime("%Y%m%d").isin(have)]
    x0, y0 = C.GRID_ORIGIN
    region = ee.Geometry.Rectangle([x0, y0 - K.H * 30, x0 + K.W * 30, y0], C.GRID_CRS, False)
    started, none = 0, []
    for _, r in sc.iterrows():
        sat = "LC08" if r.sensor == "LANDSAT_8" else "LC09"
        d0, d1 = r.date.strftime("%Y-%m-%d"), (r.date + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        img = None
        for tier in ("T1_TOA", "T2_TOA"):
            col = (ee.ImageCollection(f"LANDSAT/{sat}/C02/{tier}").filterDate(d0, d1)
                   .filter(ee.Filter.eq("WRS_PATH", 145)).filter(ee.Filter.eq("WRS_ROW", 57)))
            if col.size().getInfo() > 0:
                img = col.first()
                break
        if img is None:
            none.append(r.date.strftime("%Y%m%d"))
            continue
        img = ee.Image(img).select(["B10", "B11"]).rename(["BT10", "BT11"]).toFloat()
        ee.batch.Export.image.toDrive(image=img, description=f"BT_{r.date:%Y%m%d}", folder=a.folder,
                                      fileNamePrefix=f"BT_{r.date:%Y%m%d}_{r.sensor}", region=region, crs=C.GRID_CRS,
                                      crsTransform=[30, 0, x0, 0, -30, y0], maxPixels=1e9).start()
        started += 1
    print(f"started {started} export tasks (see https://code.earthengine.google.com/tasks)")
    if none:
        print(f"{len(none)} dates have no B10/B11 image in Earth Engine (T1 or T2): {' '.join(none)}")


if __name__ == "__main__":
    main()
