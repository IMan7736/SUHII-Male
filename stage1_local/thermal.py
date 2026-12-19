"""Land surface temperature from Landsat 8/9 TIRS bands 10 and 11 (split-window).

The dataset folder has NO thermal data (Level-2 ST was never produced for Male). Put either
  (a) two-band GeoTIFFs  <anything><YYYYMMDD><anything>BT*.tif  (band 1 = B10, band 2 = B11 brightness temperature, Kelvin),
      e.g. exported with export_thermal_gee.py, or
  (b) USGS Level-1 files  *<YYYYMMDD>*_B10.TIF / _B11.TIF  plus the Level-1 *_MTL.txt in the same folder
into SUHI_THERMAL (default: <dataset folder>/landsat_thermal). Anything else -> LST stays NaN.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from suhi import config as C


# Generalised split-window algorithm for Landsat 8 TIRS (Jimenez-Munoz et al., 2014, IEEE GRSL 11(10), 1840-1843,
# Eq. 5 and Table I; values checked against the reproductions in Rongali et al., 2018, and in PMC7147158):
#   LST = Ti + c1 (Ti-Tj) + c2 (Ti-Tj)^2 + c0 + (c3 + c4 w)(1-e) + (c5 + c6 w) de
#   Ti = T10, Tj = T11 (K); e = 0.5 (e10 + e11); de = e10 - e11; w = column water vapour (g cm-2)
SW = dict(c0=-0.268, c1=1.378, c2=0.183, c3=54.30, c4=-2.238, c5=-129.20, c6=16.40)

# Band emissivities for the FVC method (soil / vegetation, band 10 and band 11), the values tabulated with the
# Jimenez-Munoz et al. (2014) algorithm (Skokovic et al., 2014): soil 0.971 / 0.977, vegetation 0.987 / 0.989.
EMIS_SOIL = (0.971, 0.977)
EMIS_VEG = (0.987, 0.989)
EMIS_WATER = (0.991, 0.991)       # water: 0.991 in both bands, so de = 0 over water
NDVI_SOIL, NDVI_VEG = 0.2, 0.5    # Sobrino et al. (2008) thresholds for Pv

# Smith (1966) lambda for latitude 0-10 deg by (northern-hemisphere) season; Male is at 4.2 N.
SMITH_LAMBDA_0_10 = {"DJF": 3.37, "MAM": 2.85, "JJA": 2.80, "SON": 2.64}
_SEASON = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
           6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}


def water_vapour(td_c: float, month: int) -> float:
    """Total precipitable water (cm, i.e. g cm-2) from surface dew point, Smith (1966):
    W = exp(0.1133 - ln(lambda + 1) + 0.0393 Td), Td in deg F, lambda from the 0-10 deg latitude row by season."""
    td_f = td_c * 9.0 / 5.0 + 32.0
    lam = SMITH_LAMBDA_0_10[_SEASON[int(month)]]
    return float(np.exp(0.1133 - np.log(lam + 1.0) + 0.0393 * td_f))


def split_window(t10, t11, emis, w, d_emis):
    """emis = mean emissivity of bands 10 and 11; d_emis = e10 - e11 (both required)."""
    dt = t10 - t11
    c = SW
    return (t10 + c["c1"] * dt + c["c2"] * dt ** 2 + c["c0"]
            + (c["c3"] + c["c4"] * w) * (1 - emis) + (c["c5"] + c["c6"] * w) * d_emis)


def pv(ndvi):
    return np.clip((np.asarray(ndvi, dtype="float32") - NDVI_SOIL) / (NDVI_VEG - NDVI_SOIL), 0, 1) ** 2


def band_emissivities_fvc(ndvi, water=None):
    """Return (e10, e11) from fractional vegetation cover: e_i = e_soil,i (1 - Pv) + e_veg,i Pv (Sobrino et al., 2008)."""
    p = pv(ndvi)
    e10 = EMIS_SOIL[0] * (1 - p) + EMIS_VEG[0] * p
    e11 = EMIS_SOIL[1] * (1 - p) + EMIS_VEG[1] * p
    if water is not None:
        e10 = np.where(water, EMIS_WATER[0], e10)
        e11 = np.where(water, EMIS_WATER[1], e11)
    return e10.astype("float32"), e11.astype("float32")


def _mtl_value(text, key):
    m = re.search(rf"{key}\s*=\s*([-0-9.eE+]+)", text)
    return float(m[1]) if m else None


def find_bt(date: str, thermal_dir: Path | None = None):
    """Return (bt10, bt11) on the Landsat grid in Kelvin, or None when no thermal file exists for this date."""
    from . import common as K
    d = Path(thermal_dir or C.THERMAL_DIR)
    if not d.exists():
        return None
    bt = [p for p in d.rglob(f"*{date}*") if p.suffix.lower() in (".tif", ".tiff") and "BT" in p.name.upper()]
    if bt:
        return K.to_grid(bt[0], band=1), K.to_grid(bt[0], band=2)
    b10 = [p for p in d.rglob(f"*{date}*_B10.TIF")] + [p for p in d.rglob(f"*{date}*_B10.tif")]
    b11 = [p for p in d.rglob(f"*{date}*_B11.TIF")] + [p for p in d.rglob(f"*{date}*_B11.tif")]
    mtl = [p for p in d.rglob(f"*{date}*_MTL.txt")]
    if not (b10 and b11 and mtl):
        return None
    txt = mtl[0].read_text()
    out = []
    for band, p in ((10, b10[0]), (11, b11[0])):
        dn = K.to_grid(p, K.Resampling.nearest, src_nodata=0)
        ml, al = _mtl_value(txt, f"RADIANCE_MULT_BAND_{band}"), _mtl_value(txt, f"RADIANCE_ADD_BAND_{band}")
        k1, k2 = _mtl_value(txt, f"K1_CONSTANT_BAND_{band}"), _mtl_value(txt, f"K2_CONSTANT_BAND_{band}")
        rad = ml * dn + al
        out.append(np.where(rad > 0, k2 / np.log(k1 / rad + 1), np.nan).astype("float32"))
    return out[0], out[1]
