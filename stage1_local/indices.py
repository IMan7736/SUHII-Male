"""Pure-numpy helpers for the spectral indices and the clear-sky composite (unit-tested in tests/test_stage1.py)."""
from __future__ import annotations

import numpy as np

from suhi import config as C


def normalised_difference(a, b, eps: float = C.INDEX_DENOM_EPS):
    """(a - b) / (a + b), NaN where |a + b| < eps, clipped to [-1, 1].

    Surface reflectance can be slightly negative over water and in shadow, so an unguarded ratio explodes
    (values of -100 to +190 were seen before this guard).
    """
    a = np.asarray(a, dtype="float32")
    b = np.asarray(b, dtype="float32")
    den = a + b
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (a - b) / den
    out = np.where(np.abs(den) < eps, np.nan, out)
    return np.clip(out, -1.0, 1.0).astype("float32")


def indices(blue, red, nir, swir1, green):
    """NDVI, NDWI (McFeeters), NDBI and the Bare Soil Index from Landsat 8/9 surface reflectance.

    BSI = ((SWIR1 + Red) - (NIR + Blue)) / ((SWIR1 + Red) + (NIR + Blue)) uses optical bands only. It replaces
    NDBaI, whose SWIR-vs-thermal definition mixes reflectance with kelvin (it was ~ -0.998 everywhere) and would
    also feed the same-date thermal band into the inputs.
    """
    return {
        "ndvi": normalised_difference(nir, red),
        "ndwi": normalised_difference(green, nir),
        "ndbi": normalised_difference(swir1, nir),
        "bsi": normalised_difference(np.asarray(swir1) + np.asarray(red), np.asarray(nir) + np.asarray(blue)),
    }


def trailing_window(days: np.ndarray, k: int, window_days: int = C.COMPOSITE_WINDOW_DAYS) -> list[int]:
    """Scenes used for the composite of scene k: acquired on the same day or up to `window_days` BEFORE it.

    Trailing, never centred: a centred window would let the inputs of date t see scenes from after t
    (look-ahead leakage for the next-acquisition forecast and the water/reclamation override).
    """
    days = np.asarray(days)
    lag = days[k] - days
    win = np.flatnonzero((lag >= 0) & (lag <= window_days))
    assert np.all(days[win] <= days[k]), "composite window must not contain future scenes"
    return win.tolist()
