"""Panel loading, SUHII computation, splits, patches and sequences (no torch here)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
import pandas as pd

from . import config as C

P = C.PATCH
PATCH_BANDS = ["lst", "ndvi", "ndwi", "ndbi", "bsi", "lc"]
CLASS_NAMES = ["Low", "Moderate", "High"]


def pcol(band: str, r: int, c: int) -> str:
    return f"p_{band}_{r}_{c}"


def patch_columns(band: str) -> list[str]:
    return [pcol(band, r, c) for r in range(P) for c in range(P)]


SCALAR_COLS = [
    "point_id", "island", "is_reference", "lon", "lat", "date",
    "lst_alt_k", "lst_fvc_k", "btd_k", "emis_alt", "emis_fvc",
    "qa_cloud", "qa_shadow", "qa_cirrus", "qa_dilated", "qa_radsat",
    "ndvi", "ndwi", "ndbi", "bsi", "lc",
    "built_frac", "tree_frac", "veg_frac", "bare_frac", "water_frac", "edge_density", "class_richness",
    "era5_t2m_k", "era5_td_k", "era5_u10", "era5_v10", "era5_sp_pa", "era5_p0", "era5_p7",
]
REQUIRED = SCALAR_COLS + [c for b in PATCH_BANDS for c in patch_columns(b)]

# ---- feature sets (Section 3.5 - 3.7 of the draft)
SPECTRAL = ["ndvi", "ndwi", "ndbi", "bsi"]
LANDCOVER = ["built_frac", "tree_frac", "veg_frac", "bare_frac", "water_frac", "edge_density", "class_richness"]
METEO = ["t2m_c", "rh", "wspd", "sp_kpa", "log_p0", "log_p7"]
CALENDAR = ["doy_sin", "doy_cos"]
TAB_BASE = SPECTRAL + LANDCOVER + METEO + CALENDAR
AUX = METEO + CALENDAR                       # low-resolution inputs for the multi-block CNN / gap-fill CNN
FEATURE_GROUPS = {"spectral": SPECTRAL, "landcover": LANDCOVER, "meteorology": METEO, "calendar": CALENDAR}


# ------------------------------------------------------------------ loading
def validate_panel(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Panel is missing {len(missing)} required columns, e.g. {missing[:8]}")
    if df["is_reference"].nunique() < 2:
        raise ValueError("Panel needs both urban (is_reference=0) and reference (is_reference=1) pixels")
    _check_thermal(df)
    _check_indices(df)


def _check_indices(df):
    """Normalised-difference indices must lie in [-1, 1] (Stage 1 guards the denominator and clips)."""
    cols = [c for c in df.columns if c in SPECTRAL or any(c.startswith(f"p_{b}_") for b in SPECTRAL)]
    bad = {}
    for c in cols:
        v = df[c].to_numpy(dtype=float)
        v = v[np.isfinite(v)]
        if v.size and (v.min() < -1.0001 or v.max() > 1.0001):
            bad[c] = (float(v.min()), float(v.max()))
    if bad:
        raise ValueError(f"Spectral indices outside [-1, 1] - rebuild the panel with the current Stage 1: {list(bad.items())[:4]}")


def _check_thermal(df):
    if not np.isfinite(df["lst_fvc_k"].to_numpy(dtype=float)).any():
        raise ValueError("The panel has no land surface temperature (lst_fvc_k is empty): no thermal bands were found when "
                         "it was built. Add Landsat 8/9 B10/B11 (see README 'Thermal data'), re-run stage1_local.build_panel.")


def load_panel(path=None) -> pd.DataFrame:
    path = path or C.PANEL_PATH
    path = str(path)
    df = pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    validate_panel(df)
    f64 = df.select_dtypes("float64").columns.difference(["lon", "lat"])
    df[f64] = df[f64].astype("float32")
    return df.sort_values(["point_id", "date"]).reset_index(drop=True)


def land_purity(df: pd.DataFrame) -> np.ndarray:
    """Share of non-water cells in the central 3 x 3 of the land-cover patch (mixed-pixel check)."""
    cols = [pcol("lc", r, c) for r in (1, 2, 3) for c in (1, 2, 3)]
    a = df[cols].to_numpy(dtype=float)
    valid = ~np.isnan(a)
    n = valid.sum(1)
    land = ((a != 0) & valid).sum(1)
    return np.where(n > 0, land / np.maximum(n, 1), np.nan)


def prepare_panel(df: pd.DataFrame) -> pd.DataFrame:
    """Derived columns shared by every analysis. Returns a new frame; the input is untouched."""
    D = df.copy(deep=False)
    D["cloud_any"] = (D[["qa_cloud", "qa_shadow", "qa_cirrus", "qa_dilated"]].fillna(1).sum(axis=1) > 0).to_numpy()
    t, td = D["era5_t2m_k"] - 273.15, D["era5_td_k"] - 273.15
    D["t2m_c"] = t
    D["rh"] = 100 * np.exp(17.625 * td / (243.04 + td)) / np.exp(17.625 * t / (243.04 + t))
    D["wspd"] = np.hypot(D["era5_u10"], D["era5_v10"])
    D["sp_kpa"] = D["era5_sp_pa"] / 1000.0
    D["log_p0"] = np.log1p(D["era5_p0"].clip(lower=0))
    D["log_p7"] = np.log1p(D["era5_p7"].clip(lower=0))
    doy = D["date"].dt.dayofyear
    D["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    D["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    D["season"] = D["date"].dt.month.map(C.SEASONS)
    D["purity3"] = land_purity(D)
    D["is_urban"] = (D["is_reference"] == 0)
    cut = date_cutoff(D)
    D["train_period"] = D["date"] <= cut
    if C.LAND_ONLY:
        D = D[D["lc"].fillna(-1) != 0]
    D = D.reset_index(drop=True)
    D.attrs["cutoff"] = cut
    return D


def date_cutoff(D: pd.DataFrame, frac: float = C.TRAIN_FRAC_DATES) -> pd.Timestamp:
    dates = np.sort(D["date"].unique())
    return pd.Timestamp(dates[max(int(len(dates) * frac) - 1, 0)])


# ------------------------------------------------------------------ SUHII under a processing variant
@dataclass(frozen=True)
class Variant:
    emis: str = "fvc"                 # "fvc" (study default) or "alt" (class-based emissivity from WorldCover)
    qc: bool = True                   # apply ST_QA / saturation quality control
    clear: bool = True                # drop cloud-flagged pixels
    ref_islands: tuple | None = None  # restrict the reference set to these islands
    purity: float | None = None       # require >= this share of land cells in the central 3 x 3
    label: str = "baseline"


def with_suhii(D: pd.DataFrame, v: Variant = Variant(), lst: np.ndarray | None = None,
               valid: np.ndarray | None = None) -> pd.DataFrame:
    """Add lst, valid, ref_med, suhii, lst_anom for one processing variant.

    SUHII(pixel, date) = LST(pixel, date) - median LST(reference pixels, date)   [draft, Section 3.2]
    `lst`/`valid` can be passed to analyse a reconstructed (gap-filled) surface.
    """
    out = D.copy(deep=False)
    if lst is None:
        col = "lst_fvc_k" if v.emis == "fvc" else "lst_alt_k"
        lst = D[col].to_numpy(dtype=float)
        ok = np.isfinite(lst) & (lst >= C.LST_RANGE[0]) & (lst <= C.LST_RANGE[1])
        if v.clear:
            ok &= ~D["cloud_any"].to_numpy()
        if v.qc:
            b = D["btd_k"].to_numpy(dtype=float)
            ok &= (b >= C.BTD_RANGE[0]) & (b <= C.BTD_RANGE[1]) & (D["qa_radsat"].fillna(1).to_numpy() == 0)
        if v.purity is not None:
            ok &= D["purity3"].to_numpy(dtype=float) >= v.purity
    else:
        lst = np.asarray(lst, dtype=float)
        ok = np.asarray(valid, dtype=bool) if valid is not None else np.isfinite(lst)
    out["lst"] = np.where(ok, lst, np.nan)
    out["valid"] = ok

    is_ref = D["is_reference"].to_numpy() == 1
    if v.ref_islands is not None:
        is_ref = is_ref & D["island"].isin(v.ref_islands).to_numpy()
    r = pd.DataFrame({"date": D["date"].to_numpy()[is_ref & ok], "lst": lst[is_ref & ok]})
    g = r.groupby("date")["lst"].agg(["median", "count"])
    g = g[g["count"] >= C.MIN_REF_PIXELS]["median"]
    out["ref_med"] = D["date"].map(g).to_numpy(dtype=float)
    out["suhii"] = np.where(ok, lst - out["ref_med"].to_numpy(), np.nan)

    base_rows = ok & D["train_period"].to_numpy()
    base = pd.Series(lst[base_rows]).groupby(D["point_id"].to_numpy()[base_rows]).mean()
    out["lst_anom"] = np.where(ok, lst - D["point_id"].map(base).to_numpy(dtype=float), np.nan)
    return out


def analysis_frame(D: pd.DataFrame, v: Variant = Variant(), **kw) -> pd.DataFrame:
    """Rows with a valid SUHII under variant `v` (reset index)."""
    X = with_suhii(D, v, **kw)
    return X[X["valid"] & np.isfinite(X["suhii"])].reset_index(drop=True)


def island_summary(A: pd.DataFrame) -> pd.DataFrame:
    g = A.groupby(["island", "is_reference"])["suhii"]
    return g.agg(n="size", mean="mean", median="median", sd="std").round(3).reset_index()


# ------------------------------------------------------------------ splits (Section 3.10)
def held_out_islands(A: pd.DataFrame) -> list[str]:
    isl = A.loc[A["is_reference"] == 0, "island"].unique().tolist()
    if C.LOIO_INCLUDE_REF:
        isl += A.loc[A["is_reference"] == 1, "island"].unique().tolist()
    return sorted(isl)


def iter_splits(A: pd.DataFrame, mode: str) -> Iterator[tuple[str, np.ndarray, np.ndarray]]:
    """Yield (name, train_mask, test_mask).

    spatial        leave-one-island-out (primary)
    temporal       earliest 70% of dates -> latest 30%
    spatiotemporal held-out island AND later dates (strictest)
    """
    tp = A["train_period"].to_numpy()
    if mode == "temporal":
        yield "temporal", tp, ~tp
        return
    isl = A["island"].to_numpy()
    for name in held_out_islands(A):
        te_isl = isl == name
        if mode == "spatial":
            yield name, ~te_isl, te_isl
        elif mode == "spatiotemporal":
            yield name, (~te_isl) & tp, te_isl & ~tp
        else:
            raise ValueError(mode)


def _cap(fit: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    idx = np.flatnonzero(fit)
    if len(idx) <= C.MAX_FIT_ROWS:
        return fit
    out = np.zeros_like(fit)
    out[rng.choice(idx, C.MAX_FIT_ROWS, replace=False)] = True
    return out


def inner_split(A: pd.DataFrame, train: np.ndarray, mode: str, rng: np.random.Generator):
    """Split a training mask into (fit, validation) without leakage (grouped by island or chronological)."""
    idx = np.flatnonzero(train)
    if mode == "spatial":
        isl = np.unique(A["island"].to_numpy()[idx])
        if len(isl) > 1:
            va_isl = rng.choice(isl)
            va = train & (A["island"].to_numpy() == va_isl)
            return _cap(train & ~va, rng), va
    else:   # chronological: last 15% of the training dates
        d = np.sort(A["date"].iloc[idx].unique())
        cut = d[int(len(d) * 0.85)]
        va = train & (A["date"].to_numpy() > cut)
        if va.sum() > 0 and (train & ~va).sum() > 0:
            return _cap(train & ~va, rng), va
    va = np.zeros(len(A), dtype=bool)
    va[rng.choice(idx, size=max(1, len(idx) // 7), replace=False)] = True
    return _cap(train & ~va, rng), va & train


def risk_thresholds(A: pd.DataFrame) -> np.ndarray:
    """SUHII tertiles from the TRAINING period only (Section 3.6)."""
    return np.quantile(A.loc[A["train_period"], "suhii"], [1 / 3, 2 / 3])


def risk_class(suhii: np.ndarray, thr: np.ndarray) -> np.ndarray:
    return np.digitize(suhii, thr).astype(np.int64)


# ------------------------------------------------------------------ patches
def patch_tensor(A: pd.DataFrame, bands=("ndvi", "ndwi", "ndbi", "bsi", "lc"), include_lst=False) -> np.ndarray:
    """(N, C, 5, 5) float32. Land cover becomes 4 binary channels (built / vegetation / bare / water).

    include_lst adds the cloud-masked LST patch relative to the date's reference median -
    the centre cell IS the target, so this is the near-leaky "draft-spec" variant, kept only as
    a clearly labelled ablation.
    """
    chans = []
    for b in bands:
        arr = A[patch_columns(b)].to_numpy(dtype=np.float32).reshape(-1, P, P)
        if b == "lc":
            lab = np.nan_to_num(arr, nan=-1)
            chans += [(lab == 6), (np.isin(lab, [1, 2, 3, 4, 5])), (lab == 7), (lab == 0)]
        else:
            chans.append(_fill_patch(arr))
    if include_lst:
        arr = A[patch_columns("lst")].to_numpy(dtype=np.float32).reshape(-1, P, P) - A["ref_med"].to_numpy(dtype=np.float32)[:, None, None]
        chans.append(_fill_patch(arr))
    return np.stack([c.astype(np.float32) for c in chans], axis=1)


def _fill_patch(arr: np.ndarray) -> np.ndarray:
    m = np.nanmean(arr.reshape(len(arr), -1), axis=1) if len(arr) else np.array([])
    m = np.nan_to_num(m, nan=0.0)
    return np.where(np.isnan(arr), m[:, None, None], arr)


def feature_matrix(A: pd.DataFrame, cols: list[str]) -> np.ndarray:
    return np.nan_to_num(A[cols].to_numpy(dtype=np.float32), nan=0.0)


# ------------------------------------------------------------------ sequences (Section 3.4 step 7)
SEQ_COLS = ["suhii", "lst_anom", "t2m_c", "rh", "wspd", "log_p0", "log_p7"]


def build_sequences(A: pd.DataFrame, L: int = C.SEQ_LEN) -> dict:
    """One sample per (pixel, target date): the L previous valid acquisitions -> SUHII at the next one.

    X_seq : (N, L, len(SEQ_COLS)+1)  history features + days-since-previous (scaled /30)
    X_aux : (N, A)                   static surface descriptors + the target date's met/calendar (the
                                      'next-day forecast' inputs of Ge et al., 2025) + gap to target
    """
    A = A.sort_values(["point_id", "date"]).reset_index(drop=True)
    static = SPECTRAL + LANDCOVER
    tgt_aux = AUX
    seq_feat = np.nan_to_num(A[SEQ_COLS].to_numpy(dtype=np.float32))
    days = A["date"].map(pd.Timestamp.toordinal).to_numpy(dtype=np.float32)
    st = np.nan_to_num(A[static + tgt_aux].to_numpy(dtype=np.float32))
    pid = A["point_id"].to_numpy()
    starts = np.r_[0, np.flatnonzero(pid[1:] != pid[:-1]) + 1, len(A)]
    prev_gap = np.zeros(len(A), dtype=np.float32)          # days since the previous acquisition of the same pixel
    same = pid[1:] == pid[:-1]
    prev_gap[1:] = np.where(same, days[1:] - days[:-1], 0.0)
    Xs, Xa, y, rows = [], [], [], []
    for s, e in zip(starts[:-1], starts[1:]):
        for i in range(s + L, e):
            hist = seq_feat[i - L:i]
            Xs.append(np.concatenate([hist, (prev_gap[i - L:i] / 30.0)[:, None]], axis=1))
            Xa.append(np.r_[st[i], prev_gap[i] / 30.0])
            y.append(A["suhii"].iat[i])
            rows.append(i)
    meta = A.iloc[rows].reset_index(drop=True)
    meta["suhii_prev"] = A["suhii"].to_numpy()[np.array(rows) - 1]
    return {
        "X_seq": np.asarray(Xs, dtype=np.float32),
        "X_aux": np.asarray(Xa, dtype=np.float32),
        "y": np.asarray(y, dtype=np.float32),
        "meta": meta,
        "aux_names": static + tgt_aux + ["gap_to_target"],
    }
