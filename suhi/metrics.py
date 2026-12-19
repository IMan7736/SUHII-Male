from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, mean_absolute_error, mean_squared_error, r2_score


def reg_metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    if len(y) < 2:
        return {"R2": np.nan, "RMSE": np.nan, "MAE": np.nan, "n": len(y)}
    return {
        "R2": r2_score(y, p),
        "RMSE": float(np.sqrt(mean_squared_error(y, p))),
        "MAE": mean_absolute_error(y, p),
        "n": len(y),
    }


def cls_metrics(y, p, urban_mask=None, n_classes: int = 3) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    out = {"OA": float((y == p).mean()), "macroF1": f1_score(y, p, average="macro", labels=range(n_classes), zero_division=0), "n": len(y)}
    for c in range(n_classes):
        m = y == c
        out[f"acc_class{c}"] = float((p[m] == c).mean()) if m.any() else np.nan
    if urban_mask is not None and np.asarray(urban_mask).any():
        um = np.asarray(urban_mask)
        out["OA_urban"] = float((y[um] == p[um]).mean())
    else:
        out["OA_urban"] = np.nan
    return out


def confusion(y, p, n_classes: int = 3) -> np.ndarray:
    return confusion_matrix(y, p, labels=range(n_classes))


def pooled(df: pd.DataFrame, group_cols, y="y_true", p="y_pred") -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(group_cols):
        key = key if isinstance(key, tuple) else (key,)
        rows.append({**dict(zip(group_cols, key)), **reg_metrics(g[y], g[p])})
    return pd.DataFrame(rows)


def seeds_for(model: str) -> tuple:
    """Seed set for a model: deterministic baselines (MLR, persistence) run once, everything else once per seed."""
    from . import config as C
    return (C.SEEDS[0],) if model in ("MLR", "Persistence") else tuple(C.SEEDS)


def seed_summary(per_seed: pd.DataFrame, keys: list, metrics: list, sort_by: str | None = None,
                 ascending: bool = True) -> pd.DataFrame:
    """Collapse one row per (keys..., seed) into mean, sd, min and max per metric (sd = 0 for single-seed models).

    The headline column keeps the metric's own name (the mean across seeds); '<metric>_sd' is the spread."""
    rows = []
    for k, g in per_seed.groupby(keys, sort=False):
        k = k if isinstance(k, tuple) else (k,)
        row = dict(zip(keys, k))
        row["n_seeds"] = int(g["seed"].nunique())
        for m in metrics:
            v = g[m].astype(float)
            row[m] = float(v.mean())
            row[f"{m}_sd"] = float(v.std(ddof=1)) if len(v) > 1 else 0.0
            row[f"{m}_min"], row[f"{m}_max"] = float(v.min()), float(v.max())
        for extra in ("train_time_s", "size"):
            if extra in g:
                row[extra] = float(g[extra].mean())
        rows.append(row)
    out = pd.DataFrame(rows)
    if sort_by:
        out = out.sort_values(sort_by, ascending=ascending).reset_index(drop=True)
    return out


def pm(df: pd.DataFrame, metric: str, digits: int = 3) -> pd.Series:
    """'mean ± sd' strings for printing / the paper."""
    return df[metric].round(digits).astype(str) + " ± " + df[f"{metric}_sd"].round(digits).astype(str)
