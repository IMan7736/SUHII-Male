"""Central configuration for Stage 1 (local dataset reader) and Stage 2 (modelling).

Everything that a marker or you might want to change lives here.
Set the environment variable SUHI_FAST=1 for a quick smoke-test run.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
TAB_DIR = OUT_DIR / "tables"
SEED = 42
# Every seed-dependent model (deep models, RF, XGBoost) is fitted once per seed and reported as mean +- sd.
# Only the model initialisation / bootstrap changes between seeds; the data splits stay fixed.
SEEDS = tuple(int(x) for x in os.environ.get("SUHI_SEEDS", "42,43,44").split(","))
TORCH_THREADS = int(os.environ.get("SUHI_TORCH_THREADS", "4"))
FAST = os.environ.get("SUHI_FAST", "0") == "1"

# --------------------------------------------------------------------------
# STAGE 1 - local datasets (AAI_datasets folder, see its README.md)
# --------------------------------------------------------------------------
RAW_DIR = Path(os.environ.get("SUHI_RAW", ROOT.parent))          # folder holding landsat_8_9_c2_l2/, esa_worldcover/, ...
THERMAL_DIR = Path(os.environ.get("SUHI_THERMAL", RAW_DIR / "landsat_thermal"))   # Level-1 B10/B11 (NOT in the dataset; see README)
STUDY_START = "2013-04-01"
STUDY_END = "2025-12-31"

# Landsat grid shared by every scene in the dataset (EPSG:32643, 30 m)
GRID_CRS = "EPSG:32643"
GRID_ORIGIN = (322365.0, 482115.0)   # (x_min, y_max)
GRID_SHAPE = (960, 816)              # (rows, cols)
GRID_RES = 30.0

# Inhabited ("urban") islands, by OpenStreetMap id from osm_islands.json (names there are in Dhivehi)
URBAN_OSM = {
    "Male": ("relation", 14391899),
    "Hulhule": ("relation", 6615241),
    "Hulhumale": ("relation", 6615242),
    "Vilimale": ("way", 19882190),       # = Villingili
    "Thilafushi": ("way", 602730308),
}
# "Vilimale" (OSM way 19882190) IS Villingili: Vilimale is its administrative name as the fifth district of Male City
# (4.174 N, 73.485 E). The code and tables use "Vilimale"; the paper may write "Vilimale (Villingili)".
# Islands that look empty in OSM/WorldCover but are used (fuel depot, prison, reclamation) - never reference islands
NEVER_REFERENCE_OSM = {19882009, 302137566, 1067643669, 19881975, 19881900}   # Dhoonidhoo, Funadhoo, Gulhifalhu, Himmafushi, Huraa

N_REFERENCE = 8
REF_AREA_KM2 = (0.02, 1.5)
REF_MAX_BUILT_FRAC = 0.05            # ESA WorldCover built-up share
REF_MIN_TREE_FRAC = 0.5              # canopy-dominated. No building-free vegetated island exists in the scene, so the 7 references are
                                     # RESORT islands (36-207 buildings, built cover 0-2.4 %, tree cover 50-88 %): 'reference' = low
                                     # built-up cover under tree canopy, NOT uninhabited
REF_MIN_DIST_URBAN_M = 1000
POINTS_PER_URBAN_ISLAND = 300
POINTS_PER_REF_ISLAND = 120
COMPOSITE_WINDOW_DAYS = 45           # TRAILING clear-sky composite for the spectral indices: scenes from t-45 d to t (never after t)
INDEX_DENOM_EPS = 1e-6               # normalised-difference indices are NaN where |a + b| < this, then clipped to [-1, 1]
CONFIG_RADIUS_PX = 3                 # 90 m neighbourhood for land-cover configuration metrics
PATCH = 5
PATCH_RADIUS = PATCH // 2
WATER_NDWI = 0.15                    # composite NDWI above this = water on that date (handles reclamation)

# --------------------------------------------------------------------------
# STAGE 2 - modelling
# --------------------------------------------------------------------------
PANEL_PATH = DATA_DIR / "panel.parquet"
SYNTHETIC_PATH = DATA_DIR / "panel_synthetic.parquet"

BTD_RANGE = (0.0, 6.0)              # plausible B10-B11 brightness-temperature difference (K); humid tropical air gives 1-6 K here (1st-99th pct of clear land pixels). Outside it the split-window retrieval is unreliable
LST_RANGE = (285.0, 345.0)           # physically plausible LST range (K)
MIN_REF_PIXELS = 20                  # min valid reference pixels needed to define a date's reference
LAND_ONLY = True                     # drop rows whose centre pixel was water on that date
TRAIN_FRAC_DATES = 0.70              # earliest 70% of acquisition dates = training period
URBAN_BUILT_THRESHOLD = 0.30         # "urban pixel" = built-up share >= 30% (urban-class accuracy)
LOIO_INCLUDE_REF = False             # also hold out each reference island in leave-one-island-out
SEASONS = {                          # Maldivian monsoon calendar (edit if you prefer another definition)
    12: "NE monsoon", 1: "NE monsoon", 2: "NE monsoon", 3: "NE monsoon",
    4: "transition", 5: "transition", 11: "transition",
    6: "SW monsoon", 7: "SW monsoon", 8: "SW monsoon", 9: "SW monsoon", 10: "SW monsoon",
}
TRANSITIONAL = ("transition",)

K_RANGE = range(2, 9)                # candidate numbers of clusters
LATENT_DIM = 8
CLUSTER_MAX_ROWS = 20000             # rows used to train the autoencoder / DEC
SILHOUETTE_SAMPLE = 5000
N_STABILITY = 5                      # resamples for the cluster-stability test
SEQ_LEN = 4                          # LSTM look-back (previous acquisitions)
GAP_TOL_K = 3.0                      # gap-filling criterion: |error| <= 3 K (Kustura et al., 2025)
N_REF_SUBSETS = 12
MAX_FIT_ROWS = 120_000               # cap on rows used to fit any single model (keeps CPU run-time sane)

_EPOCHS = dict(ae=60, dec=30, cnn=50, dnn=80, lstm=50, gap=50)


def epochs(name: str) -> int:
    e = _EPOCHS[name]
    return max(2, int(e * 0.08)) if FAST else e


def rf_trees() -> int:
    return 40 if FAST else 250


def xgb_trees() -> int:
    return 60 if FAST else 400

