# SUHII deep learning - Malé, Maldives (UFCFUR-15-3)

Code for the methodology in *Deep learning for satellite-derived surface urban heat island intensity in Malé*.
Two stages, as in Section 3.1 of the paper. Stage 1 reads the local `AAI_datasets` folder; Stage 2 runs from the panel alone.

| Stage | What | Needs |
|---|---|---|
| **1** `stage1_local/` | WorldCover + OSM + Overture -> islands and sample pixels; Landsat 8/9 L2 + thermal bands + ERA5 -> pixel x date panel (parquet) | the dataset folder and `landsat_thermal/` |
| **2** `suhi/`, `run_all.py`, `suhi_stage2.ipynb` | Clustering, CNN, DNN, LSTM, gap-filling, sensitivity analysis | Python (torch, scikit-learn, xgboost) |

## Quick start (after cloning)

The built panel (`data/panel.parquet/`) is in the repo, so **skip Stage 1**: it needs the raw `AAI_datasets` folder (Landsat, WorldCover, OSM, ERA5, thermal exports), which is not on GitHub.

```bash
git clone https://github.com/IMan7736/SUHII-Male.git
cd SUHII-Male
python -m venv .venv
.venv\Scripts\activate                     # Windows;  source .venv/bin/activate on Linux/macOS
pip install -r requirements.txt
pytest -q                                  # check the install (16 tests)
python run_all.py > run.log                # full 3-seed run, about 4-4.5 hours on a desktop CPU
python -m nbconvert --to notebook --execute suhi_stage2.ipynb --output suhi_stage2_executed.ipynb
```

To just look at the results without running anything, open `suhi_stage2_executed.ipynb`, `outputs/tables/`, `outputs/figures/` and `outputs/run_summary.json`.

## Install

One environment runs both stages (`requirements.txt` lists Stage 1 and Stage 2 packages with the tested minimum versions):

```bash
python -m venv .venv
.venv\Scripts\activate                     # Windows;  source .venv/bin/activate on Linux/macOS
pip install torch --index-url https://download.pytorch.org/whl/cpu   # optional: CPU-only torch, smaller download
pip install -r requirements.txt
pytest -q                                  # 16 tests (Stage 1 indices/composite/thermal + Stage 2 pipeline)
```

## Run order

```bash
# Stage 1 (run from this folder; SUHI_RAW defaults to the parent folder = AAI_datasets)
python -m stage1_local.build_static         # islands, reference selection, sample pixels -> data/points.csv, data/islands_summary.csv
python -m stage1_local.build_panel          # -> data/panel.parquet (about 5 min)
#   on a machine with a short command time limit: --phase 1, then --phase 2 --part 0/6 ... --part 5/6
#   (panel.parquet then becomes a folder of 6 part files; Stage 2 reads it the same way)

# Stage 2
python run_all.py                           # real panel -> outputs/tables, outputs/figures, outputs/run_summary.json
python make_notebook.py
python -m nbconvert --to notebook --execute suhi_stage2.ipynb --output suhi_stage2_executed.ipynb
SUHI_FAST=1 python run_all.py --synthetic   # optional: quick smoke test on SYNTHETIC data (code test only)
```

The `VAR=value command` lines are Linux/macOS (and Git Bash) syntax. In Windows Command Prompt, set the variable first: `set SUHI_FAST=1` then `python run_all.py --synthetic`; in PowerShell, `$env:SUHI_FAST=1`.

`run_all.py` prints as it goes (line-buffered), so `python run_all.py > run.log` can be followed live. With three seeds the full run takes about 4-4.5 hours on a desktop CPU (the reported run took 261 minutes); `SUHI_SEEDS=42` runs a single seed for a quick look (never report single-seed numbers).

The notebook checks the real panel, prints its size, and by default shows the tables and figures from the last `run_all.py` (it refuses to run if they came from a different panel). Set `RECOMPUTE = True` in its first cell to re-run every analysis inside the notebook. It never falls back to synthetic data unless `SUHI_ALLOW_SYNTHETIC=1` is set.

## Thermal data and LST

The dataset has no land surface temperature product for Malé, so LST is retrieved from Landsat 8/9 **bands 10 and 11** with the generalised **split-window algorithm** of Jiménez-Muñoz et al. (2014), `stage1_local/thermal.py`:

```
LST = T10 + c1 (T10 - T11) + c2 (T10 - T11)^2 + c0 + (c3 + c4 w)(1 - e) + (c5 + c6 w) de
c0..c6 = -0.268, 1.378, 0.183, 54.30, -2.238, -129.20, 16.40      (checked against published reproductions of Table I)
e  = (e10 + e11) / 2,   de = e10 - e11
```

* **Emissivity (default, FVC):** e_i = e_soil,i (1 - Pv) + e_veg,i Pv with Pv = ((NDVI - 0.2)/0.3)^2 (Sobrino et al., 2008); soil 0.971 / 0.977 and vegetation 0.987 / 0.989 for bands 10 / 11; water 0.991 in both bands (de = 0). The **class-based alternative** (`lst_alt_k`) uses a WorldCover-weighted mean emissivity (built 0.960, tree 0.990, ...) with the same de.
* **Water vapour:** Smith (1966), W [cm] = exp(0.1133 - ln(lambda + 1) + 0.0393 Td[°F]), from the ERA5 dew point at the overpass hour, with lambda for latitude 0-10° by season (DJF 3.37, MAM 2.85, JJA 2.80, SON 2.64). This is a coarse proxy for column water vapour.
* **QC:** pixels are kept when T10 - T11 is within 0-6 K (`BTD_RANGE`) and 285 K <= LST <= 345 K. The code also reads QA_RADSAT bits 9-10, but Collection 2 does not use those bits for the thermal bands (the flag is 0 for every panel row), so it removes nothing: there is no effective thermal-saturation screen.
* **Model fitting (`suhi/nn.py`):** AdamW (learning rate 2e-3, weight decay 1e-4, batch 512); the validation set drives ReduceLROnPlateau (halving the learning rate after 3 epochs without improvement), early stopping (patience 10) and selection of the best-validation checkpoint, which is restored at the end. Validation is a held-out island (spatial) or the last 15 % of training dates (temporal). Each model is fitted on at most 120,000 randomly sampled training rows (`MAX_FIT_ROWS`).
* **Gap-filling scope:** the gap-fill CNN is trained leave-one-island-out over **all dates**, before any temporal split. The all-sky (gap-filled) surface therefore contains information from later dates, so the "gap-filled vs cloud-free" temporal hold-out comparison is not evidence of independent future predictive skill.
* Thermal bands were exported from Google Earth Engine (`python -m stage1_local.export_thermal_gee --project YOUR_PROJECT`, Tier 1 TOA with Tier 2 fallback) into `<dataset folder>/landsat_thermal/`; USGS Level-1 B10/B11 + MTL files in that folder work too.
* Absolute LST error of 1.5-2 K is typical for split-window retrievals; SUHII, a difference between pixels of the same scene, is less affected. Band 11 has a known stray-light/calibration issue.

## Spectral indices and composites

* **NDVI, NDWI, NDBI and BSI** come from Landsat surface reflectance (`stage1_local/indices.py`). Each index is NaN where |denominator| < 1e-6 (`INDEX_DENOM_EPS`) and clipped to [-1, 1]; `suhi/data.py` refuses a panel whose indices fall outside [-1, 1].
* **BSI (Bare Soil Index)** = ((SWIR1 + Red) - (NIR + Blue)) / ((SWIR1 + Red) + (NIR + Blue)) replaces NDBaI. NDBaI's SWIR-versus-thermal definition mixed reflectance (0-1) with brightness temperature in kelvin, giving about -0.998 everywhere, and any thermal-band version would put same-date temperature into the inputs. The suggested (SWIR1 - NIR)/(SWIR1 + NIR) is NDBI, which is already an input.
* Indices are taken from a **trailing** clear-sky median composite: all clear observations from 45 days before the date up to and including the date (`COMPOSITE_WINDOW_DAYS`), never later scenes. `trailing_window()` asserts this, a test checks it, and the panel records `composite_first_date` and `composite_n_scenes` for every row.

## Islands

* **Urban (5):** Malé, Hulhulé, Hulhumalé (Phase 1 + 2 as one OSM polygon), **Vilimalé (= Villingili)** and Thilafushi, matched by OSM id (`URBAN_OSM` in `suhi/config.py`). Vilimalé is Villingili's administrative name as the fifth district of Malé City (4.174 N, 73.485 E); the code and tables call it "Vilimale". Thilafushi is an industrial reclamation island; drop it from `URBAN_OSM` for residential islands only.
* **Reference (7): canopy-dominated resort islands**, not uninhabited islands: Hudhuranfushi, Kanifinolhu, Lankanfushi, Kuda Huraa, Kanuhuraa, Embudhu Finolhu, Thulhagiri. Each has 36-207 building footprints, built cover 0-2.4 % and tree cover 50-88 % (`data/islands_summary.csv`). No building-free vegetated island exists in the scene, so "reference" means **low built-up cover under tree canopy**. They are small (36-120 sampled pixels), so many pixels mix land and water; the mixed-pixel sensitivity test checks this.
* Land cover is WorldCover 2021 (static); per date, pixels whose composite NDWI exceeds 0.15 are set to water, which removes reclaimed land before reclamation.

## Scenes

359 Landsat 8/9 L2 folders for path 145 / row 57 are used, minus `LC08_L2SR_145057_20220616`, which has no QA_PIXEL band: **358 scenes**. One further folder, `LC09_L2SR_146057_20211123`, is from the neighbouring path 146 and is ignored by `list_scenes()`.

## Seeds and reproducibility

* Every seed-dependent model (DNN, CNN, LSTM, DEC, gap-filling CNN, random forest, XGBoost) is fitted once per seed in `C.SEEDS` (default 42, 43, 44; set `SUHI_SEEDS`) on the **same** splits. Tables report the mean with `_sd`, `_min` and `_max` columns; `*_per_seed_*.csv` holds every seed. MLR and persistence are deterministic and run once (sd = 0).
* PyTorch runs with `torch.use_deterministic_algorithms(True)` and a fixed thread count (`SUHI_TORCH_THREADS`, default 4). Even so, CPU results can differ slightly between machines and library versions, which is why results are reported over seeds and not as a single run. Do not claim a ranking between models whose mean ± sd overlap.
* Regression tables include `fold_R2_min` / `fold_R2_max`, and `03_regression_folds_<mode>.csv` gives R² per held-out island and seed, so a single collapsed fold (e.g. the DNN on Hulhulé) is visible instead of hiding inside a pooled number.
* Clustering: k is chosen for **both** k-means and DEC in the same raw standardised feature space (like-for-like). `01_cluster_summary.csv` reports separation (silhouette and Davies-Bouldin, raw and DEC latent space) and stability (adjusted Rand index over re-trained resamples) side by side. DEC is better separated in its latent space but less stable than k-means; these are separate claims.
* The gap-filling reconstruction is the mean of the three seed models; `run_summary.json` gives the ensemble accuracy and the single-seed mean ± sd.
* `outputs/run_summary.json` records the seed set, a hash of the code (`code_sha256_16`), the git commit when the folder is a git repository, Python and package versions, and the key pooled metrics of every analysis. Regenerate final tables from one tagged code version.

## Results

See `outputs/run_summary.json` and `outputs/tables/` from the latest full run; the numbers quoted in the paper must come from the same run (check `provenance.code_sha256_16`).

## Paper section -> code

| Section | Code |
|---|---|
| 3.2 reference design, SUHII | `suhi/data.py: with_suhii` |
| 3.4 preprocessing | `stage1_local/build_panel.py` (masking, composites, patches), `stage1_local/indices.py`, `stage1_local/thermal.py` (LST), `suhi/data.py` |
| 3.5 deep embedded clustering vs k-means | `suhi/analysis_clustering.py` |
| 3.6 CNN classification vs RF / XGBoost | `suhi/analysis_classification.py` |
| 3.7 DNN regression vs MLR / RF / XGBoost | `suhi/analysis_regression.py` |
| 3.8 LSTM + model zoo | `suhi/analysis_sequence.py` |
| 3.9 CNN gap-filling | `suhi/analysis_gapfill.py` |
| 3.10 validation (leave-one-island-out, temporal 70/30, grouped inner folds) | `suhi/data.py: iter_splits, inner_split` |
| 3.11 bias and sensitivity analysis | `suhi/analysis_sensitivity.py` |
| 3.12 prediction vs inference | group ablation + tree importance in `analysis_regression.py` (predictive, not causal) |
| 3.13 visualisation plan | `suhi/viz.py` |
| 3.14 reproducibility | seeds and provenance (`suhi/config.py`, `run_summary.json`), parquet panel, notebook |

## Design decisions worth knowing

1. **Same-date LST is not an input to the main regression/classification.** SUHII = LST - reference median, so the same-date LST anomaly makes the target near-deterministic. It is kept as a labelled ablation (`include_lst=True`).
2. **The gap-filling CNN is trained on valid Landsat pixels** and evaluated on held-out islands. A model trained only on clear-sky pixels can recover cloud-related cooling only through its weather inputs, so the all-sky SUHII is a sensitivity check, not a corrected value.
3. **ERA5 is a single grid point** for the atoll (Open-Meteo), so meteorology explains differences between dates, not between islands.
4. Only the Landsat daytime overpass (about 10:20 local time) exists: daytime SUHII only.
5. Rows whose centre pixel is water on that date are dropped. Heat-risk tertiles are computed on the training period over all islands; per-class accuracy is reported.

## Configuration worth a look (`suhi/config.py`)

`URBAN_OSM`, reference criteria (`REF_*`), `BTD_RANGE`, `COMPOSITE_WINDOW_DAYS`, `INDEX_DENOM_EPS`, `SEEDS`, `MIN_REF_PIXELS`, `SEASONS`, `LOIO_INCLUDE_REF`, `POINTS_PER_*`, `MAX_FIT_ROWS`, epochs. `SUHI_FAST=1` shrinks everything for smoke tests.

## Files

* `outputs/tables/*.csv`, `outputs/figures/*.png` (13 figures, numbered in the order of Section 3.13), `outputs/run_summary.json`.
* `data/points.csv`, `data/static.npz`, `data/islands_summary.csv`: Stage 1 static outputs. `data/panel.parquet/`: the panel (6 part files, about 320 MB, included in the repo so Stage 2 runs straight after cloning).
* `data/_pass1.pkl` (about 350 MB): Stage 1 intermediate cache of per-scene extractions, written by `build_panel --phase 1` and read by `--phase 2`. Safe to delete after the panel is built.
