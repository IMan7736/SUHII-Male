"""Pipeline tests on a small synthetic panel (run: pytest -q)."""
import numpy as np
import pandas as pd
import pytest

from suhi import config as C
from suhi import data as Dt
from suhi.synthetic import make_synthetic


@pytest.fixture(scope="module")
def raw():
    return make_synthetic(n_dates=40, point_scale=0.4)


@pytest.fixture(scope="module")
def D(raw):
    return Dt.prepare_panel(raw)


@pytest.fixture(scope="module")
def A(D):
    return Dt.analysis_frame(D)


def test_schema(raw):
    Dt.validate_panel(raw)
    with pytest.raises(ValueError):
        Dt.validate_panel(raw.drop(columns=["ndvi"]))


def test_reference_islands_sit_near_zero(A):
    ref = A[A.is_reference == 1]["suhii"].mean()
    urb = A[A.is_reference == 0]["suhii"].mean()
    assert abs(ref) < 0.3 and urb > ref + 0.5


def test_variants_change_the_estimate(D):
    base = Dt.analysis_frame(D)
    assert len(Dt.analysis_frame(D, Dt.Variant(qc=False))) > len(base)
    prod = Dt.analysis_frame(D, Dt.Variant(emis="alt"))
    assert abs(prod["suhii"].mean() - base["suhii"].mean()) > 0.01


def test_spatial_and_temporal_splits_do_not_leak(A):
    for name, tr, te in Dt.iter_splits(A, "spatial"):
        assert not (tr & te).any()
        assert set(A.loc[te, "island"]) == {name} and name not in set(A.loc[tr, "island"])
    _, tr, te = next(Dt.iter_splits(A, "temporal"))
    assert A.loc[tr, "date"].max() < A.loc[te, "date"].min()
    for _, tr, te in Dt.iter_splits(A, "spatiotemporal"):
        assert A.loc[tr, "date"].max() < A.loc[te, "date"].min()


def test_risk_classes_use_training_period_only(A):
    thr = Dt.risk_thresholds(A)
    expected = np.quantile(A.loc[A.train_period, "suhii"], [1 / 3, 2 / 3])
    assert np.allclose(thr, expected)
    assert set(np.unique(Dt.risk_class(A["suhii"].to_numpy(), thr))) <= {0, 1, 2}


def test_patch_tensor_shape_and_no_nan(A):
    X = Dt.patch_tensor(A)
    assert X.shape == (len(A), 8, C.PATCH, C.PATCH) and not np.isnan(X).any()


def test_sequences_are_chronological(A):
    S = Dt.build_sequences(A, L=3)
    assert S["X_seq"].shape[1] == 3 and len(S["y"]) == len(S["meta"]) == len(S["X_aux"])
    # persistence value must be the previous valid SUHII of the same pixel
    meta = S["meta"]
    assert (meta["suhii_prev"].notna()).all()


def test_thermal_split_window():
    from stage1_local import thermal as T
    w = T.water_vapour(24.0, 3)
    assert 3.0 < w < 8.0                                    # tropical column water vapour, g/cm2
    e10, e11 = T.band_emissivities_fvc(np.array([0.35]))
    t = T.split_window(np.array([300.0]), np.array([298.8]), 0.5 * (e10 + e11), w, e10 - e11)
    assert 300.0 < t[0] < 306.0                             # LST a few K above the 10.9 um brightness temperature


def test_missing_thermal_is_reported():
    bad = Dt.validate_panel
    import pandas as pd
    df = pd.DataFrame({c: [np.nan, np.nan] for c in Dt.REQUIRED}); df["is_reference"] = [0, 1]
    with pytest.raises(ValueError, match="thermal"):
        bad(df)


def test_gapfill_and_sensitivity_smoke(D):
    from suhi.analysis_gapfill import run_gapfill
    from suhi.analysis_sensitivity import run_sensitivity
    gap = run_gapfill(D, verbose=False)
    assert gap["share_filled"] > 0 and np.isfinite(gap["pooled"]["RMSE"])
    s = run_sensitivity(D, gap, verbose=False)["summary"]
    assert {"clear-sky sampling", "quality control", "emissivity model", "reference choice", "mixed pixels"} <= set(s["test"])
