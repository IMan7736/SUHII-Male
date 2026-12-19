"""Stage 1 unit tests: index bounds, NaN guards, non-constant BSI, trailing composite, split-window inputs."""
import numpy as np
import pytest

from stage1_local import indices as I
from stage1_local import thermal as T


def test_indices_bounded_and_guarded():
    rng = np.random.default_rng(0)
    refl = {k: rng.uniform(-0.05, 0.6, 5000).astype("float32") for k in ("blue", "red", "nir", "swir1", "green")}
    refl["nir"][:10] = -refl["red"][:10]                       # denominator exactly zero for NDVI
    out = I.indices(**refl)
    for name, v in out.items():
        f = v[np.isfinite(v)]
        assert f.size > 0.9 * v.size, name
        assert f.min() >= -1 and f.max() <= 1, name
    assert np.isnan(out["ndvi"][:10]).all()


def test_normalised_difference_near_zero_denominator_is_nan():
    v = I.normalised_difference(np.array([0.1, 1e-8, 0.3]), np.array([-0.1, -1e-8, 0.1]))
    assert np.isnan(v[0]) and np.isnan(v[1]) and v[2] == pytest.approx(0.5)


def test_bsi_is_not_constant():
    rng = np.random.default_rng(1)
    built = dict(blue=0.10, red=0.15, nir=0.20, swir1=0.30, green=0.12)
    veg = dict(blue=0.03, red=0.04, nir=0.40, swir1=0.18, green=0.07)
    mix = {k: np.r_[np.full(50, built[k]), np.full(50, veg[k])] + rng.normal(0, 0.005, 100) for k in built}
    bsi = I.indices(**mix)["bsi"]
    assert np.nanstd(bsi) > 0.05
    assert np.nanmean(bsi[:50]) > np.nanmean(bsi[50:])         # bare/built brighter in SWIR+red than vegetation


def test_composite_window_is_trailing():
    days = np.array([0, 10, 30, 44, 46, 60, 100])
    for k in range(len(days)):
        win = I.trailing_window(days, k, 45)
        assert k in win
        assert all(days[j] <= days[k] and days[k] - days[j] <= 45 for j in win)
    assert I.trailing_window(days, 3, 45) == [0, 1, 2, 3]       # day 46 and 60 are AFTER day 44: excluded


def test_split_window_uses_delta_emissivity():
    e10, e11 = T.band_emissivities_fvc(np.array([0.1, 0.7]))
    assert e10[0] == pytest.approx(0.971) and e11[0] == pytest.approx(0.977)
    assert e10[1] == pytest.approx(0.987) and e11[1] == pytest.approx(0.989)
    w = T.water_vapour(24.0, 1)
    t10, t11 = np.array([300.0, 300.0]), np.array([298.0, 298.0])
    with_de = T.split_window(t10, t11, 0.5 * (e10 + e11), w, e10 - e11)
    without = T.split_window(t10, t11, 0.5 * (e10 + e11), w, 0 * e10)
    assert not np.allclose(with_de, without)
    assert np.all((with_de > 295) & (with_de < 315))


def test_smith_water_vapour_seasonal_lambda():
    # Smith (1966), 0-10 deg latitude: lambda = 3.37 (DJF) ... 2.64 (SON); Td = 24 C = 75.2 F
    expected = np.exp(0.1133 - np.log(3.37 + 1) + 0.0393 * 75.2)
    assert T.water_vapour(24.0, 1) == pytest.approx(expected, rel=1e-6)
    assert T.water_vapour(24.0, 10) > T.water_vapour(24.0, 1)    # smaller lambda -> more water vapour
    assert 3.0 < T.water_vapour(24.0, 7) < 8.0                   # tropical column, g cm-2
