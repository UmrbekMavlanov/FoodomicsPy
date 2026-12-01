"""
Reference tests for preprocessing and PLS.

Every result from FoodomicsPy is compared with an independent calculation
in NumPy, SciPy or scikit-learn. These are the 30 checks from the
December 2026 audit, kept as permanent tests so that a future change can
never silently alter a calculation.

Data: synthetic NIR-like spectra (water, fat and protein bands with
scatter, offset, baseline tilt and noise), 40 samples x 3 replicates.
"""

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.signal import savgol_filter
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import foodomicspy as f


# -----------------------------------------------------------------------------
# Synthetic data
# -----------------------------------------------------------------------------
WL = np.linspace(1100, 2500, 351)  # nm


def _band(centre, width):
    return np.exp(-0.5 * ((WL - centre) / width) ** 2)


PURE = np.vstack([
    _band(1450, 60) + 0.5 * _band(1940, 50),   # water
    _band(1730, 40) + 0.6 * _band(2310, 35),   # fat
    _band(2180, 45) + 0.4 * _band(2055, 40),   # protein
])


def make_samples(n_groups, reps, seed):
    r = np.random.default_rng(seed)
    conc = r.uniform([10, 2, 5], [60, 30, 25], size=(n_groups, 3))
    rows, ys, groups = [], [], []
    for g in range(n_groups):
        for _ in range(reps):
            a = 1 + r.normal(0, 0.08)        # multiplicative scatter
            b = r.normal(0, 0.05)            # additive offset
            slope = r.normal(0, 2e-5)        # baseline tilt
            spec = a * (conc[g] / 50) @ PURE + b + slope * (WL - 1800)
            spec += r.normal(0, 0.003, WL.size)
            rows.append(spec)
            ys.append(conc[g, 1])            # predict "fat"
            groups.append(f"S{g:03d}")
    idx = [f"S{g:03d}_{k}" for g in range(n_groups) for k in range(reps)]
    X = pd.DataFrame(np.array(rows), index=idx, columns=WL)
    y = pd.Series(ys, index=idx, name="fat")
    return X, y, np.array(groups)


@pytest.fixture(scope="module")
def data():
    return make_samples(40, 3, 1)


@pytest.fixture(scope="module")
def pls(data):
    X, y, groups = data
    Xp = f.preprocessing.snv(X)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = f.chemometrics.perform_pls(
            Xp, y, max_components=10, cv=5, groups=groups
        )
    nc = res["n_components"]
    cvp = cross_val_predict(
        PLSRegression(nc, scale=False), Xp.to_numpy(), y.to_numpy(),
        cv=GroupKFold(n_splits=5), groups=groups,
    ).ravel()
    return Xp, res, cvp


# -----------------------------------------------------------------------------
# 1. scale()  (7 checks)
# -----------------------------------------------------------------------------
@pytest.mark.parametrize("method", ["center", "auto", "pareto", "range"])
def test_scale_matches_numpy(data, method):
    X = data[0]
    Xa = X.to_numpy()
    mu, sd = Xa.mean(0), Xa.std(0, ddof=1)
    expected = {
        "center": Xa - mu,
        "auto": (Xa - mu) / sd,
        "pareto": (Xa - mu) / np.sqrt(sd),
        "range": (Xa - mu) / (Xa.max(0) - Xa.min(0)),
    }[method]
    out = f.preprocessing.scale(X, method).to_numpy()
    np.testing.assert_allclose(out, expected, atol=1e-10)


def test_scale_auto_matches_sklearn_after_ddof_correction(data):
    # FoodomicsPy uses the sample SD (ddof=1); sklearn uses ddof=0.
    X = data[0]
    n = len(X)
    sk = StandardScaler().fit_transform(X.to_numpy())
    out = f.preprocessing.scale(X, "auto").to_numpy() * np.sqrt(n / (n - 1))
    np.testing.assert_allclose(out, sk, atol=1e-10)


def test_scale_none_returns_unchanged_copy(data):
    X = data[0]
    out = f.preprocessing.scale(X, "none")
    assert out.equals(X) and out is not X


def test_scale_auto_rejects_zero_variance_column(data):
    with pytest.raises(ValueError):
        f.preprocessing.scale(data[0].assign(flat=1.0), "auto")


# -----------------------------------------------------------------------------
# 2. snv()  (1 check)
# -----------------------------------------------------------------------------
def test_snv_matches_numpy(data):
    Xa = data[0].to_numpy()
    ref = (Xa - Xa.mean(1, keepdims=True)) / Xa.std(1, ddof=1, keepdims=True)
    np.testing.assert_allclose(
        f.preprocessing.snv(data[0]).to_numpy(), ref, atol=1e-10
    )


# -----------------------------------------------------------------------------
# 3. savgol()  (3 checks)
# -----------------------------------------------------------------------------
@pytest.mark.parametrize("window, order, deriv", [(15, 2, 0), (11, 2, 1), (21, 3, 2)])
def test_savgol_matches_scipy(data, window, order, deriv):
    X = data[0]
    ref = savgol_filter(X.to_numpy(), window, order, deriv=deriv, axis=1)
    out = f.preprocessing.savgol(X, window, order, deriv).to_numpy()
    np.testing.assert_allclose(out, ref, atol=1e-12)


# -----------------------------------------------------------------------------
# 4. msc()  (2 checks)
# -----------------------------------------------------------------------------
def test_msc_mean_reference_matches_least_squares(data):
    Xa = data[0].to_numpy()
    refspec = Xa.mean(0)
    A = np.column_stack([np.ones_like(refspec), refspec])
    ref = np.empty_like(Xa)
    for i, s in enumerate(Xa):
        b0, b1 = np.linalg.lstsq(A, s, rcond=None)[0]
        ref[i] = (s - b0) / b1
    np.testing.assert_allclose(
        f.preprocessing.msc(data[0]).to_numpy(), ref, atol=1e-9
    )


def test_msc_with_supplied_calibration_reference(data):
    X = data[0]
    Xa = X.to_numpy()
    ext = Xa[:10].mean(0)
    out = f.preprocessing.msc(X.iloc[10:], reference=ext).to_numpy()
    ref = np.array([
        (s - np.polyfit(ext, s, 1)[1]) / np.polyfit(ext, s, 1)[0]
        for s in Xa[10:]
    ])
    np.testing.assert_allclose(out, ref, atol=1e-9)


# -----------------------------------------------------------------------------
# 5. minmax()  (1 check)
# -----------------------------------------------------------------------------
def test_minmax_matches_sklearn_per_spectrum(data):
    Xa = data[0].to_numpy()
    ref = MinMaxScaler().fit_transform(Xa.T).T
    np.testing.assert_allclose(
        np.asarray(f.normalization.minmax(data[0])), ref, atol=1e-12
    )


# -----------------------------------------------------------------------------
# 6. perform_pls() vs scikit-learn  (12 checks)
# -----------------------------------------------------------------------------
def test_pls_cv_predictions_match_sklearn(pls):
    _, res, cvp = pls
    np.testing.assert_allclose(res["y_cv_predicted"], cvp, atol=1e-8)


def test_rmsecv_matches_sklearn(data, pls):
    _, res, cvp = pls
    assert res["rmsecv"] == pytest.approx(
        np.sqrt(mean_squared_error(data[1], cvp)), abs=1e-8
    )


def test_r2cv_matches_sklearn(data, pls):
    _, res, cvp = pls
    assert res["r2cv"] == pytest.approx(r2_score(data[1], cvp), abs=1e-10)


def test_maecv_matches_sklearn(data, pls):
    _, res, cvp = pls
    assert res["maecv"] == pytest.approx(
        mean_absolute_error(data[1], cvp), abs=1e-10
    )


def test_q2cv_equals_r2cv(pls):
    res = pls[1]
    assert res["q2cv"] == pytest.approx(res["r2cv"], abs=1e-12)


def test_rpd_is_sd_over_rmsecv(data, pls):
    _, res, cvp = pls
    rmsecv = np.sqrt(mean_squared_error(data[1], cvp))
    assert res["rpd_cv"] == pytest.approx(
        data[1].std(ddof=1) / rmsecv, abs=1e-10
    )


def test_bias_is_mean_measured_minus_predicted(data, pls):
    _, res, cvp = pls
    assert res["bias_cv"] == pytest.approx(
        np.mean(data[1].to_numpy() - cvp), abs=1e-10
    )


def test_final_model_matches_sklearn_fit_on_all_samples(data, pls):
    Xp, res, _ = pls
    m = PLSRegression(res["n_components"], scale=False).fit(
        Xp.to_numpy(), data[1].to_numpy()
    )
    np.testing.assert_allclose(
        res["y_calibration_predicted"],
        m.predict(Xp.to_numpy()).ravel(),
        atol=1e-8,
    )


def test_rmsec_matches_sklearn(data, pls):
    Xp, res, _ = pls
    m = PLSRegression(res["n_components"], scale=False).fit(
        Xp.to_numpy(), data[1].to_numpy()
    )
    rmsec = np.sqrt(mean_squared_error(data[1], m.predict(Xp.to_numpy()).ravel()))
    assert res["rmsec"] == pytest.approx(rmsec, abs=1e-8)


def test_selected_components_minimise_rmsecv(pls):
    res = pls[1]
    cr = res["component_results"]
    assert int(cr.loc[cr.rmsecv.idxmin(), "n_components"]) == res["n_components"]


def test_within_tolerance_picks_smallest_model_within_5_percent(data, pls):
    Xp, res, _ = pls
    _, y, groups = data
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res_tol = f.chemometrics.perform_pls(
            Xp, y, max_components=10, cv=5, groups=groups,
            selection_rule="within_tolerance", tolerance=0.05,
        )
    cr = res["component_results"]
    expected = int(cr.loc[cr.rmsecv <= cr.rmsecv.min() * 1.05, "n_components"].min())
    assert res_tol["n_components"] == expected


def test_groupkfold_never_splits_a_sample_group(data, pls):
    groups = data[2]
    res = pls[1]
    for train, validation in res["cv_splits"]:
        assert not set(groups[train]) & set(groups[validation])


# -----------------------------------------------------------------------------
# 7. VIP, coefficients and input checks  (4 checks)
# -----------------------------------------------------------------------------
def test_vip_matches_independent_implementation(pls):
    res = pls[1]
    vip = f.chemometrics.calculate_vip(res)
    mdl = res["model"]
    T, W, Q = mdl.x_scores_, mdl.x_weights_, mdl.y_loadings_
    ss = (T ** 2).sum(0) * (Q ** 2).sum(0)
    ref = np.sqrt(W.shape[0] * ((W / np.linalg.norm(W, axis=0)) ** 2 @ ss) / ss.sum())
    np.testing.assert_allclose(vip.to_numpy(), ref, atol=1e-10)


def test_vip_squares_average_to_one(pls):
    vip = f.chemometrics.calculate_vip(pls[1])
    assert (vip ** 2).mean() == pytest.approx(1.0, abs=1e-10)


def test_coefficients_equal_model_coef(pls):
    res = pls[1]
    np.testing.assert_allclose(
        res["coefficients"].to_numpy(),
        np.asarray(res["model"].coef_).ravel(),
        atol=1e-12,
    )


def test_perform_pls_rejects_nan_in_x(data, pls):
    Xbad = pls[0].copy()
    Xbad.iloc[0, 0] = np.nan
    with pytest.raises(ValueError):
        f.chemometrics.perform_pls(Xbad, data[1])
