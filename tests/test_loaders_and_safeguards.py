"""
Tests for data loading, NMR alignment, plotting and the safeguards that
stop samples from being silently overwritten, dropped or misaligned.

All files are synthetic and written to a temporary folder.
"""

import warnings

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

import foodomicspy as f  # noqa: E402


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
T = np.linspace(0.0002, 0.2, 200)
SIGNAL = 100 * np.exp(-T / 0.05)


def write_lf(path, t, re_, im_):
    lines = ['<?xml version="1.0"?>', "<Data>", '<Column Name="Seconds">']
    lines += [f"<Value>{v}</Value>" for v in t]
    lines += ["</Column>", '<Column Name="Real">'] + [f"<Value>{v}</Value>" for v in re_]
    lines += ["</Column>", '<Column Name="Imaginary">'] + [f"<Value>{v}</Value>" for v in im_]
    lines += ["</Column>", "</Data>"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def write_benchtop(folder, ppm, values, sep=",", decimal="."):
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"ppm": ppm, "int": values}).to_csv(
        folder / "spectrum_processed.csv", sep=sep, decimal=decimal, index=False
    )


# -----------------------------------------------------------------------------
# LF-NMR loader
# -----------------------------------------------------------------------------
def test_lf_nmr_magnitude_and_time_axis(tmp_path):
    phase = 0.6
    write_lf(tmp_path / "A" / "s1.xml", T, SIGNAL * np.cos(phase), SIGNAL * np.sin(phase))
    write_lf(tmp_path / "A" / "s2.xml", T, 0.5 * SIGNAL, 0 * SIGNAL)
    df = f.io.load_lf_nmr(tmp_path)
    np.testing.assert_allclose(df.loc["s1"].to_numpy(), SIGNAL)
    np.testing.assert_allclose(df.columns.to_numpy(dtype=float), T * 1000)


def test_lf_nmr_same_file_name_in_two_folders_is_an_error(tmp_path):
    # Defect from the audit: the second file silently overwrote the first.
    write_lf(tmp_path / "A" / "s1.xml", T, SIGNAL, 0 * SIGNAL)
    write_lf(tmp_path / "B" / "s1.xml", T, 7 * SIGNAL, 0 * SIGNAL)
    with pytest.raises(ValueError, match="Duplicate"):
        f.io.load_lf_nmr(tmp_path)


def test_lf_nmr_different_time_axes_is_an_error(tmp_path):
    # Defect from the audit: accepted silently, axis of the last file used.
    write_lf(tmp_path / "a.xml", T, SIGNAL, 0 * SIGNAL)
    write_lf(tmp_path / "b.xml", 2 * T, SIGNAL, 0 * SIGNAL)
    with pytest.raises(ValueError, match="different time axis"):
        f.io.load_lf_nmr(tmp_path)


def test_lf_nmr_unreadable_file_gives_warning(tmp_path):
    write_lf(tmp_path / "a.xml", T, SIGNAL, 0 * SIGNAL)
    write_lf(tmp_path / "broken.xml", T, SIGNAL[:-5], 0 * SIGNAL)  # wrong length
    with pytest.warns(UserWarning, match="NOT loaded"):
        df = f.io.load_lf_nmr(tmp_path)
    assert list(df.index) == ["a"]


# -----------------------------------------------------------------------------
# Benchtop NMR loader
# -----------------------------------------------------------------------------
PPM = np.linspace(10, -1, 1100)
PEAK = np.exp(-0.5 * ((PPM - 1.3) / 0.02) ** 2)


def test_benchtop_reads_three_csv_formats(tmp_path):
    write_benchtop(tmp_path / "S1", PPM, PEAK, sep=";", decimal=",")
    write_benchtop(tmp_path / "S2", PPM, PEAK, sep=",")
    write_benchtop(tmp_path / "S3", PPM, PEAK, sep="\t")
    df = f.io.read_benchtop(tmp_path, verbose=False)
    assert df.shape == (3, 1100)
    np.testing.assert_allclose(df.to_numpy(), np.tile(PEAK, (3, 1)))


def test_benchtop_shifted_axis_is_interpolated(tmp_path):
    write_benchtop(tmp_path / "S1", PPM, PEAK)
    write_benchtop(tmp_path / "S2", PPM + 0.0037, PEAK)
    df = f.io.read_benchtop(tmp_path, verbose=False)
    assert df.shape == (2, 1100)


def test_benchtop_strict_axis_skips_with_warning(tmp_path):
    write_benchtop(tmp_path / "S1", PPM, PEAK)
    write_benchtop(tmp_path / "S2", PPM + 0.0037, PEAK)
    with pytest.warns(UserWarning, match="NOT loaded"):
        df = f.io.read_benchtop(tmp_path, strict_axis=True, verbose=False)
    assert list(df.index) == ["S1"]


def test_benchtop_duplicate_ids_kept_with_warning(tmp_path):
    write_benchtop(tmp_path / "run1" / "S1", PPM, PEAK)
    write_benchtop(tmp_path / "run2" / "S1", PPM, 2 * PEAK)
    with pytest.warns(UserWarning, match="more than once"):
        df = f.io.read_benchtop(tmp_path, verbose=False)
    assert len(df) == 2


# -----------------------------------------------------------------------------
# Bruker loader
# -----------------------------------------------------------------------------
def _write_bruker(dataset):
    ng = pytest.importorskip("nmrglue")
    N, BF1, SW_HZ, SR_HZ = 16384, 600.13, 7200.0, -30.0
    SF = BF1 + SR_HZ * 1e-6
    SFO1 = BF1 + 4.7 * BF1 * 1e-6
    OFFSET = (SFO1 / SF - 1) * 1e6 + SW_HZ / 2 / SF
    true_ppm = OFFSET - np.arange(N) * SW_HZ / SF / N
    udic = {"ndim": 1, 0: {"sw": SW_HZ, "complex": False, "obs": BF1,
                           "car": 4.7 * BF1, "size": N, "label": "1H",
                           "encoding": "direct", "time": False, "freq": True}}
    dic = ng.bruker.create_dic(udic)
    hdr = ["##TITLE= Parameter file", "##JCAMPDX= 5.0"]
    dic["acqus"].update({"SW_h": SW_HZ, "SW": SW_HZ / BF1, "SFO1": SFO1,
                         "BF1": BF1, "O1": 4.7 * BF1, "TD": N, "NUC1": "1H",
                         "AQ_mod": 3, "BYTORDA": 0, "DTYPA": 0,
                         "_coreheader": hdr})
    dic["acqus"].setdefault("_comments", [])
    dic["procs"] = {"SI": N, "BYTORDP": 0, "DTYPP": 0, "NC_proc": 0, "SF": SF,
                    "SR": SR_HZ, "SW_p": SW_HZ, "OFFSET": OFFSET, "FT_mod": 6,
                    "AXNUC": "1H", "_comments": [], "_coreheader": hdr}
    data = (1e6 * np.exp(-0.5 * (true_ppm / 0.003) ** 2)).astype("int32")
    (dataset / "pdata" / "1").mkdir(parents=True)
    ng.bruker.write_pdata(str(dataset / "pdata" / "1"), dic, data,
                          write_procs=True, overwrite=True)
    ng.bruker.write_jcamp(dic["acqus"], str(dataset / "acqus"), overwrite=True)
    return true_ppm


def test_bruker_ppm_axis_follows_topspin_calibration(tmp_path):
    true_ppm = _write_bruker(tmp_path / "sample_1" / "10")
    df = f.io.read_bruker(tmp_path, verbose=False)
    axis = df.columns.to_numpy(dtype=float)
    assert df.shape == (1, 16384)
    assert abs(axis[np.argmax(df.to_numpy()[0])]) < 0.001
    assert np.abs(axis - true_ppm).max() < 1e-4


def test_bruker_duplicate_folder_names_is_an_error(tmp_path):
    # With id_from="foldername" both datasets are called "10".
    _write_bruker(tmp_path / "sample_1" / "10")
    _write_bruker(tmp_path / "sample_2" / "10")
    assert len(f.io.read_bruker(tmp_path, verbose=False)) == 2
    with pytest.raises(ValueError, match="Duplicate"):
        f.io.read_bruker(tmp_path, verbose=False, id_from="foldername")


# -----------------------------------------------------------------------------
# NMR reference-peak alignment
# -----------------------------------------------------------------------------
AX = np.round(np.linspace(1, -1, 2001), 6)


def _shifted_spectra(shifts=(0, 3, -7, 12)):
    rows = []
    for s in shifts:
        pk = np.argmin(np.abs(AX)) + s
        v = np.zeros_like(AX)
        v[pk] = 1.0
        v[pk + 200] = 0.4
        rows.append(v)
    return pd.DataFrame(rows, columns=AX)


def test_alignment_moves_reference_peak_to_target():
    al = f.nmr.align_reference_peak(_shifted_spectra(), window=(-0.05, 0.05))
    peaks = al.columns.to_numpy(dtype=float)[al.to_numpy().argmax(1)]
    np.testing.assert_allclose(peaks, 0.0)


def test_alignment_moves_other_signals_with_reference():
    al = f.nmr.align_reference_peak(_shifted_spectra(), window=(-0.05, 0.05))
    second = [al.columns[np.argsort(r)[-2]] for r in al.to_numpy()]
    assert len(set(np.round(second, 6))) == 1


def test_alignment_ignores_nan_in_window():
    # Defect from the audit: a NaN in the window made argmax pick the NaN.
    df = _shifted_spectra()
    df.iloc[1, np.argmin(np.abs(AX - 0.03))] = np.nan
    al = f.nmr.align_reference_peak(df, window=(-0.05, 0.05))
    pk = al.columns.to_numpy(dtype=float)[np.nanargmax(al.to_numpy()[1])]
    assert abs(pk) < 1e-9


def test_alignment_all_nan_window_is_an_error():
    df = _shifted_spectra()
    mask = (AX >= -0.05) & (AX <= 0.05)
    df.iloc[2, np.where(mask)[0]] = np.nan
    with pytest.raises(ValueError, match="only NaN"):
        f.nmr.align_reference_peak(df, window=(-0.05, 0.05))


# -----------------------------------------------------------------------------
# Utilities and HDF5
# -----------------------------------------------------------------------------
def test_align_data_metadata_and_compare_ids():
    df = pd.DataFrame(np.arange(12).reshape(3, 4), index=["b", "a", "c"],
                      columns=[4000.0, 3000.0, 2000.0, 1000.0])
    meta = pd.DataFrame({"g": [1, 2, 3]}, index=["a", "b", "d"])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        d1, m1 = f.utils.align_data_metadata(df, meta)
    assert list(d1.index) == ["b", "a"] and list(m1.index) == ["b", "a"]
    assert len(w) == 2
    assert list(f.utils.crop_spectra(df, (1500, 3500)).columns) == [3000.0, 2000.0]
    assert f.utils.compare_sample_ids(df, meta) == {
        "only_in_df1": ["c"], "only_in_df2": ["d"]
    }


def test_hdf_round_trip(tmp_path):
    df = pd.DataFrame(np.random.default_rng(0).normal(size=(3, 5)),
                      index=["S1", "S2", "S3"],
                      columns=np.linspace(10, -1, 5))
    path = tmp_path / "x.h5"
    f.io.save_hdf(df, path, key="nmr")
    assert f.io.read_hdf(path, key="nmr").equals(df)
    assert f.io.list_hdf_keys(path) == ["nmr"]


# -----------------------------------------------------------------------------
# PLS sample-order safeguard
# -----------------------------------------------------------------------------
def _pls_data():
    rng = np.random.default_rng(3)
    idx = [f"S{i:02d}" for i in range(30)]
    X = pd.DataFrame(rng.normal(size=(30, 20)), index=idx)
    y = pd.Series(X.iloc[:, 0] * 2 + rng.normal(0, 0.1, 30), index=idx)
    return X, y


def test_pls_rejects_y_in_different_order():
    X, y = _pls_data()
    with pytest.raises(ValueError, match="same order"):
        f.chemometrics.perform_pls(X, y.iloc[::-1], max_components=3)


def test_pls_rejects_groups_in_different_order():
    X, y = _pls_data()
    groups = pd.Series(np.repeat(np.arange(10), 3), index=X.index).iloc[::-1]
    with pytest.raises(ValueError, match="same order"):
        f.chemometrics.perform_pls(X, y, max_components=3, groups=groups)


def test_pls_warns_when_y_has_no_sample_ids():
    X, y = _pls_data()
    with pytest.warns(UserWarning, match="paired by position"):
        f.chemometrics.perform_pls(X, y.reset_index(drop=True), max_components=3)


def test_pls_accepts_matching_order_and_plain_arrays():
    X, y = _pls_data()
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        f.chemometrics.perform_pls(X, y, max_components=3)
        f.chemometrics.perform_pls(X, y.to_numpy(), max_components=3)


# -----------------------------------------------------------------------------
# Plots
# -----------------------------------------------------------------------------
@pytest.fixture(scope="module")
def plot_inputs():
    rng = np.random.default_rng(1)
    wl = np.linspace(1100, 2500, 200)
    idx = [f"S{i:02d}_{k}" for i in range(10) for k in range(3)]
    X = pd.DataFrame(rng.normal(size=(30, 200)).cumsum(1), index=idx, columns=wl)
    y = pd.Series(X.iloc[:, 50] * 2 + rng.normal(size=30), index=idx, name="fat")
    meta = pd.DataFrame({"type": ["A", "B", "C"] * 10}, index=idx)
    groups = X.index.str.rsplit("_", n=1).str[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = f.chemometrics.perform_pls(X, y, max_components=6, cv=5, groups=groups)
    nmr = pd.DataFrame(np.tile(PEAK, (3, 1)), index=["S1", "S2", "S3"], columns=PPM)
    return X, y, meta, res, nmr


PLOTS = {
    "plot_nmr_interactive": lambda X, y, m, r, n: f.plotting.plot_nmr_interactive(n, renderer=None),
    "plot_ftir_interactive": lambda X, y, m, r, n: f.plotting.plot_ftir_interactive(X, metadata=m, color_by="type", renderer=None),
    "plot_nir_interactive": lambda X, y, m, r, n: f.plotting.plot_nir_interactive(X, metadata=m, color_by="type", renderer=None),
    "plot_y_distribution": lambda X, y, m, r, n: f.plotting.plot_y_distribution(y),
    "plot_correlation_bubbles": lambda X, y, m, r, n: f.plotting.plot_correlation_bubbles(X.iloc[:, :8]),
    "plot_pls": lambda X, y, m, r, n: f.plotting.plot_pls(r),
    "plot_pls_components": lambda X, y, m, r, n: f.plotting.plot_pls_components(r),
    "plot_pls_predictions": lambda X, y, m, r, n: f.plotting.plot_pls_predictions(r, metadata=m, color_by="type"),
    "plot_pls_residuals": lambda X, y, m, r, n: f.plotting.plot_pls_residuals(r),
    "plot_pls_coefficients": lambda X, y, m, r, n: f.plotting.plot_pls_coefficients(r),
    "plot_pls_scores": lambda X, y, m, r, n: f.plotting.plot_pls_scores(r, metadata=m, color_by="type"),
    "plot_pls_vip": lambda X, y, m, r, n: f.plotting.plot_pls_vip(r),
}


@pytest.mark.parametrize("name", list(PLOTS))
def test_plot_runs(plot_inputs, name, capsys):
    import matplotlib.pyplot as plt
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        PLOTS[name](*plot_inputs)
    plt.close("all")


def test_nmr_plot_colours_by_sample_id_not_row_order(plot_inputs):
    # Defect from the audit: metadata was matched by row position.
    nmr = plot_inputs[4]
    meta = pd.DataFrame({"type": ["x1", "x2", "x3"]}, index=["S1", "S2", "S3"]).iloc[::-1]
    fig = f.plotting.plot_nmr_interactive(nmr, metadata=meta, color_by="type", renderer=None)
    assert fig.data[0].name == "x1"


def test_nmr_plot_duplicate_ids_require_matching_order(plot_inputs):
    nmr = plot_inputs[4].copy()
    nmr.index = ["S1", "S1", "S2"]
    good = pd.DataFrame({"type": ["a", "a", "b"]}, index=nmr.index)
    f.plotting.plot_nmr_interactive(nmr, metadata=good, color_by="type", renderer=None)
    bad = good.iloc[::-1]
    with pytest.raises(ValueError, match="same order"):
        f.plotting.plot_nmr_interactive(nmr, metadata=bad, color_by="type", renderer=None)


def test_save_figure_html(plot_inputs, tmp_path):
    fig = f.plotting.plot_ftir_interactive(plot_inputs[0], renderer=None)
    assert f.plotting.save_figure(fig, tmp_path / "fig.html").exists()


def test_save_figure_png(plot_inputs, tmp_path):
    # Needs kaleido and Chrome; skipped (not failed) on computers without Chrome.
    fig = f.plotting.plot_ftir_interactive(plot_inputs[0], renderer=None)
    try:
        path = f.plotting.save_figure(fig, tmp_path / "fig.png")
    except RuntimeError as error:
        pytest.skip(f"static image export not available here: {error}")
    assert path.exists() and path.stat().st_size > 0
