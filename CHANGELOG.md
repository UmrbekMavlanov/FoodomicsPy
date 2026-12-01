# Changelog

## 0.1.1 — 2026-12-01 (stabilization)

No new scientific methods. Calculations are unchanged; they are now
checked against NumPy, SciPy and scikit-learn by automated tests.

### Added
- Previously uncommitted work from August–October 2026: `calculate_vip`,
  `scale`, `snv`, `savgol`, `msc`, `plot_pls_vip`, `plot_nir_interactive`.
- 30 reference tests comparing preprocessing, PLS, cross-validation,
  metrics and VIP with NumPy, SciPy and scikit-learn
  (`tests/test_reference_core.py`).
- Tests for loaders, NMR alignment, plots and sample safeguards
  (`tests/test_loaders_and_safeguards.py`). 79 tests in total.
- `CHANGELOG.md`, `.gitattributes`.

### Fixed
- `io.load_lf_nmr`: files with the same name in different subfolders
  silently overwrote each other; now an error.
- `io.load_lf_nmr`: files with different time axes were accepted using
  the last file's axis; now an error.
- `nmr.align_reference_peak`: a NaN inside the reference window caused a
  wrong shift; NaN values are now ignored.
- `plotting.plot_nmr_interactive`: metadata was matched by row order
  instead of sample ID.
- `plotting.save_figure`: PNG/SVG/PDF export failed because `kaleido` was
  missing; now a dependency, with a clear message if Chrome is missing.
- Missing dependency `tables` (needed for HDF5 save/load).
- Three tests that used the old names `mean_center` / `autoscale`.

### Safeguards
- Loaders warn about every file they skip, even with `verbose=False`.
- `io.read_bruker`: duplicate sample IDs are an error.
- `io.read_benchtop`: duplicate sample IDs are kept, with a warning.
- `chemometrics.perform_pls`: error if a pandas `y` or `groups` lists the
  samples in a different order from `X`; warning if they have no matching
  sample IDs.

### Changed
- `mean_center()` and `autoscale()` kept as aliases of
  `scale(method="center")` and `scale(method="auto")`.
- `scale()` documentation and README explain that column-wise scaling
  must not be applied to new samples or before cross-validation; the PLS
  example now uses `perform_pls(..., scale=True)`.
- `environment.yml` replaced by a portable version; local paths removed
  from the example.
- Line endings converted to LF; `.gitignore` repaired; generated files
  (`__pycache__`, `.DS_Store`, `egg-info`) no longer tracked.
