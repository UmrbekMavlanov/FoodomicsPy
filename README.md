

**FoodomicsPy** is an open-source Python package for foodomics data analysis.

## Installation (recommended)

Create a separate environment outside Dropbox and install the package
from this folder in editable mode, so code changes take effect at once:

```bash
conda create -n foodomicspy python=3.12 pip
conda activate foodomicspy
pip install -e ".[dev]"
```

Saving figures as PNG/SVG/PDF also needs a Chrome or Chromium browser
(run `plotly_get_chrome` once if none is installed). HTML always works.

## Checking that everything works

```bash
python -m pytest
```

The tests compare the preprocessing and PLS results with NumPy, SciPy and
scikit-learn, and check that loaders never silently overwrite, drop or
misalign samples.

## Important: column-wise scaling and new samples

`f.preprocessing.scale()` (and the older `mean_center()` / `autoscale()`)
uses the mean and standard deviation of the samples it is given.

- Do not apply it to new samples you want to predict.
- Do not apply it before cross-validation.

Use `perform_pls(X, y, groups=groups, scale=True)` instead, and predict
new samples with `result["model"].predict(X_new)`. Row-wise methods
(`snv`, `savgol`, `msc` with a calibration reference) are safe for new
samples. Always pass `groups` when you have replicate measurements.

