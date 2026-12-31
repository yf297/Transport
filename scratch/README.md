# Scratch

Code set aside on 2026-12-30. Nothing here is imported by the `transport` package or run
by the HRRR example, and the files are kept as they were, so their imports no longer
resolve from this folder.

## drift

The drift model of Sahoo, Guinness and Reich, a baseline for the transport model.

- `drift.py` was `transport/baselines/drift.py`, exported as `transport.Drift`.
- `fit_drift.py` was `fit_drift.py` in the example's folder, `examples/hrrr/` at the time
  and `examples/weather/` now.
- `comparison.py` is the example's `comparison.py` as it was with the drift model: the
  `--drift` flag, `drift_methods`, and the drift lanes and legend of the figure.

To bring it back, move the two files to where they were, add
`from .baselines.drift import Drift` to `transport/__init__.py`, and put these back.

In the example's `settings.py`:

```python
# Every window is fit, and smoothed with every bandwidth.
DRIFT = {
    "windows_km": [144, 192],
    "stride_km": 24,
    "bandwidths_km": [24, 36, 48],
    "smoothness": 1.5,
    "max_steps": 100,
    "chunk": 256,
}
```

In the example's `shared.py`:

```python
def drift_settings():
    """Return the settings a fit of the drift model is made with."""
    chosen = data_settings()
    chosen["DRIFT"] = settings.DRIFT
    return chosen
```

## goes

- `goes.py` was `transport/loaders/goes.py`, imported as `transport.goes`.

To bring it back, move the file to where it was, change the import in
`transport/__init__.py` to `from .loaders import goes, hrrr`, and add `"goes2go"` to the
dependencies in `pyproject.toml`.
