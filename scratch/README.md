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

## warp

The warp as it was until 2026-12-31: residual blocks shrunk until their Lipschitz constant
is below 1, like the blocks of the flow. Replaced by affine couplings and twists.

- `residual_warp.py` holds `NeuralWarp` and `WarpBlock` as they were in
  `transport/model/neural.py`. The shrinking helpers they call are in `flow/`.

To bring it back, put the two classes back in `transport/model/neural.py` in place of the
present `NeuralWarp`, `WarpBlock`, `Coupling` and `Twist`, with the shrinking
helpers from `flow/residual_flow.py`.

## flow

The blocks of the flow until 2026-12-31: residual blocks x + t g(t, x), shrunk until the
Lipschitz constant of g is below 1. Replaced by affine couplings and twists with time.

- `residual_flow.py` holds `ResidualBlock` and the shrinking helpers `_shrink_factor`,
  `_spectral_norm` and `_start_directions` with their constants, as they were in
  `transport/model/neural.py`.

To bring it back, put them in `transport/model/neural.py` in place of `FlowBlock`,
`FlowCoupling` and `FlowTwist`, and have `NeuralFlow` build `ResidualBlock(hidden, depth)`.

## rough component

A second, rough process in the covariance, tried on 2026-12-31 and taken out the same
day: the scalar was s(a) (f + r(a) g + noise), with g a Matérn of smoothness 1/2 on the
unwarped labels, with its own lengthscales of space and time, and r(a) a network like the
scale. It lives in commit `8f2ae03`, across `transport/model/gp.py`,
`transport/model/fit.py` and the weather example, and is not kept as a file here.
