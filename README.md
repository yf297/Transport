# Transport

Estimate the wind from a scalar it carries, such as water vapor in HRRR forecasts.

The scalar Z(t, x) is modeled as a Gaussian process whose covariance is a Matérn kernel
applied after a learned **flow**. The flow takes each point (t, x) to (t, a), where a is
the position at time zero of the air parcel found at x at time t. Two points on the same
parcel are therefore strongly correlated however far it has moved. The flow is a neural
network trained by maximizing the likelihood of the scalar, and the wind is read off as
the **velocity** of that flow. The HRRR wind is used only to check the estimate.

## Layout

| Folder | Contents |
| --- | --- |
| `transport` | The package, with the subfolders `loaders`, `model` and `baselines`. |
| `tests` | Its tests. |
| `examples/hrrr` | The HRRR example of the paper: `settings.py`, `run.py`, `compare.py` and `write.py`. |
| `examples/goes` | The GOES example: `settings.py` and `run.py`, which fits the cases and draws them for the paper. |
| `results` | What the examples save. Not in git. |
| `paper` | The paper, a clone of its Overleaf project with its own git history. Not in this repository's git. |

## The HRRR example and the paper

```
python examples/hrrr/run.py                  # fit the transport model and write the fits into the paper
python examples/hrrr/run.py --look           # no fit: only the figure and the table of the cases
python examples/hrrr/compare.py              # fit the other methods and write the comparison
python examples/hrrr/compare.py --no-drift   # the same, without the drift model
python examples/hrrr/write.py                # write the paper again from the saved results
```

`settings.py` holds the cases and every setting, and is the only file to edit between
runs. There are two steps. `run.py` fits the transport model to each case and saves the
results and the estimated winds in `results/hrrr`. `compare.py` then reads those
estimates, fits optical flow and the drift model, and saves the comparison. It must run
with the cases and the grid of the saved fit, and with `--no-drift` it leaves out the
drift model. After each step, `write.py` writes what changes with it into
`paper/generated/hrrr`: a LaTeX command for each number (`numbers.tex` for the fit and
`comparison_numbers.tex` for the comparison), the tables of results and the figures. After
a new fit, the comparison in the paper stays as it was until `compare.py` has run.

The prose of the section is written by hand in `paper/sections/hrrr.tex` and uses those
commands, so it follows the latest run. To see the PDF, commit and push `paper` to Overleaf.

Inside `paper`, `main.tex` is the document, `sections` holds the files written by hand,
`generated` the files written by the scripts, and `style` the journal's class files.

## Reading order

The package is in `transport`.

| File | Contents |
| --- | --- |
| `samples.py` | `Points` (rows of t, x, y) and the values measured there: `ScalarSample`, `VelocitySample`. |
| `scaling.py` | `Scaling`, the conversion from the data's units to the model's units. |
| `model/neural.py` | `NeuralFlow`: the flow, a network of invertible residual blocks, and its velocity, by differentiating it. |
| `model/gp.py` | `TransportGP`, the Gaussian process over the flow's output, whose lengthscale changes from place to place. |
| `model/fit.py` | `fit_scalar`, which fits the GP and its flow to a scalar. |
| `baselines/drift.py`, `baselines/optical_flow.py` | The baselines: one constant velocity per small window, and TV-L1 optical flow. |
| `loaders/hrrr.py`, `loaders/goes.py` | Loaders that download data and return samples. |
| `plot.py` | `draw_scalar` and `draw_velocity`, which draw one panel of a figure at one time, `draw_velocity_over`, which draws arrows over a scalar, and the key of the arrows. |
| `units.py` | `KM`, `HOUR` and unit labels. |

## Units

Samples are stored in the units of the data: meters and seconds for HRRR. The networks
work in model units, where time runs from 0 to 1 and the longer side of the region from
-1 to 1. `Scaling` converts between the two. Anything that takes or returns a sample uses
data units, and tensors named `TXY`, `UV` and `Z` inside the models are in model units.
