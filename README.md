# Transport

Estimate the wind from a scalar it carries, such as water vapor in HRRR forecasts.

The scalar Z(t, x) is modeled as a Gaussian process whose covariance is a Matérn kernel
applied after a learned **flow**. The flow takes each point (t, x) to a label a, which the
air parcel found at x at time t keeps as it moves, and the kernel is taken at (t, a). Two
points on the same parcel have the same label, and are therefore strongly correlated
however far the parcel has moved. A second network, the **warp**, deforms the labels in
the same way at every time before the kernel is taken, which changes the covariance but
not the wind. Both networks are trained by maximizing the likelihood of the scalar. The
wind is read off as the **velocity** of the flow, the velocity at which a parcel must
move for its label to stay the same. The HRRR wind is used only to check the estimate.

## Layout

| Folder | Contents |
| --- | --- |
| `transport` | The package, with the subfolders `loaders`, `model` and `baselines`. |
| `examples/hrrr` | The HRRR example of the paper: `settings.py`, three scripts that fit, three that write tables and figures, and `shared.py`. |
| `results` | What the examples save. Not in git. |
| `paper` | The paper, a clone of its Overleaf project with its own git history. Not in this repository's git. |

## The HRRR example and the paper

```
python examples/hrrr/fit_transport.py       # fit the transport model and save the fit
python examples/hrrr/fit_optical_flow.py    # fit optical flow and save the fit
python examples/hrrr/fit_drift.py           # fit the drift model and save the fit
python examples/hrrr/cases.py               # the figure and the table of the cases, with no fit
python examples/hrrr/transport_results.py   # the table of the fits and the figure of the estimate
python examples/hrrr/comparison.py          # the figure of the comparison with optical flow
python examples/hrrr/comparison.py --drift  # the same, with the drift model
```

`settings.py` holds the cases and every setting, and is the only file to edit between
runs. Every image of a case is a forecast of one HRRR run, the one that started `LEAD`
hours before the first image. The three fit scripts each fit one method to every case and save the fit in
`results/hrrr`, with the settings it was made with. They write nothing into the paper.
Only the transport model and the drift model need a GPU.

The other three scripts fit nothing and write into `paper/generated/hrrr`. `cases.py`
needs only the settings. `transport_results.py` and `comparison.py` read the saved fits,
and stop when one is missing or was made with other settings than those in `settings.py`,
so every table and figure is of the same cases, seed and settings. `comparison.py`
compares the methods on the points where all of them have an estimate, and reads the
drift model only with `--drift`. `shared.py` holds what the scripts share.

The prose of the section is written by hand in `paper/sections/hrrr.tex`. To see the PDF,
commit and push `paper` to Overleaf.

Inside `paper`, `main.tex` is the document, `sections` holds the files written by hand,
`generated` the files written by the scripts, and `style` the journal's class files.

## Reading order

The package is in `transport`.

| File | Contents |
| --- | --- |
| `samples.py` | `Points` (rows of t, x, y) and the values measured there: `ScalarSample`, `VelocitySample`. |
| `scaling.py` | `Scaling`, the conversion from the data's units to the model's units. |
| `model/neural.py` | `NeuralFlow`: the flow, a chain of `ResidualBlock`s that are each invertible in position, and its velocity, by differentiating it. `NeuralWarp`: the warp, a deformation of the labels that is the same at every time. |
| `model/gp.py` | `TransportGP`, the Gaussian process over the warped output of the flow, and `TransportKernel`, its Matérn kernel in time and warped label. The lengthscale of space stays fixed, and that of time is trained. |
| `model/fit.py` | `fit_scalar`, which fits the flow, the warp, the variance, the lengthscale of time and the noise to a scalar. |
| `baselines/drift.py`, `baselines/optical_flow.py` | The baselines: one constant velocity per small window, and TV-L1 optical flow. |
| `loaders/hrrr.py`, `loaders/goes.py` | Loaders that download data and return samples. |
| `plot.py` | `draw_scalar`, `draw_scalar_bands` and `draw_velocity`, which draw one panel of a figure at one time, `draw_velocity_over`, which draws arrows over a scalar, and the key of the arrows. |
| `units.py` | `KM`, `HOUR` and unit labels. |

## Units

Samples are stored in the units of the data: meters and seconds for HRRR. The flow works
in model units, where time runs from 0 to 1 and the longer side of the region from -1 to
1. `Scaling` converts between the two. Anything that takes or returns a sample uses data
units, and tensors named `TXY`, `T`, `XY` and `UV` inside the model are in model units.
`Z` there is the scalar minus its mean, divided by its starting standard deviation.
