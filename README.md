# Transport

Estimate the wind from a scalar it carries, such as water vapor in HRRR forecasts.

The scalar Z(t, x) is modeled as a Gaussian process whose covariance is a Matérn kernel
applied after a learned **flow**. The flow takes each point (t, x) to (t, a), where a is
the position at time zero of the air parcel found at x at time t. Two points on the same
parcel are therefore strongly correlated however far it has moved. The flow is a neural
network trained by maximizing the likelihood of the scalar, and the wind is read off as
the **velocity** of that flow. An optional second network, the **warp**, deforms the
positions at time zero before the Matérn is applied, so the scalar can vary on finer scales in some
places than in others. The HRRR wind is used only to check the estimate.

`hrrr_example.ipynb` runs the whole thing on one HRRR case and compares it with two
baselines, the drift model and optical flow.

## Reading order

All code is in `src/transport`.

| File | Contents |
| --- | --- |
| `samples.py` | `Points` (rows of t, x, y) and the values measured there: `ScalarSample`, `VelocitySample`. |
| `scaling.py` | `Scaling`, the conversion from the data's units to the model's units. |
| `motion.py` | `Flow`, and `Velocity`, the velocity of a flow found by differentiating it (`flow.velocity`). |
| `neural.py` | The networks: `NeuralFlow` (invertible residual blocks) and `NeuralWarp` (the same without time). |
| `gp.py` | `TransportGP`, the Gaussian process over the flow's output after the warp, and its kernel. |
| `fit.py` | `fit_scalar`, which fits the GP, its flow and its warp to a scalar. |
| `drift.py`, `optical_flow.py` | The baselines: one constant velocity per small window, and TV-L1 optical flow. |
| `hrrr.py`, `goes.py` | Loaders that download data and return samples. |
| `plot.py` | `samples` (panels at chosen times) and `video` (an animation). |
| `units.py` | `KM`, `HOUR` and unit labels. |

## Units

Samples are stored in the units of the data: meters and seconds for HRRR. The networks
work in model units, where time runs from 0 to 1 and the longer side of the region from
-1 to 1. `Scaling` converts between the two. Anything that takes or returns a sample uses
data units, and tensors named `TXY`, `UV` and `Z` inside the models are in model units.
