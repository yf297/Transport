"""Learn the flow of a scalar, and so its velocity, from the scalar alone."""

from . import plot
from .baselines.drift import Drift
from .baselines.optical_flow import OpticalFlow
from .loaders import goes, hrrr
from .model.fit import fit_scalar
from .model.gp import TransportGP
from .model.neural import NeuralFlow, NeuralWarp
from .samples import Points, ScalarSample, VelocitySample
from .scaling import Scaling
from .units import HOUR, KM
