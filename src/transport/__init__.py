"""Learn the flow of a scalar, and so its velocity, from the scalar alone."""

from . import goes, hrrr, plot
from .drift import Drift
from .fit import fit_scalar
from .gp import TransportGP
from .motion import Flow, Velocity
from .neural import NeuralFlow, NeuralVelocity
from .optical_flow import OpticalFlow
from .samples import Points, ScalarSample, VelocitySample
from .scaling import Scaling
from .units import HOUR, KM
