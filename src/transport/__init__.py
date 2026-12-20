"""Learn a velocity or its flow from a scalar that it carries or from velocity data."""

from . import goes, hrrr, plot
from .drift import Drift
from .fit import fit_scalar, fit_velocity
from .gp import TransportGP
from .motion import Flow, Velocity
from .neighbors import Neighbors
from .neural import NeuralFlow, NeuralVelocity
from .optical_flow import OpticalFlow
from .samples import Points, ScalarSample, VelocitySample
from .scaling import Scaling
from .units import HOUR, KM
