#!/bin/bash
# Fit optical flow to the saved HRRR cases, and draw the comparison with the saved
# transport fit.
set -e
cd "$(dirname "$0")/../.."
export DATA=hrrr
python examples/weather/fit_optical_flow.py
python examples/weather/comparison.py
