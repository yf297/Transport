#!/bin/bash
# Fit optical flow to the cases and draw the comparison of the methods, from the saved fits.
#
#     examples/weather/comparison.sh [hrrr|goes]
#
# The data set is the argument, HRRR without one. The transport fit must be saved already,
# by transport.sh. The settings are in settings.py.
set -e
cd "$(dirname "$0")/../.."
export DATA="${1:-hrrr}"
python examples/weather/fit_optical_flow.py
python examples/weather/comparison.py
