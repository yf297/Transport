#!/bin/bash
# Describe the cases, fit the transport model to them and write its table and figure.
#
#     examples/weather/transport.sh [hrrr|goes]
#
# The data set is the argument, HRRR without one. The settings are in settings.py.
set -e
cd "$(dirname "$0")/../.."
export DATA="${1:-hrrr}"
python examples/weather/cases.py
python examples/weather/fit_transport.py
python examples/weather/transport_results.py
