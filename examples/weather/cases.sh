#!/bin/bash
# Describe the cases and draw them, without fitting anything.
#
#     examples/weather/cases.sh [hrrr|goes]
#
# The data set is the argument, HRRR without one. The settings are in settings.py.
set -e
cd "$(dirname "$0")/../.."
export DATA="${1:-hrrr}"
python examples/weather/cases.py
