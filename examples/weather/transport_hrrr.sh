#!/bin/bash
# Fit the transport model to the saved HRRR cases, and write its table and figure.
set -e
cd "$(dirname "$0")/../.."
export DATA=hrrr
python examples/weather/fit_transport.py
python examples/weather/transport_results.py
