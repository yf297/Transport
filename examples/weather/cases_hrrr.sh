#!/bin/bash
# Draw and tabulate the HRRR cases, and save them for the other scripts.
set -e
cd "$(dirname "$0")/../.."
export DATA=hrrr
python examples/weather/cases.py
