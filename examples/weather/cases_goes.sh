#!/bin/bash
# Draw and tabulate the GOES cases, and save them for the other scripts.
set -e
cd "$(dirname "$0")/../.."
export DATA=goes
python examples/weather/cases.py
