"""The cases of the HRRR example, where and when. Nothing here is about the model.

    python examples/hrrr/cases.py

Run, this file loads each case from HRRR and writes the figure of the cases (cases.pdf) and
their table (cases_table.tex) to paper/generated/hrrr. The table is also printed, with the
place, the RMS wind and the maximum wind speed of each case, so that a day can be judged
before it is fit. Nothing is saved in results/, and this needs no GPU.

`fit_transport.py` loads the same cases with `load`, and writes neither the table nor the
figure. The scripts that come after the transport fit read the cases from the saved fit
instead, so they work on the cases that were fit, whatever this file holds by then.
"""

import transport
from helpers import draw
from helpers import shared

# Every region is WIDTH km wide and HEIGHT km high, along the grid's axes. HRRR has an image
# every hour, and a case has its first image and those of the HOURS hours after it. LEAD is
# the hours from the start of the HRRR run to the first image, and LEAD + HOURS is at most 18.
WIDTH = 900
HEIGHT = 900
HOURS = 4
LEAD = 3

# A case's `center` is (longitude, latitude), its `hour` is in UTC and its `level` in mb.
# A case may give its own `smoothness` of the kernel, in place of the one in fit_transport.py.
CASES = [
    # {"place": "Carolina", "center": (-84, 35), "date": "2024-09-18", "hour": 6, "level": 500},
    # {"place": "Carolina", "center": (-86, 35), "date": "2024-09-22", "hour": 6, "level": 400},
    {
        "place": "Carolina",
        "center": (-86, 35),
        "date": "2024-09-29",
        "hour": 6,
        "level": 850,
        "smoothness": 0.5,
    },
]


def load_case(case):
    """Load the dew point and the wind of one case, and print its size and how fast the wind is."""
    date = f"{case['date']} {case['hour']:02d}:00"
    scalar, wind = transport.hrrr.load(
        date=date,
        lead=LEAD,
        hours=HOURS,
        level=case["level"],
        center=case["center"],
        width=WIDTH,
        height=HEIGHT,
    )
    n_times, n_y, n_x = scalar.points.grid
    n_points = len(scalar.values)
    speed = wind.speed()
    rms = speed.rms()
    highest = speed.values.max().item()
    print(shared.case_key(case))
    print(f"  Data points: {n_points:,} ({n_times} times of {n_x} by {n_y})")
    print(f"  Wind RMS: {rms:.2f} {wind.units}")
    print(f"  Wind maximum: {highest:.2f} {wind.units}", flush=True)
    return scalar, wind


def load():
    """Load every case from HRRR, and return the (scalar, wind) of each by its key."""
    samples = {}
    for case in CASES:
        samples[shared.case_key(case)] = load_case(case)
    return samples


def show():
    """Load every case, and write the table and the figure of the cases."""
    samples = load()
    draw.write_cases(CASES, samples)


if __name__ == "__main__":
    show()
