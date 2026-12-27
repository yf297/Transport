"""Settings of the GOES example: the cases and their images.

This is the only file to edit between runs. `run.py` reads it, and the numbers and the
figure of the paper's GOES section follow. The cases, the hours and the side are those of
the HRRR example.
"""

# Side of each square region, in km of the satellite's projection.
SIDE = 420
# Band of the imagery. Band 8 is the upper-level water vapor band.
BAND = 8
# Hour of the first image of every case, in UTC.
START_HOUR = 8
# Hours after the first image.
HOURS = 4
# Minutes between the images kept: a multiple of 5, the minutes between CONUS images.
MINUTES = 60
# Keep every FACTOR-th pixel of the 2 km imagery.
FACTOR = 8

# One region and day per case: `center` is (longitude, latitude) and `date` the day.
CASES = [
    {"place": "South Carolina", "center": (-82, 35), "date": "2024-09-18"},
    {"place": "South Carolina", "center": (-82, 35), "date": "2024-09-19"},
    {"place": "South Carolina", "center": (-82, 35), "date": "2024-09-20"},
    {"place": "South Carolina", "center": (-82, 35), "date": "2024-09-21"},
]
# Positions in CASES of the cases drawn in the figure of the cases.
FIGURE_CASES = [0, 3]
