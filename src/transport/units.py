"""Unit constants and unit labels. Lengths are stored in meters and times in seconds."""

from metpy.units import units

KM = 1000.0
HOUR = 3600.0


def readable_units(text):
    """Return file units such as "m s**-1" in short form, or None if there are none."""
    if text is None:
        return None
    short = f"{units.Unit(text):~P}"
    # Dimensionless units, written "1" in many files, have nothing to show.
    if short == "":
        return None
    return short
