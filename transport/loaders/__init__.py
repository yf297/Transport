"""Loaders that download data and return samples."""

import cartopy.crs as ccrs

# Longitude and latitude, which every loader converts to its data's projection.
PLATE_CARREE = ccrs.PlateCarree()
