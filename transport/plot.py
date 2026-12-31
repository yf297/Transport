"""Panels of samples on maps, sized for print."""

import cartopy.crs as ccrs
import cartopy.feature
import matplotlib.axes
import matplotlib.cm
import matplotlib.colors
import numpy as np
from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter
from matplotlib.ticker import MaxNLocator

from .loaders.g5nr import PLATE_CARREE, Equirectangular
from .units import KM

# The size of one panel with its labels, in inches.
PANEL_WIDTH = 2.1
PANEL_HEIGHT = 1.9
# A figure is made inside `matplotlib.rc_context(STYLE)`. The font sizes are in points.
STYLE = {
    # The resolution of an image inside a saved figure.
    "figure.dpi": 300,
    "font.size": 7.5,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
}
# The colors and line widths of the map under every panel.
_MAP = {
    "sea": "#3f5172",
    "land": "#2f3b52",
    "border": "#7486a8",
    "coast_width": 0.55,
    "state_width": 0.35,
}
# The color of the arrows of a reference velocity.
ARROW_COLOR = "#22d3ee"
# The width of an arrow's shaft, as a fraction of the panel's width.
_ARROW_WIDTH = 0.0051
# An arrow at this speed is this fraction of the panel's width long.
_ARROW_SPEED = 20.0
_ARROW_LENGTH = 0.12
# The number of arrows in a velocity panel.
_N_ARROWS = 200
# The least distance between arrows, as a fraction of their spacing on an even lattice.
_ARROW_SPACING = 0.7
# The height of a panel's title, as a fraction of the panel's height.
_TITLE_HEIGHT = 1.03
_SCALAR_CMAP = matplotlib.colormaps["magma"]


def map_extent(sample):
    """Return the (left, right, bottom, top) that covers the sample's points."""
    XY = sample.points.XY.numpy()
    left, bottom = XY.min(axis=0)
    right, top = XY.max(axis=0)
    return left, right, bottom, top


def map_projection(points):
    """Return the projection the map of the points is drawn in.

    Points on a grid of longitudes and latitudes are drawn in the plate carrée, in degrees,
    and other points in their own projection. None when the points have no projection.
    """
    if isinstance(points.proj, Equirectangular):
        return PLATE_CARREE
    return points.proj


def color_scale(scalar):
    """Return the color scale of a scalar, over all but the most extreme 1% of its values."""
    values = scalar.values.numpy()
    low, high = np.nanpercentile(values, (0.5, 99.5))
    norm = matplotlib.colors.Normalize(low, high)
    return matplotlib.cm.ScalarMappable(norm=norm, cmap=_SCALAR_CMAP)


def draw_scalar(ax, scalar, time, extent, scale):
    """Draw a gridded scalar at `time` as an image on a map, under the time, and return it.

    `extent` is the region of the map, as `map_extent` returns it, and `scale` the color
    scale, as `color_scale` returns it.
    """
    _panel(ax, scalar.points, time, extent)
    XY, values = _frame(scalar, time)
    XY = _on_map(ax, scalar.points, XY)
    # A frame is n_y rows of n_x points, with x varying fastest.
    n_y = scalar.points.grid[1]
    n_x = scalar.points.grid[2]
    x = XY[:n_x, 0]
    y = XY[::n_x, 1]
    image = values.reshape(n_y, n_x)
    # Called on the plain Matplotlib axes, so that Cartopy does not transform the image.
    return matplotlib.axes.Axes.pcolormesh(
        ax,
        x,
        y,
        image,
        # Colors blend between the grid points, so a coarse grid does not look blocky.
        shading="gouraud",
        cmap=scale.cmap,
        norm=scale.norm,
        rasterized=True,
        zorder=1,
    )


def draw_velocity(ax, velocity, time, extent, color):
    """Draw a velocity at `time` as arrows on a map, under the time, and return them.

    The arrows are at `_N_ARROWS` of the points, the same ones for any velocity at those
    points. A speed has the same length in every panel. `extent` is the region of the map,
    as `map_extent` returns it.
    """
    _panel(ax, velocity.points, time, extent)
    XY, UV = _frame(velocity, time)
    XY = _on_map(ax, velocity.points, XY)
    rows = _spread(ax, XY, _N_ARROWS)
    # Called on the plain Matplotlib axes, so that Cartopy does not transform the arrows.
    # Matplotlib leaves out the arrows that are not finite.
    return matplotlib.axes.Axes.quiver(
        ax,
        XY[rows, 0],
        XY[rows, 1],
        UV[rows, 0],
        UV[rows, 1],
        color=color,
        angles="xy",
        scale_units="width",
        scale=_ARROW_SPEED / _ARROW_LENGTH,
        pivot="mid",
        # Matplotlib would otherwise replace the shortest arrows with dots.
        minlength=0,
        width=_ARROW_WIDTH,
        # Head sizes are in shaft widths.
        headwidth=3.6,
        headlength=4.2,
        headaxislength=3.8,
        # A slow wind keeps a shaft, and is not drawn as a head alone.
        minshaft=2.2,
        zorder=3,
    )


def _spread(ax, XY, count):
    """Return the rows of up to `count` of the points `XY`, picked at random but spread out.

    A point is kept when it is at least `_ARROW_SPACING` of the lattice spacing of `count`
    points from every point kept before it.
    """
    left, right = ax.get_xlim()
    bottom, top = ax.get_ylim()
    area = (right - left) * (top - bottom)
    least = _ARROW_SPACING * np.sqrt(area / count)
    generator = np.random.default_rng(0)
    kept = []
    for row in generator.permutation(len(XY)):
        distances = np.linalg.norm(XY[kept] - XY[row], axis=1)
        if np.all(distances >= least):
            kept.append(row)
        if len(kept) == count:
            break
    return kept


def draw_key(ax, arrows, units):
    """Draw the key of `arrows` above the right of their panel: one arrow and its speed."""
    label = f"{_ARROW_SPEED:g} {units}"
    return ax.quiverkey(
        arrows,
        0.6,
        _TITLE_HEIGHT + 0.035,
        _ARROW_SPEED,
        label,
        labelpos="E",
        coordinates="axes",
        # The key is black, whatever the color of the arrows.
        color="black",
    )


def _panel(ax, points, time, extent):
    """Set the region and labels of a panel, write the time above it, and draw the map.

    The map is drawn when the points have a projection, in the projection of `ax`, which
    `map_projection` gives.
    """
    left, right, bottom, top = extent
    corners = _on_map(ax, points, np.array([[left, bottom], [right, top]]))
    left, bottom = corners[0]
    right, top = corners[1]
    ax.set(xlim=(left, right), ylim=(bottom, top), aspect="equal")
    ax.set_facecolor(_MAP["sea"])
    # The map and the scalar are saved as one image, which a viewer opens quickly. The
    # arrows, above this, stay sharp at any zoom.
    ax.set_rasterization_zorder(2)
    ax.text(0, _TITLE_HEIGHT, points.time_label(time), transform=ax.transAxes)
    if points.proj is None:
        ax.set(xlabel="x", ylabel="y")
        ax.locator_params(nbins=5)
        return

    land = cartopy.feature.LAND.with_scale("50m")
    ax.add_feature(land, facecolor=_MAP["land"], zorder=0.5)
    coastline = cartopy.feature.COASTLINE.with_scale("50m")
    ax.add_feature(
        coastline,
        facecolor="none",
        edgecolor=_MAP["border"],
        linewidth=_MAP["coast_width"],
        zorder=1.5,
    )
    states = cartopy.feature.STATES.with_scale("50m")
    ax.add_feature(
        states,
        facecolor="none",
        edgecolor=_MAP["border"],
        linewidth=_MAP["state_width"],
        zorder=1.5,
    )

    # Cartopy hides the axes by default.
    ax.xaxis.set_visible(True)
    ax.yaxis.set_visible(True)
    if isinstance(ax.projection, ccrs.PlateCarree):
        ax.set(xlabel="longitude", ylabel="latitude")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.xaxis.set_major_formatter(LongitudeFormatter())
        ax.yaxis.set_major_formatter(LatitudeFormatter())
        return

    # The labels measure distance from the lower-left corner.
    ax.set(xlabel="x (km)", ylabel="y (km)")
    for axis, start, stop in ((ax.xaxis, left, right), (ax.yaxis, bottom, top)):
        span = stop - start
        offsets = MaxNLocator(nbins=5).tick_values(0, span)
        offsets = offsets[(offsets >= 0) & (offsets <= span)]
        axis.set_ticks(start + offsets)
        axis.set_ticklabels([f"{offset / KM:g}" for offset in offsets])


def _on_map(ax, points, XY):
    """Return the positions `XY (n, 2)` of `points` in the coordinates of the map of `ax`."""
    if points.proj is None or ax.projection == points.proj:
        return XY
    on_map = ax.projection.transform_points(points.proj, XY[:, 0], XY[:, 1])
    return on_map[:, :2]


def _frame(sample, time):
    """Return the positions `(n, 2)` and the values of the sample at `time`."""
    inside = sample.points.T == time
    return sample.points.XY[inside].numpy(), sample.values[inside].numpy()
