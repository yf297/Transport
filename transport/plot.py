"""Panels of samples on maps, sized for print."""

import cartopy.feature
import matplotlib.axes
import matplotlib.cm
import matplotlib.colors
import numpy as np
from matplotlib.ticker import MaxNLocator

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
# The color and width of the lines of a deformation grid.
GRID_COLOR = "#e2e8f0"
_GRID_WIDTH = 0.45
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
    _panel(ax, scalar.points, scalar.points.time_label(time), extent)
    XY, values = _frame(scalar, time)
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
    _panel(ax, velocity.points, velocity.points.time_label(time), extent)
    XY, UV = _frame(velocity, time)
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


def draw_grid(ax, points, label, extent, coordinates, origin, spacing):
    """Draw two coordinates on a map as the grid of their level sets, under `label`.

    `coordinates (n_y, n_x, 2)` are the coordinates at the points of the first frame of
    `points`, a grid of n_y rows of n_x points with x varying fastest. A line is drawn
    wherever a coordinate is a whole number of `spacing` from its `origin`, at every such
    level it reaches in the region. So the lines cover the whole region, and show the
    coordinates as a square grid deformed within the plane. `origin` holds one value for
    each coordinate. `extent` is the region of the map, as `map_extent` returns it. Return
    the two sets of lines.
    """
    _panel(ax, points, label, extent)
    first = points.frames(0)
    n_x = first.grid[2]
    x = first.XY[:n_x, 0].numpy()
    y = first.XY[::n_x, 1].numpy()
    drawn = []
    for which in range(2):
        values = coordinates[:, :, which].numpy()
        # The levels the coordinate reaches in the region, in steps from its origin.
        lowest = np.ceil((values.min() - origin[which]) / spacing)
        highest = np.floor((values.max() - origin[which]) / spacing)
        levels = origin[which] + spacing * np.arange(lowest, highest + 1)
        # Called on the plain Matplotlib axes, so that Cartopy does not transform the lines.
        lines = matplotlib.axes.Axes.contour(
            ax,
            x,
            y,
            values,
            levels=levels,
            colors=GRID_COLOR,
            linewidths=_GRID_WIDTH,
            zorder=3,
        )
        drawn.append(lines)
    return drawn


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


def _panel(ax, points, label, extent):
    """Set the region and labels of a panel, write `label` above it, and draw the map.

    The map is drawn when the points have a projection.
    """
    left, right, bottom, top = extent
    ax.set(xlim=(left, right), ylim=(bottom, top), aspect="equal")
    ax.set_facecolor(_MAP["sea"])
    # The map and the scalar are saved as one image, which a viewer opens quickly. The
    # arrows, above this, stay sharp at any zoom.
    ax.set_rasterization_zorder(2)
    ax.text(0, _TITLE_HEIGHT, label, transform=ax.transAxes)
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

    # The labels measure distance from the lower-left corner.
    ax.set(xlabel="x (km)", ylabel="y (km)")
    for axis, start, stop in ((ax.xaxis, left, right), (ax.yaxis, bottom, top)):
        span = stop - start
        offsets = MaxNLocator(nbins=5).tick_values(0, span)
        offsets = offsets[(offsets >= 0) & (offsets <= span)]
        # Cartopy hides the axes by default.
        axis.set_visible(True)
        axis.set_ticks(start + offsets)
        axis.set_ticklabels([f"{offset / KM:g}" for offset in offsets])


def _frame(sample, time):
    """Return the positions `(n, 2)` and the values of the sample at `time`."""
    inside = sample.points.T == time
    return sample.points.XY[inside].numpy(), sample.values[inside].numpy()
