"""Panels of samples on maps, sized for print."""

import cartopy.feature
import matplotlib.axes
import matplotlib.cm
import matplotlib.colors
import matplotlib.patheffects
import numpy as np
from matplotlib.ticker import MaxNLocator

from .units import KM

# The size of one panel with its labels, in inches.
PANEL_WIDTH = 2.1
PANEL_HEIGHT = 1.9
# The font sizes in points. A figure is made inside `matplotlib.rc_context(STYLE)`.
STYLE = {
    # The dots per inch of an image inside a saved figure, such as a scalar in bands.
    "figure.dpi": 300,
    "font.size": 7.5,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
}
# Every panel draws over the same pale map. Its borders are slate, and thick enough to
# show over a scalar.
_MAP = {
    "sea": "#d3dce6",
    "land": "#eef1f4",
    "border": "#33475b",
    "coast_width": 0.6,
    "state_width": 0.4,
}
# The arrows of a reference velocity are crimson.
ARROW_COLOR = "#8f0f45"
# The width of an arrow's shaft, as a fraction of the panel's width.
_ARROW_WIDTH = 0.0051
# An arrow's length is proportional to its speed. In every panel, an arrow at this speed,
# in the units of the velocity, is this fraction of the panel's width long.
_ARROW_SPEED = 20.0
_ARROW_LENGTH = 0.12
# A velocity panel draws arrows at this many of its points, picked at random.
_N_ARROWS = 200
# The arrows are spread out: no two are closer than this fraction of the spacing that as
# many arrows would have on an even lattice over the panel. At 0 the pick is plain random.
# Much above 0.7 there is no room for all the arrows, and a panel draws fewer.
_ARROW_SPACING = 0.7
# The arrows of a reference velocity over a scalar are the same crimson, which shows on
# every color of the scalar's scale and is far from the slate of the borders. A white
# outline, this many points wide, sets the arrows off where they cross a border and over
# the dark end of the scale. Arrows over a scalar are thicker, so that both they and the
# scalar stay in view.
OVER_COLOR = ARROW_COLOR
_OVER_OUTLINE_COLOR = "#ffffff"
_OVER_OUTLINE_WIDTH = 0.4
_OVER_WIDTH = 0.0062
_N_ARROWS_OVER = 200
# A title starts this far above its panel, as a fraction of the panel's height.
_TITLE_HEIGHT = 1.03
# Scalar panels draw an image from pale lemon, through green, to a deep blue. The scale
# covers a wide range of lightness, in even steps, so that fine detail shows. Its dark end
# is still lighter than the arrows.
_SCALAR_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "scalar",
    ["#ffffe3", "#cdebc4", "#84cfbd", "#4aa6c6", "#2b7bb0"],
)
# A scalar in bands has about this many, between round values. With many bands, a rough
# scalar has ragged edges and a smooth one clean curves, and small features keep a band.
_N_BANDS = 20
# Wider regions drop their state lines, which would crowd the arrows.
_STATES_MAX_SIDE = 2500 * KM


def map_extent(sample):
    """Return the (left, right, bottom, top) that covers the sample's points."""
    XY = sample.points.XY.numpy()
    left, bottom = XY.min(axis=0)
    right, top = XY.max(axis=0)
    return left, right, bottom, top


def color_scale(scalar):
    """Return the color scale of a scalar, over all but the most extreme 1% of its values."""
    values = scalar.values.numpy()
    low, high = np.percentile(values[np.isfinite(values)], (0.5, 99.5))
    norm = matplotlib.colors.Normalize(low, high)
    return matplotlib.cm.ScalarMappable(norm=norm, cmap=_SCALAR_CMAP)


def band_scale(scalar):
    """Return the color scale of a scalar in bands, each of one color.

    There are about `_N_BANDS` bands, between round values, over all but the most extreme
    1% of the scalar's values. The values beyond them have the colors of the two ends.
    """
    values = scalar.values.numpy()
    low, high = np.percentile(values[np.isfinite(values)], (0.5, 99.5))
    levels = MaxNLocator(nbins=_N_BANDS).tick_values(low, high)
    norm = matplotlib.colors.BoundaryNorm(levels, _SCALAR_CMAP.N, extend="both")
    return matplotlib.cm.ScalarMappable(norm=norm, cmap=_SCALAR_CMAP)


def draw_scalar(ax, scalar, time, extent, scale):
    """Draw a gridded scalar at `time` as an image on a map, under the time, and return it.

    `extent` is the region of the map, as `map_extent` returns it, and `scale` the color
    scale, as `color_scale` returns it.
    """
    _panel(ax, scalar.points, time, extent)
    x, y, image = _image(scalar, time)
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


def draw_scalar_bands(ax, scalar, time, extent, scale):
    """Draw a gridded scalar at `time` in bands on a map, under the time, and return them.

    A band is one flat color, so the scalar reads as a map of levels and not as a
    photograph. `extent` is the region of the map, as `map_extent` returns it, and `scale`
    the color scale, as `band_scale` returns it.
    """
    _panel(ax, scalar.points, time, extent)
    # A saved figure keeps everything under the borders as one image. The outlines of the
    # bands of a fine grid would make a very large file.
    ax.set_rasterization_zorder(1.25)
    x, y, image = _image(scalar, time)
    # Called on the plain Matplotlib axes, so that Cartopy does not transform the bands.
    return matplotlib.axes.Axes.contourf(
        ax,
        x,
        y,
        image,
        levels=scale.norm.boundaries,
        cmap=scale.cmap,
        norm=scale.norm,
        extend="both",
        zorder=1,
    )


def draw_velocity(ax, velocity, time, extent, color):
    """Draw a velocity at `time` as arrows on a map, under the time, and return them.

    The arrows are at `_N_ARROWS` of the points, picked at random but spread out. The pick
    depends only on the points, so two velocities at the same points get their arrows at
    the same places. An arrow's length is proportional to its speed, and a speed has the same
    length in every panel. `extent` is the region of the map, as `map_extent` returns it.
    """
    _panel(ax, velocity.points, time, extent)
    return _arrows(ax, velocity, time, _N_ARROWS, color, _ARROW_WIDTH)


def draw_velocity_over(ax, velocity, time, color):
    """Draw a velocity at `time` as arrows over the scalar of a panel, and return them.

    The panel must already hold a scalar, drawn by `draw_scalar` at the same time. The
    arrows have a white outline and are at `_N_ARROWS_OVER` of the points, picked at random
    but spread out. A speed has the length it has in every other panel.
    """
    arrows = _arrows(ax, velocity, time, _N_ARROWS_OVER, color, _OVER_WIDTH)
    # The outline is a stroke around each arrow, drawn under its color.
    outline = matplotlib.patheffects.withStroke(
        linewidth=_OVER_OUTLINE_WIDTH,
        foreground=_OVER_OUTLINE_COLOR,
    )
    arrows.set_path_effects([outline])
    return arrows


def _arrows(ax, velocity, time, count, color, width):
    """Draw arrows of a velocity at `time`, at `count` of its points, and return them.

    `width` is the width of a shaft, as a fraction of the panel's width.
    """
    XY, UV = _frame(velocity, time)
    rows = _spread(ax, XY, count)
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
        width=width,
        # Head sizes are in shaft widths.
        headwidth=3.6,
        headlength=4.2,
        headaxislength=3.8,
        # An arrow shorter than this many heads shrinks as a whole, so that it keeps a
        # shaft as long as its head and a slow wind is not drawn as a head alone.
        minshaft=2.2,
        zorder=3,
    )


def _spread(ax, XY, count):
    """Return the rows of up to `count` of the points `XY`, picked at random but spread out.

    The points are taken in a random order, and a point is kept when it is no closer than
    a least distance to every point kept before it. The least distance is `_ARROW_SPACING`
    of the spacing that `count` points would have on an even lattice over the panel.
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
    """Draw the map of a panel, and the time above its left."""
    _map(ax, points.proj, extent)
    ax.text(0, _TITLE_HEIGHT, points.time_label(time), transform=ax.transAxes)


def _map(ax, proj, extent):
    """Set the region and labels of a panel, and draw the map when there is a projection."""
    left, right, bottom, top = extent
    ax.set(xlim=(left, right), ylim=(bottom, top), aspect="equal")
    ax.set_facecolor(_MAP["sea"])
    if proj is None:
        ax.set(xlabel="x", ylabel="y")
        ax.locator_params(nbins=5)
        return

    ax.set(xlabel="x (km)", ylabel="y (km)")
    land = cartopy.feature.LAND.with_scale("50m")
    ax.add_feature(land, facecolor=_MAP["land"], zorder=0.5)
    # Natural Earth counts lakes as land, so they are filled like the sea.
    lakes = cartopy.feature.LAKES.with_scale("50m")
    ax.add_feature(lakes, facecolor=_MAP["sea"], zorder=0.6)
    coastline = cartopy.feature.COASTLINE.with_scale("50m")
    for shore in (coastline, lakes):
        ax.add_feature(
            shore,
            facecolor="none",
            edgecolor=_MAP["border"],
            linewidth=_MAP["coast_width"],
            zorder=1.5,
        )
    if max(right - left, top - bottom) <= _STATES_MAX_SIDE:
        states = cartopy.feature.STATES.with_scale("50m")
        ax.add_feature(
            states,
            facecolor="none",
            edgecolor=_MAP["border"],
            linewidth=_MAP["state_width"],
            zorder=1.5,
        )

    # The labels measure distance from the lower-left corner.
    for axis, start, stop in ((ax.xaxis, left, right), (ax.yaxis, bottom, top)):
        span = stop - start
        offsets = MaxNLocator(nbins=5).tick_values(0, span)
        offsets = offsets[(offsets >= 0) & (offsets <= span)]
        # Cartopy hides the axes by default.
        axis.set_visible(True)
        axis.set_ticks(start + offsets)
        axis.set_ticklabels([f"{offset / KM:g}" for offset in offsets])


def _image(scalar, time):
    """Return x `(n_x,)`, y `(n_y,)` and the values `(n_y, n_x)` of a gridded scalar at `time`."""
    grid = scalar.points.grid
    XY, values = _frame(scalar, time)
    n_y = grid[1]
    n_x = grid[2]
    # A frame is n_y rows of n_x points, with x varying fastest.
    x = XY[:n_x, 0]
    y = XY[::n_x, 1]
    image = values.reshape(n_y, n_x)
    return x, y, image


def _frame(sample, time):
    """Return the positions `(n, 2)` and the values of the sample at `time`."""
    inside = sample.points.T == time
    return sample.points.XY[inside].numpy(), sample.values[inside].numpy()
