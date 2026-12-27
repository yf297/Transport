"""Plots of samples on maps, sized for print."""

import cartopy.feature
import matplotlib
import matplotlib.animation
import matplotlib.axes
import matplotlib.cm
import matplotlib.colors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from .samples import VelocitySample
from .units import KM

# The size of one panel with its labels, in inches.
_PANEL_WIDTH = 2.1
_PANEL_HEIGHT = 1.9
# The font sizes in points. They are set inside the plotting functions only.
_STYLE = {
    "font.size": 7.5,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
}
# Every panel draws over the same slate map.
_MAP = {
    "sea": "#3f5172",
    "land": "#2f3b52",
    "border": "#7486a8",
    "coast_width": 0.55,
    "state_width": 0.35,
}
# Velocity panels draw bright cyan arrows.
_ARROW_COLOR = "#22d3ee"
# The width of an arrow's shaft, as a fraction of the panel's width.
_ARROW_WIDTH = 0.0051
# A title starts this far above its panel, as a fraction of the panel's height.
_TITLE_HEIGHT = 1.03
# About this many arrows fit across the longer side of a panel.
_ARROWS_ACROSS = 11
# Scalar panels draw an image, from black through purple and orange to a pale yellow.
_SCALAR_CMAP = "magma"
# Wider regions drop their state lines, which would crowd the arrows.
_STATES_MAX_SIDE = 2500 * KM
# A video shows each time for this long.
_FRAME_MILLISECONDS = 700
# In a notebook, an animation shows as a player with play, pause and a slider.
matplotlib.rcParams["animation.html"] = "jshtml"


def samples(*shown, times=(0, -1), titles=None):
    """Plot samples at the chosen times, one row per sample and one column per time.

    A scalar must be on a regular grid and is an image, and scalars with the same units
    share one color scale and one color bar. Velocities are arrows whose length is the
    square root of the speed, on one scale for all the panels. `times` is one frame number
    of the first sample or several, where 0 is the first time and -1 the last, and every
    sample must have those times. `titles` names the samples.
    """
    extent = _extent(shown)
    if isinstance(times, int):
        times = (times,)
    chosen = shown[0].points.T.unique()[list(times)].tolist()
    # A time chosen twice is drawn once.
    chosen = list(dict.fromkeys(chosen))
    with matplotlib.rc_context(_STYLE):
        scales = _scales(shown)
        high_speed = _high_speed(shown, 95)
        fig, axes = _panels(shown, len(chosen), extent, scales)
        for column, time in enumerate(chosen):
            _draw_time(axes[:, column], shown, time, titles, extent, scales, high_speed)
        plt.close(fig)
    return fig


def video(*shown, titles=None):
    """Animate samples through every time of the first one, one row per sample.

    The result shows as a player in a notebook, and `save("name.gif")` writes a file.
    `titles` is as in `samples`.
    """
    extent = _extent(shown)
    with matplotlib.rc_context(_STYLE):
        scales = _scales(shown)
        high_speed = _high_speed(shown, 95)
        fig, axes = _panels(shown, 1, extent, scales)
        frames = []
        for time in shown[0].points.T.unique().tolist():
            frame = _draw_time(axes[:, 0], shown, time, titles, extent, scales, high_speed)
            frames.append(frame)
        animation = matplotlib.animation.ArtistAnimation(
            fig,
            frames,
            interval=_FRAME_MILLISECONDS,
        )
        plt.close(fig)
    return animation


def _scales(shown):
    """Return the color scale of each sample, or None for a velocity.

    Scalars with the same units share one scale, over all but the most extreme 1% of
    their values. Samples that share a scale get the same object.
    """
    values_by_units = {}
    for sample in shown:
        if not isinstance(sample, VelocitySample):
            values = sample.values.numpy()
            values_by_units.setdefault(sample.units, []).append(values[np.isfinite(values)])
    scale_by_units = {}
    for units, values in values_by_units.items():
        finite = np.concatenate(values)
        norm = matplotlib.colors.Normalize(0, 1)
        if finite.size:
            low, high = np.percentile(finite, (0.5, 99.5))
            norm = matplotlib.colors.Normalize(low, high)
        scale_by_units[units] = matplotlib.cm.ScalarMappable(norm=norm, cmap=_SCALAR_CMAP)

    scales = []
    for sample in shown:
        if isinstance(sample, VelocitySample):
            scales.append(None)
        else:
            scales.append(scale_by_units[sample.units])
    return scales


def _panels(shown, n_times, extent, scales):
    """Return a figure of empty maps with their color bars, and its axes (samples, times)."""
    fig, axes = plt.subplots(
        len(shown),
        n_times,
        figsize=(_PANEL_WIDTH * n_times, _PANEL_HEIGHT * len(shown)),
        squeeze=False,
        # This layout makes room for the labels and lines up the maps beside color bars.
        layout="constrained",
        subplot_kw={"projection": shown[0].points.proj},
    )
    for row, sample in enumerate(shown):
        for ax in axes[row]:
            _map(ax, sample.points.proj, extent)

    # Samples that share a color scale share one color bar, next to all their panels.
    for first, scale in enumerate(scales):
        if scale is None or scale in scales[:first]:
            continue
        sharing = []
        for row, other in enumerate(scales):
            if other is scale:
                sharing.append(row)
        colorbar = fig.colorbar(
            scale,
            ax=axes[sharing],
            shrink=0.8,
            # The pointed ends mark that values beyond the range take the end colors.
            extend="both",
            # Left to Matplotlib, the number of ticks follows the font size when drawing,
            # so the layout would change once the figure is shown outside this style.
            ticks=MaxNLocator(nbins=4),
        )
        if shown[first].units is not None:
            colorbar.set_label(shown[first].units)
    return fig, axes


def _draw_time(axes, shown, time, titles, extent, scales, high_speed):
    """Draw every sample at `time`, each on its own one of `axes`, and return what was drawn."""
    drawn = []
    for row, sample in enumerate(shown):
        ax = axes[row]
        title = sample.points.time_label(time)
        if titles is not None:
            title = f"{titles[row]}, {title}"
        text = ax.text(0, _TITLE_HEIGHT, title, transform=ax.transAxes)
        drawn.append(text)
        if isinstance(sample, VelocitySample):
            XY, UV = _frame(sample, time)
            rows = _arrow_rows(XY, sample.points.grid, extent)
            arrows = _draw_arrows(ax, XY[rows], UV[rows], extent, high_speed, _ARROW_COLOR)
            drawn.append(arrows)
        else:
            drawn.append(_draw_scalar(ax, sample, time, scales[row]))
    return drawn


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


def _extent(shown):
    """Return the (left, right, bottom, top) that covers every sample."""
    lowers = []
    uppers = []
    for sample in shown:
        XY = sample.points.XY.numpy()
        lowers.append(XY.min(axis=0))
        uppers.append(XY.max(axis=0))
    left, bottom = np.min(lowers, axis=0)
    right, top = np.max(uppers, axis=0)
    return left, right, bottom, top


def _frame(sample, time):
    """Return the positions `(n, 2)` and the values of the sample at `time`."""
    inside = sample.points.T == time
    return sample.points.XY[inside].numpy(), sample.values[inside].numpy()


def _draw_scalar(ax, scalar, time, scale):
    """Draw a gridded scalar sample at `time` as an image and return it."""
    grid = scalar.points.grid
    XY, values = _frame(scalar, time)
    n_y = grid[1]
    n_x = grid[2]
    # A frame is n_y rows of n_x points, with x varying fastest.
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


def _high_speed(shown, percent):
    """Return a speed that `percent` of every velocity sample stays under.

    A few fast points then do not set the scale, and all velocity samples share it.
    """
    high_speed = 0.0
    for sample in shown:
        if not isinstance(sample, VelocitySample):
            continue
        speeds = sample.speed().values.numpy()
        finite = speeds[np.isfinite(speeds)]
        if finite.size:
            high_speed = max(high_speed, np.percentile(finite, percent))
    if high_speed == 0:
        return 1.0
    return high_speed


def _arrow_spacing(extent):
    """Return the distance between the arrows of a grid."""
    left, right, bottom, top = extent
    return max(right - left, top - bottom) / _ARROWS_ACROSS


def _arrow_rows(XY, grid, extent):
    """Return the rows of a frame that get arrows, about `_arrow_spacing` apart on a grid."""
    if grid is None:
        return np.arange(len(XY))
    # Neighboring rows are neighbors along x.
    stride = max(1, round(_arrow_spacing(extent) / abs(XY[1, 0] - XY[0, 0])))
    rows = np.arange(stride // 2, grid[1], stride)
    columns = np.arange(stride // 2, grid[2], stride)
    return (rows[:, None] * grid[2] + columns[None, :]).reshape(-1)


def _draw_arrows(ax, XY, UV, extent, high_speed, color):
    """Draw the arrows `UV (n, 2)` centered on `XY (n, 2)` and return them.

    An arrow's length is the square root of its speed, and an arrow at `high_speed` is a
    little longer than the arrows' spacing.
    """
    # Matplotlib leaves out the arrows that are not finite.
    root_speed = np.sqrt(np.hypot(UV[:, 0], UV[:, 1]))[:, None]
    UV = np.divide(UV, root_speed, out=np.zeros_like(UV), where=root_speed != 0)
    # Called on the plain Matplotlib axes, so that Cartopy does not transform the arrows.
    return matplotlib.axes.Axes.quiver(
        ax,
        XY[:, 0],
        XY[:, 1],
        UV[:, 0],
        UV[:, 1],
        color=color,
        angles="xy",
        scale_units="xy",
        scale=np.sqrt(high_speed) / (1.1 * _arrow_spacing(extent)),
        pivot="mid",
        # Matplotlib would otherwise replace the shortest arrows with dots.
        minlength=0,
        width=_ARROW_WIDTH,
        # Head sizes are in shaft widths.
        headwidth=5,
        headlength=6,
        headaxislength=5,
        zorder=3,
    )
