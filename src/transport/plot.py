"""Plots of samples on maps."""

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

# Every panel draws over the same dark map.
_MAP = {
    "sea": "#2b4a75",
    "land": "#14213d",
    "border": "#5d7099",
    "coast_width": 1.0,
    "state_width": 0.6,
}
# Velocity panels draw light arrows.
_ARROW_COLOR = "#f2f8ff"
# The width of an arrow's shaft, as a fraction of the panel's width.
_ARROW_WIDTH = 0.0032
# The reference arrow sits on the white page, so it is drawn dark.
_KEY_COLOR = "#14213d"
# Scalar panels draw an image, in colors that are all far from the map's blues.
_SCALAR_CMAP = "YlOrRd"
# About this many arrows fit across the longer side of a panel.
_ARROWS_ACROSS = 13
# Wider regions drop their state lines, which would crowd the arrows.
_STATES_MAX_SIDE = 2500 * KM
# A video shows each time for this long.
_FRAME_MILLISECONDS = 700
# In a notebook, an animation shows as a player with play, pause and a slider.
matplotlib.rcParams["animation.html"] = "jshtml"


def samples(*shown, times=(0, -1), titles=None, extent=None, across="times"):
    """Plot samples at the chosen times, one panel for each sample and time.

    `across` says what goes from left to right, "times" or "samples", and the other goes
    from top to bottom. A scalar must be on a regular grid and is an image. Velocities are
    arrows whose length is the square root of the speed. `times` is one frame number of the
    first sample or several, where 0 is the first time and -1 the last, and every sample
    must have those times. `extent` fixes the region (left, right, bottom, top), which
    otherwise covers every sample.
    """
    if across not in ("times", "samples"):
        raise ValueError(f'`across` must be "times" or "samples", not {across!r}.')
    if extent is None:
        extent = _extent(shown)
    if isinstance(times, int):
        times = (times,)
    chosen = shown[0].points.T.unique()[list(times)].tolist()
    # A time chosen twice is drawn once.
    chosen = list(dict.fromkeys(chosen))
    high_speed = _high_speed(shown)
    fig, axes = _panels(shown, len(chosen), extent, high_speed, across)
    for index, time in enumerate(chosen):
        _draw_time(axes[:, index], shown, time, titles, extent, high_speed)
    plt.close(fig)
    return fig


def video(*shown, titles=None, extent=None):
    """Animate samples through every time of the first one, one row per sample.

    The result shows as a player in a notebook, and `save("name.gif")` writes a file.
    `titles` and `extent` are as in `samples`.
    """
    if extent is None:
        extent = _extent(shown)
    high_speed = _high_speed(shown)
    fig, axes = _panels(shown, 1, extent, high_speed, across="times")
    frames = []
    for time in shown[0].points.T.unique().tolist():
        frames.append(_draw_time(axes[:, 0], shown, time, titles, extent, high_speed))
    animation = matplotlib.animation.ArtistAnimation(fig, frames, interval=_FRAME_MILLISECONDS)
    plt.close(fig)
    return animation


def _panels(shown, n_times, extent, high_speed, across):
    """Return a figure of empty maps, with color bars and arrow keys, and its axes.

    The axes are `(len(shown), n_times)`, whichever of the two goes across the figure.
    """
    rows = len(shown)
    columns = n_times
    if across == "samples":
        rows = n_times
        columns = len(shown)
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(6.4 * columns, 4.8 * rows),
        squeeze=False,
        subplot_kw={"projection": shown[0].points.proj},
    )
    if across == "samples":
        axes = axes.T
    # Samples without a color bar leave its space empty when others have one.
    has_colorbar = False
    for sample in shown:
        if not isinstance(sample, VelocitySample):
            has_colorbar = True
    for row, sample in enumerate(shown):
        for ax in axes[row]:
            _map(ax, sample.points.proj, extent)
        if isinstance(sample, VelocitySample):
            for ax in axes[row]:
                _draw_key(ax, extent, high_speed, sample.units)
            if has_colorbar:
                # A hidden color bar takes the same space as a real one, so the maps line up.
                colors = matplotlib.cm.ScalarMappable(cmap=_SCALAR_CMAP)
                colorbar = fig.colorbar(colors, ax=axes[row], shrink=0.8)
                colorbar.ax.set_visible(False)
        else:
            # The pointed ends mark that values beyond the range take the end colors.
            colors = matplotlib.cm.ScalarMappable(norm=_scalar_norm(sample), cmap=_SCALAR_CMAP)
            colorbar = fig.colorbar(colors, ax=axes[row], shrink=0.8, extend="both")
            if sample.units is not None:
                colorbar.set_label(sample.units)
    return fig, axes


def _draw_time(axes, shown, time, titles, extent, high_speed):
    """Draw every sample at `time`, each on its own one of `axes`, and return what was drawn."""
    drawn = []
    for row, sample in enumerate(shown):
        ax = axes[row]
        title = sample.points.time_label(time)
        if titles is not None:
            title = f"{titles[row]}, {title}"
        text = ax.text(
            0,
            1.03,
            title,
            transform=ax.transAxes,
            fontsize="medium",
        )
        drawn.append(text)
        if isinstance(sample, VelocitySample):
            XY, UV = _frame(sample, time)
            rows = _arrow_rows(XY, sample.points.grid, extent)
            arrows = _draw_arrows(ax, XY[rows], UV[rows], extent, high_speed, _ARROW_COLOR)
            drawn.append(arrows)
        else:
            drawn.append(_draw_scalar(ax, sample, time))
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
    if not inside.any():
        raise ValueError(f"A sample has no points at {sample.points.time_label(time)}.")
    return sample.points.XY[inside].numpy(), sample.values[inside].numpy()


def _draw_scalar(ax, scalar, time):
    """Draw a gridded scalar sample at `time` as an image and return it."""
    grid = scalar.points.grid
    if grid is None:
        raise ValueError("A scalar sample must be on a regular grid to be drawn as an image.")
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
        cmap=_SCALAR_CMAP,
        norm=_scalar_norm(scalar),
        rasterized=True,
        zorder=1,
    )


def _scalar_norm(scalar):
    """Return a color scale over all but the most extreme 1% of the values."""
    values = scalar.values.numpy()
    finite = values[np.isfinite(values)]
    if not finite.size:
        return matplotlib.colors.Normalize(0, 1)
    low, high = np.percentile(finite, (0.5, 99.5))
    return matplotlib.colors.Normalize(low, high)


def _high_speed(shown):
    """Return a speed that most arrows stay under, so a few fast ones do not set the scale.

    All velocity samples share it, so their arrows have one scale.
    """
    high_speed = 0.0
    for sample in shown:
        if not isinstance(sample, VelocitySample):
            continue
        speeds = sample.speed().values.numpy()
        finite = speeds[np.isfinite(speeds)]
        if finite.size:
            high_speed = max(high_speed, np.percentile(finite, 95))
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


def _draw_key(ax, extent, high_speed, units):
    """Draw the arrow that shows the scale, above the top right of the panel."""
    # Matplotlib takes the scale from drawn arrows, so a hidden one carries it.
    corner = np.array([[extent[0], extent[2]]])
    hidden = _draw_arrows(ax, corner, np.zeros((1, 2)), extent, high_speed, _KEY_COLOR)
    hidden.set_visible(False)
    reference = float(f"{high_speed:.1g}")
    label = f"{reference:g}"
    if units is not None:
        label = f"{reference:g} {units}"
    ax.quiverkey(
        hidden,
        0.85,
        1.04,
        np.sqrt(reference),
        label,
        labelpos="E",
        coordinates="axes",
        color=_KEY_COLOR,
    )
