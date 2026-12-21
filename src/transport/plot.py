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
# The reference arrow sits on the white page, so it is drawn dark.
_KEY_COLOR = "#14213d"
# About this many arrows fit across the longer side of a panel.
_ARROWS_ACROSS = 11
# Streamlines start on an even grid of seeds, this many per side and this far in from the
# edges of the panel, as a fraction of its width.
_SEEDS_PER_SIDE = 9
_SEED_MARGIN = 0.06
# The widths of the streamlines at rest and at the highest speed.
_STREAM_WIDTHS = (0.2, 1.35)
# Scalar panels draw an image, in colors that are all far from the map's blues.
_SCALAR_CMAP = "YlOrRd"
# Streamlines go from a blue near the map's to almost white as the speed grows.
_SPEED_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "speed",
    ["#2a4f7a", "#3f7fb6", "#74b4e0", "#bfe3f7", "#f2fbff"],
)
# Errors go from a pale to a dark purple.
_ERROR_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "error",
    ["#f4f0fb", "#cdbbea", "#9b7bd4", "#6a3fb5", "#3d1785", "#1c0a45"],
)
# A value is written in this color on the lighter half of the error colors.
_ERROR_TEXT = "#26215c"
# The error maps are cut into this many tiles per side.
_TILES_PER_SIDE = 8
# The height in inches of one row of blocks in the error figure.
_BLOCK_HEIGHT = 0.3
# Wider regions drop their state lines, which would crowd the arrows.
_STATES_MAX_SIDE = 2500 * KM
# A video shows each time for this long.
_FRAME_MILLISECONDS = 700
# In a notebook, an animation shows as a player with play, pause and a slider.
matplotlib.rcParams["animation.html"] = "jshtml"


def samples(*shown, times=(0, -1), titles=None, extent=None, across="times", streamlines=False):
    """Plot samples at the chosen times, one panel for each sample and time.

    `across` says what goes from left to right, "times" or "samples", and the other goes
    from top to bottom. A scalar must be on a regular grid and is an image. Scalars with
    the same units share one color scale and one color bar. Velocities are arrows whose
    length is the square root of the speed, with one arrow to their right for the scale.
    With `streamlines`, a velocity on a regular grid is instead drawn as streamlines, wider
    and lighter where it is faster, with a color bar for the speed. `times` is one frame
    number of the first sample or several, where 0 is the first time and -1 the last, and
    every sample must have those times. `extent` fixes the region (left, right, bottom,
    top), which otherwise covers every sample.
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
    with matplotlib.rc_context(_STYLE):
        scales = _scales(shown, streamlines)
        high_speed = _high_speed(shown, 95)
        fig, axes = _panels(shown, len(chosen), extent, scales, across)
        slot = _key_slot(fig, axes, scales)
        for index, time in enumerate(chosen):
            _draw_time(axes[:, index], shown, time, titles, extent, scales, high_speed)
        _draw_side_key(fig, slot, axes, shown, scales, extent, high_speed)
        plt.close(fig)
    return fig


def video(*shown, titles=None, extent=None, streamlines=False):
    """Animate samples through every time of the first one, one row per sample.

    The result shows as a player in a notebook, and `save("name.gif")` writes a file.
    `titles`, `extent` and `streamlines` are as in `samples`.
    """
    if extent is None:
        extent = _extent(shown)
    with matplotlib.rc_context(_STYLE):
        scales = _scales(shown, streamlines)
        high_speed = _high_speed(shown, 95)
        fig, axes = _panels(shown, 1, extent, scales, across="times")
        slot = _key_slot(fig, axes, scales)
        frames = []
        for time in shown[0].points.T.unique().tolist():
            frame = _draw_time(axes[:, 0], shown, time, titles, extent, scales, high_speed)
            frames.append(frame)
        _draw_side_key(fig, slot, axes, shown, scales, extent, high_speed)
        animation = matplotlib.animation.ArtistAnimation(
            fig,
            frames,
            interval=_FRAME_MILLISECONDS,
        )
        plt.close(fig)
    return animation


def errors(reference, *estimates, names):
    """Plot the errors of velocity estimates of a reference velocity, by time and by place.

    The error is the NRMSE, sqrt(sum |v - v_hat|^2 / sum |v|^2), where v is the reference
    and v_hat an estimate at its own points, which must all be points of the reference.

    The top of the figure has a block for each estimate (rows, labeled by `names`) and
    each time of the reference (columns), with the NRMSE over the points at that time
    written in it. The bottom has a map for each estimate, with the region of the
    reference cut into 8 x 8 equal tiles, each colored by the NRMSE over its points at
    all times. A block or a tile where an estimate has no points stays empty, and points
    where an estimate is not finite are left out.
    """
    if len(names) != len(estimates):
        raise ValueError("There must be one name for each estimate.")
    times = reference.points.T.unique()
    extent = _extent((reference,))
    left, right, bottom, top = extent
    tile_width = (right - left) / _TILES_PER_SIDE
    tile_height = (top - bottom) / _TILES_PER_SIDE
    by_time = []
    by_tile = []
    for estimate in estimates:
        truth = reference.at(estimate.points)
        squared_error = (estimate - truth).values.square().sum(dim=-1).numpy()
        squared_truth = truth.values.square().sum(dim=-1).numpy()
        TXY = estimate.points.TXY.numpy()
        frame = np.searchsorted(times.numpy(), TXY[:, 0])
        # The points on the right and top edges belong to the last tiles.
        column = np.minimum((TXY[:, 1] - left) // tile_width, _TILES_PER_SIDE - 1)
        row = np.minimum((TXY[:, 2] - bottom) // tile_height, _TILES_PER_SIDE - 1)
        tile = (row * _TILES_PER_SIDE + column).astype(int)
        by_time.append(_nrmse(squared_error, squared_truth, frame, len(times)))
        tiles = _nrmse(squared_error, squared_truth, tile, _TILES_PER_SIDE**2)
        by_tile.append(tiles.reshape(_TILES_PER_SIDE, _TILES_PER_SIDE))
    by_time = np.stack(by_time)
    by_tile = np.stack(by_tile)

    with matplotlib.rc_context(_STYLE):
        blocks_height = _BLOCK_HEIGHT * len(estimates) + 0.45
        # The blocks of a single estimate need more than one panel's width for their values.
        width = _PANEL_WIDTH * max(2, len(estimates))
        fig = plt.figure(figsize=(width, blocks_height + _PANEL_HEIGHT), layout="constrained")
        top_part, bottom_part = fig.subfigures(
            2,
            1,
            height_ratios=(blocks_height, _PANEL_HEIGHT),
        )

        ax = top_part.subplots()
        norm = matplotlib.colors.Normalize(0, np.nanmax(by_time))
        blocks = ax.pcolormesh(
            by_time,
            cmap=_ERROR_CMAP,
            norm=norm,
            edgecolors="white",
            linewidth=1.0,
        )
        # The first estimate goes on top.
        ax.invert_yaxis()
        labels = []
        for time in times.tolist():
            labels.append(reference.points.time_label(time))
        ax.set_xticks(np.arange(len(times)) + 0.5, labels=labels)
        ax.set_yticks(np.arange(len(estimates)) + 0.5, labels=names)
        ax.tick_params(length=0)
        ax.set_frame_on(False)
        for row in range(len(estimates)):
            for column in range(len(times)):
                value = by_time[row, column]
                if np.isnan(value):
                    continue
                color = _ERROR_TEXT
                if norm(value) > 0.5:
                    color = "white"
                ax.text(
                    column + 0.5,
                    row + 0.5,
                    f"{value:.2f}",
                    color=color,
                    fontsize=_STYLE["xtick.labelsize"],
                    horizontalalignment="center",
                    verticalalignment="center",
                )
        colorbar = top_part.colorbar(blocks, ax=ax)
        colorbar.set_label("NRMSE")

        proj = reference.points.proj
        axes = bottom_part.subplots(
            1,
            len(estimates),
            squeeze=False,
            subplot_kw={"projection": proj},
        )
        norm = matplotlib.colors.Normalize(0, np.nanmax(by_tile))
        centers_x = left + tile_width * (np.arange(_TILES_PER_SIDE) + 0.5)
        centers_y = bottom + tile_height * (np.arange(_TILES_PER_SIDE) + 0.5)
        for index, ax in enumerate(axes[0]):
            _map(ax, proj, extent)
            ax.text(0, 1.03, names[index], transform=ax.transAxes)
            # Called on the plain Matplotlib axes, so that Cartopy does not transform the tiles.
            matplotlib.axes.Axes.pcolormesh(
                ax,
                centers_x,
                centers_y,
                by_tile[index],
                shading="nearest",
                cmap=_ERROR_CMAP,
                norm=norm,
                edgecolors="white",
                linewidth=0.3,
                zorder=1,
            )
        scale = matplotlib.cm.ScalarMappable(norm=norm, cmap=_ERROR_CMAP)
        colorbar = bottom_part.colorbar(scale, ax=axes[0], shrink=0.8)
        colorbar.set_label("NRMSE")
        plt.close(fig)
    return fig


def _nrmse(squared_error, squared_truth, groups, n_groups):
    """Return the NRMSE `(n_groups,)` over the points of each group, NaN for a group with none.

    `squared_error (n,)` and `squared_truth (n,)` are |v - v_hat|^2 and |v|^2 at the
    points, and `groups (n,)` is the number of the group of each point. Points whose error
    is not finite are left out.
    """
    finite = np.isfinite(squared_error)
    numerator = np.bincount(groups[finite], weights=squared_error[finite], minlength=n_groups)
    denominator = np.bincount(groups[finite], weights=squared_truth[finite], minlength=n_groups)
    nrmse = np.full(n_groups, np.nan)
    filled = denominator > 0
    nrmse[filled] = np.sqrt(numerator[filled] / denominator[filled])
    return nrmse


def _scales(shown, streamlines):
    """Return the color scale of each sample, or None for a velocity drawn with arrows.

    Scalars with the same units share one scale, over all but the most extreme 1% of
    their values. With `streamlines`, the velocities on a regular grid share one scale
    for the speed. Samples that share a scale get the same object.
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
    speed_norm = matplotlib.colors.Normalize(0, _high_speed(shown, 99.5))
    speed_scale = matplotlib.cm.ScalarMappable(norm=speed_norm, cmap=_SPEED_CMAP)

    scales = []
    for sample in shown:
        if not isinstance(sample, VelocitySample):
            scales.append(scale_by_units[sample.units])
        elif streamlines and sample.points.grid is not None:
            scales.append(speed_scale)
        else:
            scales.append(None)
    return scales


def _panels(shown, n_times, extent, scales, across):
    """Return a figure of empty maps, with their color bars, and its axes.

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
        figsize=(_PANEL_WIDTH * columns, _PANEL_HEIGHT * rows),
        squeeze=False,
        # This layout makes room for the labels and lines up the maps beside color bars.
        layout="constrained",
        subplot_kw={"projection": shown[0].points.proj},
    )
    if across == "samples":
        axes = axes.T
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
        # The pointed ends mark that values beyond the range take the end colors.
        extend = "both"
        if isinstance(shown[first], VelocitySample):
            extend = "max"
        colorbar = fig.colorbar(
            scale,
            ax=axes[sharing],
            shrink=0.8,
            extend=extend,
            # Left to Matplotlib, the number of ticks follows the font size at the time of
            # drawing, so the layout would change once the figure is shown outside this style.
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
        text = ax.text(0, 1.03, title, transform=ax.transAxes)
        drawn.append(text)
        if not isinstance(sample, VelocitySample):
            drawn.append(_draw_scalar(ax, sample, time, scales[row]))
        elif scales[row] is None:
            XY, UV = _frame(sample, time)
            rows = _arrow_rows(XY, sample.points.grid, extent)
            arrows = _draw_arrows(ax, XY[rows], UV[rows], extent, high_speed, _ARROW_COLOR)
            drawn.append(arrows)
        else:
            drawn.extend(_draw_streamlines(ax, sample, time, extent, scales[row]))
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


def _draw_scalar(ax, scalar, time, scale):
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


def _key_slot(fig, axes, scales):
    """Reserve room for the scale arrow to the right of the arrow panels, and return it.

    The room is an invisible color bar, so the arrow sits where a color bar would. Without
    a sample drawn with arrows there is none, and the result is None.
    """
    arrows = []
    for row, scale in enumerate(scales):
        if scale is None:
            arrows.append(row)
    if not arrows:
        return None
    # A color bar's room is a share of the width of its panels. The label of the arrow
    # needs the same room however many columns of panels there are, so the share is the
    # usual 0.15 for two columns and changes with their number.
    columns = set()
    for ax in axes[arrows].reshape(-1):
        columns.add(ax.get_subplotspec().colspan.start)
    slot = fig.colorbar(
        matplotlib.cm.ScalarMappable(cmap=_SCALAR_CMAP),
        ax=axes[arrows],
        fraction=0.3 / len(columns),
        shrink=0.8,
        aspect=6,
        pad=0.01,
    )
    slot.ax.set_visible(False)
    return slot


def _draw_side_key(fig, slot, axes, shown, scales, extent, high_speed):
    """Draw the arrow that shows the scale, pointing up in the middle of `slot`.

    It must be drawn last, after every title and color bar, because only then is the place
    of the slot final.
    """
    if slot is None:
        return
    row = scales.index(None)
    ax = axes[row, 0]
    # Matplotlib takes the scale from drawn arrows, so a hidden one carries it.
    corner = np.array([[extent[0], extent[2]]])
    hidden = _draw_arrows(ax, corner, np.zeros((1, 2)), extent, high_speed, _KEY_COLOR)
    hidden.set_visible(False)
    reference = float(f"{high_speed:.1g}")
    label = f"{reference:g}"
    if shown[row].units is not None:
        label = f"{reference:g} {shown[row].units}"
    # Drawing the figure once puts every panel and the slot in their final places.
    fig.canvas.draw()
    box = slot.ax.get_position()
    ax.quiverkey(
        hidden,
        box.x0 + 0.45 * box.width,
        box.y0 + box.height / 2,
        np.sqrt(reference),
        label,
        labelpos="S",
        coordinates="figure",
        color=_KEY_COLOR,
        angle=90,
    )


def _draw_streamlines(ax, velocity, time, extent, scale):
    """Draw a gridded velocity sample at `time` as streamlines and return what was drawn.

    The lines are wider and lighter where the speed is higher, up to the top of `scale`.
    """
    XY, UV = _frame(velocity, time)
    n_y = velocity.points.grid[1]
    n_x = velocity.points.grid[2]
    # Matplotlib wants evenly spaced coordinates, and float32 positions are not exactly so.
    x = np.linspace(XY[0, 0], XY[n_x - 1, 0], n_x)
    y = np.linspace(XY[0, 1], XY[-1, 1], n_y)
    # A frame is n_y rows of n_x points, with x varying fastest.
    U = UV[:, 0].reshape(n_y, n_x)
    V = UV[:, 1].reshape(n_y, n_x)
    if y[0] > y[-1]:
        # Matplotlib also wants y to increase.
        y = y[::-1]
        U = U[::-1]
        V = V[::-1]
    speed = np.hypot(U, V)
    relative = np.clip(speed / scale.norm.vmax, 0, 1)
    thinnest, widest = _STREAM_WIDTHS

    left, right, bottom, top = extent
    margin_x = _SEED_MARGIN * (right - left)
    margin_y = _SEED_MARGIN * (top - bottom)
    seeds_x = np.linspace(left + margin_x, right - margin_x, _SEEDS_PER_SIDE)
    seeds_y = np.linspace(bottom + margin_y, top - margin_y, _SEEDS_PER_SIDE)
    seed_x, seed_y = np.meshgrid(seeds_x, seeds_y)
    seeds = np.stack((seed_x.reshape(-1), seed_y.reshape(-1)), axis=-1)
    # Matplotlib rejects seeds outside the grid, which can be smaller than the panel.
    inside_x = (seeds[:, 0] >= x[0]) & (seeds[:, 0] <= x[-1])
    inside_y = (seeds[:, 1] >= y[0]) & (seeds[:, 1] <= y[-1])

    patches_before = list(ax.patches)
    # Called on the plain Matplotlib axes, so that Cartopy does not transform the lines.
    streams = matplotlib.axes.Axes.streamplot(
        ax,
        x,
        y,
        U,
        V,
        start_points=seeds[inside_x & inside_y],
        density=3,
        maxlength=0.6,
        arrowsize=0.5,
        linewidth=thinnest + (widest - thinnest) * relative,
        color=speed,
        cmap=scale.cmap,
        norm=scale.norm,
        zorder=3,
    )
    drawn = [streams.lines]
    # Matplotlib adds the arrowheads to the axes one by one, and a video must hide them too.
    for patch in ax.patches:
        if patch not in patches_before:
            drawn.append(patch)
    return drawn
