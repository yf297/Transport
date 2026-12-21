"""Run the HRRR cases and write the paper's HRRR section from their results.

    python hrrr_section.py

Everything the section says comes from the settings below and from the run: the region,
the resolution, the number and dates of the cases, the model and fitting settings, and
every number in the text, the tables and the figures. Change a setting, run again, and
the text follows.

It writes only what the paper uses, into OUT:
    section.tex   the section: paste it into paper/hrrr0.tex in Overleaf
    figures/      its figures, as PDF: upload them to /figures in Overleaf
"""

import math
from pathlib import Path

# ----------------------------------------------------------------------------- settings

CENTER = (-82, 35)                      # longitude, latitude of the region's center
REGION = "Georgia and the Carolinas"    # what the region covers, or None
SIDE = 450                              # side of the square region, in km
HOURS = 4                               # hours after the first image
FACTOR = 5                             # keep every FACTOR-th point of HRRR's 3 km grid
VARIABLE = "water_vapor"                # "water_vapor" or "dewpoint"

CHOSEN = [                              # (first time in UTC, pressure level in mb)
    ("2024-12-28 06:00", 700),
    ("2024-09-18 06:00", 500),
    ("2024-07-01 06:00", 300),
]
FIGURE_CASES = [0, 2]                   # positions in CHOSEN for Figure 1; the first is also Figure 2

SEED = 0
FLOW = {"hidden": 48, "depth": 4, "n_blocks": 4}
MODEL = {
    "smoothness": 1.5,
    "lengthscale_km": 225,
    "time_lengthscale_hours": 16,
    "noise_fraction": 0.01,             # starting noise variance, as a fraction of the variance
    "lengthscale_per_side": 5,
}
FIT = {
    "batch_size": 3000,
    "batches_per_step": 1,
    "sampling": "stratified",
    "max_steps": 600,
    "lr_flow": 0.004,
    "lr_covariance": 0.02,
    "lr_noise": 0.01,
    "log_every": 50,
}
DRIFT = {"window_km": 100, "stride_km": 25, "smoothness": 1.5, "max_steps": 100, "chunk": 64}
BANDWIDTHS_KM = [12, 24, 48, 96]
OPTICAL_FLOW = {"attachment": 15}
DEVICE = "cuda"

OUT = Path("hrrr_output")               # where section.tex and figures/ are written
FIGURE_PATH = "figures"                 # the figures' folder as the paper sees it (/figures in Overleaf)
MODEL_SECTION = r"Section~\ref{sec:trgauss}"
RED = False                             # True puts the whole section in red

# ----------------------------------------------------------------------------- constants

KM = 1000.0
HOUR = 3600.0
HRRR_SPACING_KM = 3
METHODS = (("of", "TV-L1"), ("drift", "Drift"), ("tr", "Transport"))
METHOD_COLORS = {"of": "#00b894", "drift": "#f47230", "tr": "#257de0"}
CASE_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
UNDERSCORE = "\\_"
W100, W70, W62 = (f"{w}\\textwidth" for w in ("", "0.7", "0.62"))
NUMBER_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight",
                "nine", "ten", "eleven", "twelve"]
ORDINALS = {2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth"}
SCALAR_WORDS = {
    "water_vapor": ("Water vapor", "the water vapor, measured as specific humidity,",
                    "the water vapor"),
    "dewpoint": ("Dew point", "the dew point temperature", "the dew point"),
}


def case_key(date, level):
    """The name of a case's files: its first time and level, as in 2024-09-18_0600_500mb."""
    return f"{date[:10]}_{date[11:13]}{date[14:16]}_{level}mb"


# ----------------------------------------------------------------------------- run


def run_case(date, level, shown=False):
    """Fit the transport model and both baselines to one case, and draw Figure 2 if the
    case is the first one shown. Return the numbers the section uses and, when `shown`,
    the case's scalar and wind for Figure 1."""
    import inspect

    import torch

    import transport

    name = case_key(date, level)
    torch.manual_seed(SEED)
    scalar, wind = transport.hrrr.load(date=date, hours=HOURS, level=level, center=CENTER,
                                       side=SIDE, factor=FACTOR, variable=VARIABLE)
    print(f"{name}: wind RMS {wind.speed().rms():.2f} {wind.units}", flush=True)

    scaling = transport.Scaling(scalar.points)
    flow = transport.NeuralFlow(scaling, **FLOW)
    arguments = {
        "flow": flow,
        "smoothness": MODEL["smoothness"],
        "mean": scalar.mean(),
        "variance": scalar.variance(),
        "lengthscale": MODEL["lengthscale_km"] * KM,
        "time_lengthscale": MODEL["time_lengthscale_hours"] * HOUR,
        "noise_variance": MODEL["noise_fraction"] * scalar.variance(),
        "lengthscale_per_side": MODEL["lengthscale_per_side"],
    }
    # Only the lengthscale varies in space. While the code still has an amplitude, one
    # center per side makes it 1 everywhere.
    if "amplitude_per_side" in inspect.signature(transport.TransportGP).parameters:
        arguments["amplitude_per_side"] = 1
    gp = transport.TransportGP(**arguments)
    transport.fit_scalar(gp, scalar, reference=wind, device=DEVICE, **FIT)
    estimate = flow.velocity.sample(wind.points, device=DEVICE)

    first_layer = flow.blocks[0][0]
    model = {
        "variance": gp.variance,
        "time_lengthscale_hours": gp.time_lengthscale / HOUR,
        "lengthscale_km": gp.matern.lengthscale[0, 1].item() * flow.scaling.length_scale / KM,
        "lengthscale_range_km": [value / KM for value in gp.lengthscale_range],
        "noise_variance": gp.noise_variance,
        "smoothness": float(gp.matern.nu),
        "lengthscale_per_side": MODEL["lengthscale_per_side"],
        "min_time_lengthscale_hours": transport.gp._MIN_TIME_LENGTHSCALE / HOUR,
        "n_blocks": len(flow.blocks),
        "hidden": first_layer.out_features,
        "depth": sum(1 for layer in flow.blocks[0] if isinstance(layer, torch.nn.Linear)) - 1,
        "limit": flow.limit,
    }
    del gp, flow
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    drift = transport.Drift(scalar, window_length=DRIFT["window_km"] * KM,
                            stride=DRIFT["stride_km"] * KM, smoothness=DRIFT["smoothness"])
    drift.fit(max_steps=DRIFT["max_steps"], chunk=DRIFT["chunk"], device=DEVICE)
    drift.choose_bandwidth([value * KM for value in BANDWIDTHS_KM])
    drift_info = {
        "half_width": drift.half_width,
        "spacing_km": drift.spacing / KM,
        "center_step": drift.center_step,
        "bandwidth_km": drift.bandwidth / KM,
    }

    optical_flow = transport.OpticalFlow(scalar, **OPTICAL_FLOW)
    optical_flow.fit()

    result = {
        "key": name,
        "date": date,
        "level": level,
        "scalar": scalar,
        "wind": wind,
        "estimate": estimate,
        "drift": drift.velocity,
        "drift_info": drift_info,
        "optical_flow": optical_flow.velocity,
        "model": model,
    }
    draw_estimate(result)
    summary = summarize(result)
    fields = (scalar, wind) if shown else None
    del result, drift, optical_flow
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary, fields


def _nrmse(error, truth):
    """sqrt(sum |error|^2 / sum |truth|^2) over the rows of `(n, 2)` arrays."""
    return float((error**2).sum() / (truth**2).sum()) ** 0.5


def summarize(result):
    """Return the numbers the section uses for one case, as plain Python values."""
    import numpy as np

    wind, estimate = result["wind"], result["estimate"]
    v = wind.values.numpy()
    e = estimate.at(wind.points).values.numpy() - v
    speed = np.linalg.norm(v, axis=1)
    T = wind.points.T.numpy()
    XY = wind.points.XY.numpy() / KM
    times = np.unique(T)

    common = result["drift"].points
    truth = wind.at(common).values.numpy()
    estimates = {
        "tr": estimate.at(common).values.numpy(),
        "drift": result["drift"].values.numpy(),
        "of": result["optical_flow"].at(common).values.numpy(),
    }
    grid = common.grid
    model = result["model"]
    date = result["date"]
    labels = [wind.points.time_label(t) for t in times]
    return {
        "key": result["key"],
        "date": date[:10],
        "level": result["level"],
        "first_time": labels[0].replace(" UTC", ""),
        "last_time": labels[-1].replace(" UTC", ""),
        "middle_time": labels[len(labels) // 2],
        "n_times": len(times),
        "grid": list(wind.points.grid),
        "spacing_km": float(abs(XY[1, 0] - XY[0, 0])),
        "n_points": int(len(T)),
        "scalar_units": result["scalar"].units,
        "wind_units": wind.units,
        "rms": float(np.sqrt((speed**2).mean())),
        "max": float(speed.max()),
        "rmse": float(np.sqrt((e**2).sum(axis=1).mean())),
        "nrmse": _nrmse(e, v),
        "sigma": model["variance"] ** 0.5,
        "time_lengthscale_hours": model["time_lengthscale_hours"],
        "lengthscale_km": model["lengthscale_km"],
        "lengthscale_range_km": model["lengthscale_range_km"],
        "noise_variance": model["noise_variance"],
        "model": model,
        "drift_info": result["drift_info"],
        "common_grid": list(grid),
        "n_common": int(len(truth)),
        "rms_common": float(np.sqrt((truth**2).sum(axis=1).mean())),
        "common_nrmse": {key: _nrmse(values - truth, truth) for key, values in estimates.items()},
    }


# ----------------------------------------------------------------------------- figures


def draw_estimate(result):
    """Draw Figure 2, the HRRR wind and the estimate, when the case is the first one shown."""
    import matplotlib.pyplot as plt

    import transport

    if result["key"] != case_key(*CHOSEN[FIGURE_CASES[0]]):
        return
    folder = OUT / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    fig = transport.plot.samples(result["wind"], result["estimate"], times=HOURS // 2,
                                 across="samples", titles=["HRRR wind", "Estimate"])
    fig.savefig(folder / "estimate.pdf", bbox_inches="tight")
    plt.close(fig)


def figure_cases(fields, labels):
    """Draw Figure 1: one row per case shown, with the scalar at the first, middle and last
    image and the wind at the middle image, in the package's style.

    `fields` is a list of (scalar, wind), and `labels` names each row. It uses the pieces
    that `transport.plot.samples` draws with, so it looks like the package's other figures.
    """
    import matplotlib
    import matplotlib.pyplot as plt

    from transport import plot

    folder = OUT / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    rows = len(fields)
    with matplotlib.rc_context(plot._STYLE):
        fig, axes = plt.subplots(
            rows, 4, figsize=(plot._PANEL_WIDTH * 4, plot._PANEL_HEIGHT * rows), squeeze=False,
            layout="constrained", subplot_kw={"projection": fields[0][0].points.proj})
        for row, ((scalar, wind), label) in enumerate(zip(fields, labels)):
            extent = plot._extent([scalar, wind])
            scale, _ = plot._scales([scalar, wind], False)
            high = plot._high_speed([wind], 95)
            times = scalar.points.T.unique().tolist()
            first, middle, last = times[0], times[len(times) // 2], times[-1]
            for col, time in enumerate((first, middle, last)):
                ax = axes[row, col]
                plot._map(ax, scalar.points.proj, extent)
                plot._draw_time([ax], [scalar], time, None, extent, [scale], high)
            ax = axes[row, 3]
            plot._map(ax, wind.points.proj, extent)
            plot._draw_key(ax, extent, high, wind.units)
            plot._draw_time([ax], [wind], middle, None, extent, [None], high)
            colorbar = fig.colorbar(scale, ax=axes[row, :3], shrink=0.8, extend="both")
            colorbar.set_label(f"{SCALAR_WORDS[VARIABLE][0]} ({scalar.units})")
            # The case's name, in bold, left of the row's y labels.
            axes[row, 0].text(-0.42, 0.5, label, transform=axes[row, 0].transAxes, rotation=90,
                              ha="center", va="center", fontweight="semibold")
        # Labels only on the outer edges.
        for ax in axes[:-1].ravel():
            ax.set_xlabel("")
            ax.tick_params(labelbottom=False)
        for ax in axes[:, 1:].ravel():
            ax.set_ylabel("")
            ax.tick_params(labelleft=False)
        fig.savefig(folder / "cases.pdf", bbox_inches="tight", pad_inches=0.04)
        plt.close(fig)


def figure_nrmse_against_rms(summaries):
    """NRMSE on the common set against the RMS wind there, one line per method."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    folder = OUT / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    order = sorted(range(len(summaries)), key=lambda i: summaries[i]["rms_common"])
    rms = [summaries[i]["rms_common"] for i in order]
    style = {"font.size": 7.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
             "legend.fontsize": 6.5, "axes.spines.top": False, "axes.spines.right": False}
    with matplotlib.rc_context(style):
        fig, ax = plt.subplots(figsize=(3.6, 2.75), layout="constrained")
        top = 0.0
        for key, label in METHODS:
            values = [summaries[i]["common_nrmse"][key] for i in order]
            top = max(top, max(values))
            ax.plot(rms, values, color=METHOD_COLORS[key], lw=1.3, zorder=2)
            for x, y, i in zip(rms, values, order):
                ax.plot([x], [y], marker=CASE_MARKERS[i % len(CASE_MARKERS)],
                        color=METHOD_COLORS[key], markersize=4.6, markeredgecolor="white",
                        markeredgewidth=0.6, zorder=3)
        ax.set_xlim(0, max(rms) * 1.08)
        ax.set_ylim(0, top * 1.6)
        ax.set_xlabel(f"RMS of the HRRR wind ({summaries[0]['wind_units']})")
        ax.set_ylabel("NRMSE")
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        methods = [Line2D([], [], color=METHOD_COLORS[key], lw=1.6, label=label)
                   for key, label in METHODS]
        cases = [Line2D([], [], ls="none", marker=CASE_MARKERS[i % len(CASE_MARKERS)],
                        color="#666666", markersize=4.6, label=s["label"])
                 for i, s in enumerate(summaries)]
        first = ax.legend(handles=methods, frameon=False, loc="upper left", title="Method",
                          title_fontsize=6.5, alignment="left")
        ax.add_artist(first)
        ax.legend(handles=cases, frameon=False, loc="upper left", bbox_to_anchor=(0.27, 1.0),
                  title="Date", title_fontsize=6.5, alignment="left")
        fig.savefig(folder / "nrmse_against_rms.pdf")
        plt.close(fig)


# ----------------------------------------------------------------------------- English


def word(n):
    return NUMBER_WORDS[n] if 0 <= n < len(NUMBER_WORDS) else str(n)


def label_cases(summaries):
    """Give each case its date as a label: 2024-09-18 in tables, 18 September 2024 in the
    text. Cases that share a date also get what tells them apart, the first time or the
    level, in parentheses."""
    import datetime
    from collections import defaultdict

    same_day = defaultdict(list)
    for s in summaries:
        same_day[s["date"]].append(s)
    for date, group in same_day.items():
        moment = datetime.date.fromisoformat(date)
        text = f"{moment.day} {moment:%B %Y}"
        times = len({s["first_time"] for s in group}) == len(group)
        levels = len({s["level"] for s in group}) == len(group)
        for s in group:
            if len(group) == 1:
                extra = ""
            elif times:
                extra = f" ({s['first_time']} UTC)"
            elif levels:
                extra = f" ({s['level']}mb)"
            else:
                extra = f" ({s['first_time']} UTC, {s['level']}mb)"
            s["label"], s["prose"] = date + extra, text + extra


def join(items):
    items = list(items)
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def plural(n, singular, many=None):
    return singular if n == 1 else (many or singular + "s")


def span(values, digits=2):
    """'a--b' over the values, or one value when they agree to the digits shown."""
    low, high = f"{min(values):.{digits}f}", f"{max(values):.{digits}f}"
    return low if low == high else f"{low}--{high}"


def among(k, n):
    """Where something holds: 'in every case', 'in two of the four cases', ..."""
    if n == 1:
        return "" if k == 1 else "not"
    if k == n:
        return "in every case" if n > 2 else "in both cases"
    if k == 0:
        return "in none of the cases"
    return f"in {word(k)} of the {word(n)} cases"


def significant(value, digits=3):
    """The value with `digits` significant digits, without an exponent."""
    if value == 0:
        return "0"
    decimals = max(digits - 1 - math.floor(math.log10(abs(value))), 0)
    return f"{value:.{decimals}f}"


def physical(value, digits=3):
    """A value in its own units with `digits` significant digits; a very small or very
    large one as a power of ten, e.g. $2.34 \\times 10^{-5}$."""
    if value == 0:
        return "0"
    power = math.floor(math.log10(abs(value)))
    if -3 <= power < 4:
        return significant(value, digits)
    return f"${value / 10.0 ** power:.{digits - 1}f} \\times 10^{{{power}}}$"


def fraction(value):
    return {0.5: "1/2", 1.5: "3/2", 2.5: "5/2"}.get(value, f"{value:g}")


def figure_path(name):
    """The \\includegraphics argument, or None when the figure has not been drawn."""
    return f"{FIGURE_PATH}/{name}" if (OUT / "figures" / name).exists() else None


def include(name, width):
    path = figure_path(name)
    if path is None:
        shown = name.replace("_", UNDERSCORE)
        return (rf"\fbox{{\parbox[c][1.2in][c]{{\dimexpr {width}-2\fboxsep-2\fboxrule\relax}}{{\centering\small "
                rf"figure {shown} not drawn yet}}}}")
    return rf"\includegraphics[width={width}]{{{path}}}"


# ----------------------------------------------------------------------------- section


def render(summaries):
    """Return the LaTeX of the section, written from the case summaries."""
    n = len(summaries)
    first = summaries[0]
    case_s = plural(n, "case")
    H = HOURS
    n_images = H + 1
    scalar_title, scalar_long, scalar_short = SCALAR_WORDS[VARIABLE]
    units = first["wind_units"]
    spacing = first["spacing_km"]
    grid = first["grid"]
    rms = [s["rms"] for s in summaries]
    lon, lat = CENTER
    center = (f"{abs(lon):g}$^\\circ${'W' if lon < 0 else 'E'}, "
              f"{abs(lat):g}$^\\circ${'N' if lat >= 0 else 'S'}")
    label_cases(summaries)
    shown_cases = [summaries[i] for i in FIGURE_CASES]
    lead_case = shown_cases[0]
    text = []
    add = text.append

    # ------------------------------------------------------------- the data
    add(r"""\section{Assessment on Weather Simulation Data}
\label{sec:simulation}

\paragraph*{Data} The High-Resolution Rapid Refresh (HRRR) model, developed by NOAA, delivers high-resolution, short-term weather forecasts on a 3km grid with hourly updates \citep{dowell2022high}. It is a numerical weather prediction model, which integrates the governing equations of atmospheric motion forward in time, so that within the model the wind and the scalar fields it transports are dynamically consistent by construction. At each initialization hour, a data assimilation step combines the previous short-range forecast with observations from many sources, including radiosondes, aircraft, surface stations, radar, satellite radiances, and DMW. The model is then integrated forward to issue forecasts extending 18 to 48 hours ahead. DMW is thus only one component of a much broader assimilation system, its influence is mediated by the other observations and by the model dynamics, and the wind fields after initialization are generated by the model itself. For the purpose of evaluating whether a method can recover the velocity that transported a scalar field, the HRRR wind is therefore the natural reference, because it is the velocity field the model used to advect the scalar. We emphasize that our method uses only the scalar fields for estimation. The HRRR wind fields are not used at any stage of the estimation procedure and serve purely for validation.
""")
    covers = f" that covers {REGION}" if REGION else ""
    if n == 1:
        opening = (f"We consider one case, in a square region of side {SIDE:g}km centered at "
                   f"{center}{covers}. The case consists of")
    else:
        opening = (f"We consider {word(n)} cases in a common region, a square of side "
                   f"{SIDE:g}km centered at {center}{covers}. Each case consists of")
    if FACTOR == 1:
        resolution = (f"Each image has ${grid[2]} \\times {grid[1]} = {grid[1] * grid[2]:,}$ "
                      f"locations on the 3km grid of HRRR, which form the set $D$.")
    else:
        every = ORDINALS.get(FACTOR, f"{FACTOR}th")
        resolution = (f"HRRR is produced on a 3km grid, but we use every {every} grid point, so "
                      f"that each image has ${grid[2]} \\times {grid[1]} = "
                      f"{grid[1] * grid[2]:,}$ locations {spacing:g}km apart, which form the set $D$.")
    add(f"\\paragraph*{{{'The case' if n == 1 else 'Cases'}}} {opening} {word(n_images)} hourly HRRR forecasts at one pressure level, all from the "
        f"run initialized an hour before the first, so that none is an analysis. In the notation "
        f"of the previous sections, $Z_t(x)$ is {scalar_long} at the given pressure level, "
        f"location $x$ and time $t$, and the velocity to be estimated is the horizontal wind at "
        f"that level. {resolution} We denote the {word(n_images)} times by "
        f"$t_0, \\dots, t_{{{H}}}$. To describe the strength of the wind in a case we use its "
        f"root mean square,")
    add(rf"""\begin{{align*}}
    \text{{RMS}} = \Bigg(\frac{{1}}{{{n_images}|D|}}\sum_{{i=0}}^{{{H}}}\sum_{{x\in D}}\lVert v(t_i,x)\rVert^2 \Bigg)^{{1/2}},
\end{{align*}}""")
    if n == 1:
        cases = (f"where $v$ is the HRRR wind. The case starts on {summaries[0]['prose']}, and "
                 f"its RMS wind is {rms[0]:.1f}~{units} (Table~\\ref{{tab:hrrr-cases}}). "
                 f"Figure~\\ref{{fig:hrrr-cases}} shows it.")
    else:
        increasing = all(a < b for a, b in zip(rms, rms[1:]))
        order = ("in the order listed their RMS wind increases from" if increasing
                 else "their RMS wind ranges from")
        cases = (f"where $v$ is the HRRR wind. The cases start on {join(s['prose'] for s in summaries)}, "
                 f"and {order} {min(rms):.1f} to {max(rms):.1f}~{units} "
                 f"(Table~\\ref{{tab:hrrr-cases}}). Figure~\\ref{{fig:hrrr-cases}} shows the "
                 f"{plural(len(shown_cases), 'case')} of {join(s['prose'] for s in shown_cases)}.")
    shown = [s["prose"] for s in shown_cases]
    add(cases)

    rows = "\n".join(
        f"{s['date']} & {s['first_time']}--{s['last_time']} & {s['level']} "
        f"& {s['rms']:.1f} & {s['max']:.1f} \\\\" for s in summaries)
    add(rf"""
\begin{{table}}[!htbp]
\caption{{The {case_s}, with the RMS and the maximum of the HRRR wind speed over the {word(n_images)} images, in {units}.}}
\label{{tab:hrrr-cases}}
\centering
\footnotesize
\begin{{tabular}}{{@{{}}lccrr@{{}}}}
\toprule
Date & UTC & Level (mb) & RMS & Max \\
\midrule
{rows}
\bottomrule
\end{{tabular}}
\end{{table}}
""")
    add(rf"""\begin{{figure}}[!htbp]
  \centering
  {include("cases.pdf", W100)}
  \caption{{{scalar_title} at the first, middle and last image (left three columns) and wind at the middle image (right column), for the {plural(len(shown), 'case')} of {join(shown)}{'' if len(shown) == 1 else ', one row per case'}. The length of an arrow is the square root of the wind speed, and the arrow above each wind panel gives the scale. Coordinates are in km from the lower-left corner of the region.}}
  \label{{fig:hrrr-cases}}
\end{{figure}}
""")
    add(rf"""\paragraph*{{Error measures}} We measure the accuracy of an estimate $\hat v$ by its root mean squared error and its normalized root mean squared error,
\begin{{gather*}}
    \text{{RMSE}} = \Bigg(\frac{{1}}{{{n_images}|D|}}\sum_{{i=0}}^{{{H}}}\sum_{{x\in D}}\lVert v(t_i,x) - \hat{{v}}(t_i,x)\rVert^2 \Bigg)^{{1/2}},
    \\
    \text{{NRMSE}} = \Bigg(\frac{{\sum_{{i}}\sum_{{x\in D}}\lVert v(t_i,x) - \hat{{v}}(t_i,x)\rVert^2}}{{\sum_{{i}}\sum_{{x\in D}}\lVert v(t_i,x)\rVert^2}} \Bigg)^{{1/2}}.
\end{{gather*}}
The NRMSE puts the error on the scale of each case's wind, so that cases with slow and fast winds can be compared. When only some times or locations are used, both sums run over those.
""")

    # ------------------------------------------------------------- the fit
    m = first["model"]
    per_side = m["lengthscale_per_side"]
    batch = FIT["batch_size"]
    k = FIT["batches_per_step"]
    kind = "stratified" if FIT["sampling"] == "stratified" else "random"
    batches = (f"{'one' if k == 1 else word(k)} {kind} {plural(k, 'batch', 'batches')} of "
               f"{batch:,} points")
    if kind == "stratified":
        batches += f" ({batch // n_images:,} locations at all {word(n_images)} times)"
    step = f"each step uses {batches}" if k == 1 else f"each step averages the gradients of {batches}"
    same = "" if n == 1 else f" The same settings are used for {'both cases' if n == 2 else 'all ' + word(n) + ' cases'}."
    each = "to this case" if n == 1 else "to each case separately"
    add(rf"""\subsection{{Fitting the transport model}}
\label{{sec:hrrr-fit}}

We fit the model of {MODEL_SECTION}, with a lengthscale that varies in space, {each}, using the settings of Table~\ref{{tab:hrrr-setup}}.{same}

\begin{{table}}[!htbp]
\caption{{Settings of the transport model{'' if n == 1 else ', the same for every case'}.}}
\label{{tab:hrrr-setup}}
\centering
\small
\begin{{tabularx}}{{\textwidth}}{{@{{}}lX@{{}}}}
\toprule
Flow & $k = {m['n_blocks']}$ blocks, each with {m['depth']} hidden layers of width $h = {m['hidden']}$; Lipschitz bound $c = {m['limit']:g}$ \\
Covariance & Mat\'ern, $\nu = {fraction(m['smoothness'])}$; lengthscale factor $\eta$ on $m \times m = {per_side}\times {per_side}$ centers; $l_0 \geq {m['min_time_lengthscale_hours']:g}$ hours \\
Data & all {first['n_points']:,} points of the {word(n_images)} images; data mean subtracted \\
Fitting & Adam, {FIT['max_steps']:,} steps; {step}; learning rates decay linearly to zero \\
\bottomrule
\end{{tabularx}}
\end{{table}}
""")
    rmse = [s["rmse"] for s in summaries]
    nrmse = [s["nrmse"] for s in summaries]
    l0 = [s["time_lengthscale_hours"] for s in summaries]
    ratio = [s["lengthscale_range_km"][1] / s["lengthscale_range_km"][0] for s in summaries]
    fit = (f"The estimate of the transport model has an RMSE of {span(rmse, 1)}~{units} and an "
           f"NRMSE of {span(nrmse)} (Table~\\ref{{tab:hrrr-fit}}). The estimated temporal "
           f"lengthscale is {span(l0, 1)} hours")
    if min(l0) > H:
        fit += (f", long compared with the {word(H)}-hour period: {scalar_short} carried by each "
                f"particle changes slowly.")
    elif max(l0) < H:
        fit += f", shorter than the {word(H)}-hour period: {scalar_short} carried by each particle changes within it."
    else:
        fit += f", comparable to the {word(H)}-hour period."
    lead = {1: "The", 2: "In both cases the"}.get(n, "In every case the")
    fit += (f" {lead} estimated lengthscale varies by a factor of {span(ratio, 1)} over the "
            f"region. Figure~\\ref{{fig:hrrr-estimate}} shows the HRRR wind and the estimate on "
            f"{lead_case['prose']} at {lead_case['middle_time']}.")
    add(fit)

    scalar_units = first["scalar_units"] or ""
    rows = "\n".join(
        f"{s['label']} & {physical(s['sigma'] ** 2)} & {s['time_lengthscale_hours']:.1f} & "
        f"{s['lengthscale_km']:.0f} & {s['lengthscale_range_km'][0]:.0f}--"
        f"{s['lengthscale_range_km'][1]:.0f} & {physical(s['noise_variance'])} & "
        f"{s['rmse']:.2f} & {s['nrmse']:.2f} \\\\" for s in summaries)
    add(rf"""
\begin{{table}}[!htbp]
\caption{{Estimated covariance parameters, RMSE and NRMSE. The variance $\hat\sigma^2$ and the noise variance $\hat\tau^2$ are in $(\text{{{scalar_units}}})^2$, $\hat l_0$ in hours, $\hat l_1$ and the range of $\hat\ell$ over the region in km, and the RMSE in {units}.}}
\label{{tab:hrrr-fit}}
\centering
\footnotesize
\setlength{{\tabcolsep}}{{3.5pt}}
\begin{{tabular}}{{@{{}}lccccccc@{{}}}}
\toprule
Date & $\hat\sigma^2$ & $\hat l_0$ & $\hat l_1$ & $\hat\ell$ & $\hat\tau^2$ & RMSE & NRMSE \\
\midrule
{rows}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{figure}}[!htbp]
  \centering
  {include("estimate.pdf", W70)}
  \caption{{HRRR wind (left) and estimated wind (right) on {lead_case['prose']} at {lead_case['middle_time']}. The length of an arrow is the square root of the wind speed.}}
  \label{{fig:hrrr-estimate}}
\end{{figure}}
""")

    # ------------------------------------------------------------- the comparison
    d = first["drift_info"]
    side_points = 2 * d["half_width"] + 1
    width = 2 * d["half_width"] * d["spacing_km"]
    stride = d["center_step"] * d["spacing_km"]
    bandwidths = sorted({s["drift_info"]["bandwidth_km"] for s in summaries})
    if len(bandwidths) > 1:
        chosen = f"it ranges from {bandwidths[0]:g} to {bandwidths[-1]:g}km over the cases"
    else:
        chosen = f"it is {bandwidths[0]:g}km" + ("" if n == 1 else f" {among(n, n)}")
    candidates = join(f"{b:g}" for b in BANDWIDTHS_KM)
    add(rf"""\subsection{{Comparison with optical flow and the drift model}}
\label{{sec:hrrr-compare}}

\paragraph*{{Methods}} We compare the transport model with two methods that estimate motion from images (Table~\ref{{tab:hrrr-methods}}). The drift model of \cite{{SahooGuinnessReich2022}} fits a constant velocity by maximum likelihood in each window of three images, and smooths the window estimates with a Gaussian kernel weighted by their inverse variances. We use windows of ${side_points} \times {side_points}$ points ({width:g}km), with centers every {stride:g}km, and choose the bandwidth among {candidates}km by cross-validation on the prediction of a later image, as \cite{{SahooGuinnessReich2022}} do; {chosen}. TV-L1 optical flow \citep{{scikitimage}} matches each image to the previous one, coarse to fine, with total variation regularization.

\begin{{table}}[!htbp]
\caption{{The methods compared.}}
\label{{tab:hrrr-methods}}
\centering
\footnotesize
\begin{{tabularx}}{{\textwidth}}{{@{{}}lXX@{{}}}}
\toprule
Method & Approach & Estimates produced \\
\midrule
Transport & One flow fitted to all {word(n_images)} images by maximum likelihood & Everywhere, at all {word(n_images)} images \\
Drift & A constant velocity per window of ${side_points}\times{side_points}$ points and three images, smoothed & At window centers, every {stride:g}km, away from the edge, at the middle {word(n_images - 2)} images \\
TV-L1 & Each image matched to the previous one & At every location, from the second image on \\
\bottomrule
\end{{tabularx}}
\end{{table}}
""")
    cg = first["common_grid"]
    add(f"\\paragraph*{{Common set}} Since the methods produce estimates in different places, we compare them on the "
        f"\\emph{{common set}}, where every method has one: the drift model's window centers, a "
        f"${cg[2]} \\times {cg[1]}$ grid {stride:g}km apart that stops half a window from the "
        f"edge, at the middle {word(cg[0])} images, {first['n_common']:,} points{'' if n == 1 else ' per case'}. The "
        f"common set excludes the edge of the region and the first and last images.")

    values = {key: [s["common_nrmse"][key] for s in summaries] for key, _ in METHODS}
    best = sum(min(s["common_nrmse"], key=s["common_nrmse"].get) == "tr" for s in summaries)
    if n == 1:
        lowest = ("has the lowest NRMSE" if best == 1 else "does not have the lowest NRMSE")
        result = (f"\\paragraph*{{Results}} On the common set, the transport model {lowest}, {values['tr'][0]:.2f}, against "
                  f"{values['of'][0]:.2f} for TV-L1 and {values['drift'][0]:.2f} for the drift "
                  f"model (Table~\\ref{{tab:hrrr-compare}}).")
    else:
        lowest = ("does not have the lowest NRMSE in any case" if best == 0
                  else f"has the lowest NRMSE {among(best, n)}")
        result = (f"\\paragraph*{{Results}} On the common set, the transport model {lowest} "
                  f"(Table~\\ref{{tab:hrrr-compare}}): {span(values['tr'])}, against "
                  f"{span(values['of'])} for TV-L1 and {span(values['drift'])} for the drift model.")
        slow = min(summaries, key=lambda s: s["rms_common"])
        fast = max(summaries, key=lambda s: s["rms_common"])
        drift_slow, drift_fast = slow["common_nrmse"]["drift"], fast["common_nrmse"]["drift"]
        tr_slow, tr_fast = slow["common_nrmse"]["tr"], fast["common_nrmse"]["tr"]
        change = "rises" if drift_fast > drift_slow else "falls"
        result += (f" The NRMSE of the drift model {change} from {drift_slow:.2f} in the slowest "
                   f"case, on {slow['prose']}, to {drift_fast:.2f} in the fastest, on "
                   f"{fast['prose']} (Figure~\\ref{{fig:hrrr-nrmse-rms}}), while that of the "
                   f"transport model goes from {tr_slow:.2f} to {tr_fast:.2f}.")
    # An hour at the RMS speed, against the width of a drift window.
    far = [s for s in summaries if 3.6 * s["rms"] > width]
    if far and (n == 1 or change == "rises"):
        moves = join(f"about {3.6 * s['rms']:.0f}km" + ("" if n == 1 else f" on {s['prose']}")
                     for s in far)
        result += (f" Between images the air moves {moves}, more than the {width:g}km width of "
                   f"a window, so features can leave the window that is meant to track them.")
    add(result)

    rows = []
    for s in summaries:
        best_key = min(s["common_nrmse"], key=s["common_nrmse"].get)
        cells = []
        for key, _ in METHODS:
            value = f"{s['common_nrmse'][key]:.2f}"
            cells.append(f"\\textbf{{{value}}}" if key == best_key else value)
        rows.append(f"{s['label']} & " + " & ".join(cells) + " \\\\")
    rows = "\n".join(rows)
    add(rf"""
\begin{{table}}[!htbp]
\caption{{NRMSE on the common set. The lowest in each row is in bold.}}
\label{{tab:hrrr-compare}}
\centering
\small
\begin{{tabular}}{{@{{}}lccc@{{}}}}
\toprule
Date & TV-L1 & Drift & Transport \\
\midrule
{rows}
\bottomrule
\end{{tabular}}
\end{{table}}
""")
    if n > 1:
        add(rf"""\begin{{figure}}[!htbp]
  \centering
  {include("nrmse_against_rms.pdf", W62)}
  \caption{{NRMSE on the common set against the RMS of the HRRR wind there. Colors are methods and shapes are cases, labeled by date.}}
  \label{{fig:hrrr-nrmse-rms}}
\end{{figure}}
""")

    # ------------------------------------------------------------- summary
    summary = (f"\\paragraph*{{Summary}} The transport model estimates the HRRR wind with an NRMSE of "
               f"{span(nrmse)}")
    if n == 1:
        summary += (". Where the other methods can be evaluated, it is "
                    + ("the most accurate of the three." if best else "not the most accurate."))
    else:
        summary += (". Where the other methods can be evaluated, it is "
                    + ("not the most accurate of the three in any case." if best == 0 else
                       f"the most accurate of the three {among(best, n)}."))
    add(summary)
    section = "\n".join(text) + "\n"
    if RED:
        # Floats are set apart from the text around them, so each needs its own color.
        for kind in ("table", "figure"):
            section = section.replace(f"\\begin{{{kind}}}[!htbp]\n",
                                      f"\\begin{{{kind}}}[!htbp]\\color{{red}}\n")
        section = "\\begingroup\\color{red}\n" + section + "\\endgroup\n"
    return section


def write(summaries, fields=None):
    """Write section.tex and the figures that combine cases: Figure 1 from `fields`, the
    (scalar, wind) of each case shown, and the comparison figure from the summaries."""
    wrong = [i for i in FIGURE_CASES if not 0 <= i < len(summaries)]
    if wrong or not FIGURE_CASES:
        raise ValueError(f"FIGURE_CASES must hold positions 0 to {len(summaries) - 1} in CHOSEN.")
    OUT.mkdir(parents=True, exist_ok=True)
    label_cases(summaries)
    if fields is not None:
        figure_cases([fields[i] for i in FIGURE_CASES],
                     [f"{summaries[i]['label']}, {summaries[i]['level']} mb" for i in FIGURE_CASES])
    if len(summaries) > 1:
        figure_nrmse_against_rms(summaries)
    (OUT / "section.tex").write_text(render(summaries))
    print(f"wrote {OUT / 'section.tex'} and {OUT / 'figures'}")


if __name__ == "__main__":
    summaries, fields = [], {}
    for position, (date, level) in enumerate(CHOSEN):
        summary, shown = run_case(date, level, shown=position in FIGURE_CASES)
        summaries.append(summary)
        if shown is not None:
            fields[position] = shown
    write(summaries, fields)