from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from .typography import configure_typography, label_panels

SIGNALS = [0., 2., 3., 4., 5., 6., 7., 8.]
NS = [150, 200, 300, 400]
PS = [50, 100, 200]
SCENARIOS = ["S1", "S2", "S3"]
COLORS = dict(zip(SCENARIOS, ["#3C5488", "#E64B35", "#00A087"]))
MARKERS = dict(zip(SCENARIOS, ["o", "s", "^"]))

def configure_nature_style() -> None:
    """
    Match the manuscript typography:
    TeX Gyre TermesX for text and Computer Modern-style mathematics.
    """

    plt.rcParams.update({


        "axes.linewidth": 0.75,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,

        "lines.linewidth": 1.25,
        "lines.markersize": 3.6,


    })
    configure_typography()


def plot_rejection_grid(
    df: pd.DataFrame,
    outdir: Path
) -> None:

    configure_nature_style()

    # Use equally spaced categorical positions for
    # C_delta = 0, 2, 3, ..., 8.
    #
    x_pos = np.arange(len(SIGNALS))

    signal_to_x = {
        float(c): i
        for i, c in enumerate(SIGNALS)
    }

    # 3 rows = p_n
    # 4 columns = n
    #
    # sharex=False and sharey=False ensure that EVERY subplot
    # displays its own x- and y-axis tick labels.
    fig, axes = plt.subplots(
        len(PS),
        len(NS),
        figsize=(7.25, 5.25),
        sharex=False,
        sharey=False
    )


    for i, p in enumerate(PS):

        for j, n in enumerate(NS):

            ax = axes[i, j]

            cell = df[
                (df["n"] == n) &
                (df["p"] == p)
            ]

            # nominal level alpha = 0.05
            ax.axhline(
                0.05,
                color="#8F8F8F",
                linewidth=0.75,
                linestyle=(0, (3, 2)),
                zorder=0
            )

            for sc in SCENARIOS:

                g = (
                    cell[
                        cell["scenario"] == sc
                    ]
                    .sort_values("C_delta")
                )

                gx = [
                    signal_to_x[float(c)]
                    for c in g["C_delta"]
                ]

                ax.plot(
                    gx,
                    g["rejection"].to_numpy(),

                    color=COLORS[sc],
                    marker=MARKERS[sc],

                    markerfacecolor="white",
                    markeredgewidth=0.8,

                    label=sc,
                    clip_on=False
                )

            # categorical/equally spaced x-axis
            ax.set_xlim(
                -0.30,
                len(SIGNALS) - 0.70
            )

            ax.set_ylim(
                0.0,
                1.02
            )

            # EVERY subplot displays x ticks
            ax.set_xticks(x_pos)

            ax.set_xticklabels(
                [str(int(c)) for c in SIGNALS]
            )

            # EVERY subplot displays y ticks
            ax.set_yticks([
                0.00,
                0.25,
                0.50,
                0.75,
                1.00
            ])

            ax.set_yticklabels([
                "0",
                "0.25",
                "0.50",
                "0.75",
                "1.00"
            ])

            ax.tick_params(
                axis="x",
                which="both",
                direction="out",
                pad=2,
                labelbottom=True
            )

            ax.tick_params(
                axis="y",
                which="both",
                direction="out",
                pad=2,
                labelleft=True
            )

            # Nature-like clean frame
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            # column headings: sample size
            if i == 0:
                ax.set_title(
                    rf"$n={n}$",
                    pad=5
                )

            # row headings: dimension
            if j == 0:
                ax.text(
                    -0.33,
                    0.50,
                    rf"$p_n={p}$",

                    transform=ax.transAxes,

                    rotation=90,

                    ha="center",
                    va="center",

                    fontsize=9.5
                )

    # common legend
    handles = []
    labels = []

    for sc in SCENARIOS:

        h, = axes[0, 0].plot(
            [],
            [],

            color=COLORS[sc],
            marker=MARKERS[sc],

            markerfacecolor="white",
            markeredgewidth=0.8,

            label=sc
        )

        handles.append(h)
        labels.append(sc)

    fig.legend(
        handles,
        labels,

        loc="upper center",

        ncol=3,
        frameon=False,

        bbox_to_anchor=(0.54, 1.005),

        handlelength=2.0,
        columnspacing=1.5
    )

    fig.supxlabel(
        r"Signal strength $C_\delta$",
        y=0.012,
        fontsize=9.5
    )

    fig.supylabel(
        "Empirical rejection probability",
        x=0.018,
        fontsize=9.5
    )

    fig.subplots_adjust(
        left=0.11,
        right=0.995,
        bottom=0.105,
        top=0.91,

        wspace=0.30,
        hspace=0.38
    )

    label_panels(axes)

    outdir.mkdir(
        parents=True,
        exist_ok=True
    )

    fig.savefig(
        outdir /
        "semiparametric_rejection.pdf"
    )

    fig.savefig(
        outdir /
        "semiparametric_rejection.png",
        dpi=600
    )

    plt.close(fig)

