from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from .typography import configure_typography
from matplotlib.ticker import ScalarFormatter, NullLocator

COLORS = {50: "#3C5488", 100: "#E64B35", 200: "#00A087"}
MARKERS = {50: "o", 100: "s", 200: "^"}
P_LEVELS = [50, 100, 200]
N_LEVELS = [150, 200, 300, 400]

def configure_style() -> None:

    plt.rcParams.update({
        "axes.linewidth": 0.75,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "lines.linewidth": 1.25,
        "lines.markersize": 4.0,
    })
    configure_typography()


def plot_runtime(
    df: pd.DataFrame,
    outdir: Path,
) -> None:

    configure_style()


    required = {
        "n",
        "p",
        "reps",
        "failures",
        "mean_runtime_sec",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    expected = {
        (n, p)
        for n in N_LEVELS
        for p in P_LEVELS
    }

    observed = set(
        map(
            tuple,
            df[["n", "p"]].itertuples(
                index=False,
                name=None,
            ),
        )
    )

    if expected - observed:
        raise ValueError(
            f"Missing runtime cells: "
            f"{sorted(expected - observed)}"
        )

    if (df["reps"] < 30).any():
        raise ValueError(
            "At least one runtime cell has fewer than 30 replications."
        )

    if (df["failures"] > 0).any():
        raise ValueError(
            "At least one runtime cell contains failures."
        )

    fig, ax = plt.subplots(
        figsize=(4.85, 3.25)
    )

    # Equally spaced categorical positions for the four sample sizes.
    x_pos = np.arange(
        len(N_LEVELS),
        dtype=float,
    )

    for p in P_LEVELS:

        d = (
            df[df["p"] == p]
            .sort_values("n")
        )

        ax.plot(
            x_pos,
            d["mean_runtime_sec"].to_numpy(),
            color=COLORS[p],
            marker=MARKERS[p],
            markerfacecolor="white",
            markeredgewidth=0.8,
            label=rf"$p_n={p}$",
        )

    # Logarithmic y-axis because the runtimes span more than two orders
    # of magnitude. Minor ticks are removed for visual consistency.
    ax.set_yscale("log")

    ax.set_xlim(
        -0.20,
        len(N_LEVELS) - 0.80,
    )

    ax.set_ylim(
        7.5,
        3000,
    )

    ax.set_xticks(
        x_pos
    )

    ax.set_xticklabels(
        [str(n) for n in N_LEVELS]
    )

    # Use only a small number of major ticks.
    ax.set_yticks([
        10,
        30,
        100,
        300,
        1000,
        3000,
    ])

    ax.yaxis.set_major_formatter(
        ScalarFormatter()
    )

    ax.ticklabel_format(
        axis="y",
        style="plain",
    )

    # Remove minor ticks completely.
    ax.yaxis.set_minor_locator(
        NullLocator()
    )

    ax.xaxis.set_minor_locator(
        NullLocator()
    )

    ax.set_xlabel(
        r"Sample size $n$"
    )

    ax.set_ylabel(
        "Average running time (s)"
    )

    ax.spines["top"].set_visible(
        False
    )

    ax.spines["right"].set_visible(
        False
    )

    ax.tick_params(
        axis="both",
        which="major",
        direction="out",
        pad=2,
    )

    ax.legend(
        frameon=False,
        loc="upper left",
        ncol=1,
        handlelength=1.8,
    )

    fig.subplots_adjust(
        left=0.16,
        right=0.985,
        bottom=0.16,
        top=0.98,
    )

    outdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        outdir / "runtime_scalability.pdf"
    )

    fig.savefig(
        outdir / "runtime_scalability.png",
        dpi=600,
    )

    plt.close(fig)

    print(
        f"Saved to {outdir}"
    )

