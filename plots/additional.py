from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from .typography import configure_typography, label_panels

SIGNALS_ALL = [0., 2., 3., 4., 5., 6., 7., 8.]
SIGNALS_ALT = SIGNALS_ALL[1:]
SCENARIOS = ["S1", "S2", "S3"]
NS = [150, 200, 300, 400]
TAUS = [0.25, 0.50, 0.75]
COLORS4 = ["#3C5488", "#E64B35", "#00A087", "#4DBBD5"]
MARKERS4 = ["o", "s", "^", "D"]

def configure_style() -> None:
    plt.rcParams.update({
        "axes.linewidth": 0.75,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "lines.linewidth": 1.25,
        "lines.markersize": 3.8,
    })
    configure_typography()


def plot_robustness(es: pd.DataFrame, ds: pd.DataFrame, outdir: Path) -> None:
    configure_style()
    baseline = es[es.error_family == "t5"]
    normal = es[es.error_family == "normal"]
    t3 = es[es.error_family == "t3"]
    contam = es[es.error_family == "contaminated_normal"]
    rho0 = ds[ds.rho_x == 0.]
    rho60 = ds[ds.rho_x == .60]

    # Use equally spaced categorical positions: 0 and 2 are adjacent.
    x = np.arange(len(SIGNALS_ALL))

    fig, axes = plt.subplots(1, 2, figsize=(7.25, 2.85), sharey=False)

    # Error distribution
    ax = axes[0]
    error_series = [
        ("Normal", normal, COLORS4[0], MARKERS4[0]),
        (r"$t_5$", baseline, COLORS4[1], MARKERS4[1]),
        (r"$t_3$", t3, COLORS4[2], MARKERS4[2]),
        ("Contaminated normal", contam, COLORS4[3], MARKERS4[3]),
    ]
    for label, d, color, marker in error_series:
        d = d[d["C_delta"].isin(SIGNALS_ALL)].sort_values("C_delta")
        ax.plot(x, d["rejection"].to_numpy(), color=color, marker=marker,
                markerfacecolor="white", markeredgewidth=0.8, label=label)
    ax.axhline(0.05, color="#8F8F8F", lw=0.75, ls=(0, (3, 2)))
    ax.set_title("Error distribution")
    ax.set_xlim(-0.3, len(SIGNALS_ALL)-0.7)
    ax.set_ylim(0, 1.02)
    ax.set_xticks(x)
    ax.set_xticklabels([str(int(v)) for v in SIGNALS_ALL])
    ax.set_yticks([0, 0.25, 0.50, 0.75, 1.00])
    ax.set_yticklabels(["0", "0.25", "0.50", "0.75", "1.00"])
    ax.set_xlabel(r"Signal strength $C_\delta$")
    ax.set_ylabel("Empirical rejection probability")
    ax.legend(frameon=False, loc="center right", bbox_to_anchor=(0.99, 0.30), handlelength=1.8)

    # Temporal dependence
    ax = axes[1]
    dep_series = [
        (r"$\rho_x=0$", rho0, COLORS4[3], MARKERS4[0]),
        (r"$\rho_x=0.35$", baseline, COLORS4[0], MARKERS4[1]),
        (r"$\rho_x=0.60$", rho60, COLORS4[1], MARKERS4[2]),
    ]
    for label, d, color, marker in dep_series:
        d = d[d["C_delta"].isin(SIGNALS_ALL)].sort_values("C_delta")
        ax.plot(x, d["rejection"].to_numpy(), color=color, marker=marker,
                markerfacecolor="white", markeredgewidth=0.8, label=label)
    ax.axhline(0.05, color="#8F8F8F", lw=0.75, ls=(0, (3, 2)))
    ax.set_title("Temporal dependence")
    ax.set_xlim(-0.3, len(SIGNALS_ALL)-0.7)
    ax.set_ylim(0, 1.02)
    ax.set_xticks(x)
    ax.set_xticklabels([str(int(v)) for v in SIGNALS_ALL])
    ax.set_yticks([0, 0.25, 0.50, 0.75, 1.00])
    ax.set_yticklabels(["0", "0.25", "0.50", "0.75", "1.00"])
    ax.set_xlabel(r"Signal strength $C_\delta$")
    ax.set_ylabel("Empirical rejection probability")
    ax.legend(frameon=False, loc="center right", bbox_to_anchor=(0.99, 0.27), handlelength=1.8)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(direction="out", pad=2, labelbottom=True, labelleft=True)

    fig.subplots_adjust(left=0.105, right=0.995, bottom=0.20, top=0.86, wspace=0.30)
    label_panels(axes)
    outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(outdir / "error_dependence_rejection.pdf")
    fig.savefig(outdir / "error_dependence_rejection.png", dpi=600)
    plt.close(fig)


def plot_localization(npdf: pd.DataFrame, loc_full: pd.DataFrame, outdir: Path) -> None:
    configure_style()
    x = np.arange(len(SIGNALS_ALT))
    fig, axes = plt.subplots(2, 3, figsize=(7.25, 5.15), sharex=False, sharey=False)

    n_colors = [COLORS4[3], COLORS4[0], COLORS4[2], COLORS4[1]]
    n_markers = ["o", "s", "^", "D"]
    tau_colors = [COLORS4[3], COLORS4[0], COLORS4[1]]
    tau_markers = ["o", "s", "^"]

    for j, sc in enumerate(SCENARIOS):
        # Top row: sample-size effect, p=100 and tau0=.5.
        ax = axes[0, j]
        for n, color, marker in zip(NS, n_colors, n_markers):
            d = npdf[(npdf["scenario"] == sc) & (npdf["p"] == 100) & (npdf["n"] == n) &
                     npdf["C_delta"].isin(SIGNALS_ALT)].sort_values("C_delta")
            ax.plot(x, d["mean_abs_tau_error"].to_numpy(), color=color, marker=marker,
                    markerfacecolor="white", markeredgewidth=0.8, label=rf"$n={n}$")
        ax.set_title(sc)
        ax.set_ylim(0, 0.125)
        ax.set_yticks([0, 0.04, 0.08, 0.12])
        ax.set_yticklabels(["0", "0.04", "0.08", "0.12"])
        ax.set_xticks(x)
        ax.set_xticklabels([str(int(v)) for v in SIGNALS_ALT])

        # Bottom row: change-location effect, n=200,p=100.
        ax = axes[1, j]
        for tau, color, marker in zip(TAUS, tau_colors, tau_markers):
            d = loc_full[(loc_full["scenario"] == sc) & np.isclose(loc_full["tau0"], tau) &
                         loc_full["C_delta"].isin(SIGNALS_ALT)].sort_values("C_delta")
            ax.plot(x, d["mean_abs_tau_error"].to_numpy(), color=color, marker=marker,
                    markerfacecolor="white", markeredgewidth=0.8, label=rf"$\tau_0={tau:.2f}$")
        ax.set_ylim(0, 0.26)
        ax.set_yticks([0, 0.05, 0.10, 0.15, 0.20, 0.25])
        ax.set_yticklabels(["0", "0.05", "0.10", "0.15", "0.20", "0.25"])
        ax.set_xticks(x)
        ax.set_xticklabels([str(int(v)) for v in SIGNALS_ALT])

    for i in range(2):
        for j in range(3):
            ax = axes[i, j]
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.tick_params(direction="out", pad=2, labelbottom=True, labelleft=True)
            ax.set_xlabel(r"Signal strength $C_\delta$")
            ax.set_ylabel("Mean absolute error")

    # Separate legends for the two rows.
    handles1, labels1 = axes[0, 0].get_legend_handles_labels()
    handles2, labels2 = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles1, labels1, ncol=4, frameon=False, loc="upper center",
               bbox_to_anchor=(0.54, 0.995), handlelength=1.7, columnspacing=1.25)
    fig.legend(handles2, labels2, ncol=3, frameon=False, loc="center",
               bbox_to_anchor=(0.54, 0.475), handlelength=1.7, columnspacing=1.5)

    fig.subplots_adjust(left=0.10, right=0.995, bottom=0.10, top=0.89, wspace=0.36, hspace=0.65)
    label_panels(axes)
    outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(outdir / "localization_performance.pdf")
    fig.savefig(outdir / "localization_performance.png", dpi=600)
    plt.close(fig)


