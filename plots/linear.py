"""Linear regression comparison figures."""
import numpy as np
import matplotlib.pyplot as plt
from .typography import label_panels
from .rejection import configure_nature_style, COLORS, MARKERS


def plot_linear(df, outdir):
    configure_nature_style()
    methods = ['Proposed', 'JBES2024', 'Liu2026_BootstrapII']
    for rejection, metric, name, labels in [
        (True, 'rejection', 'linear_rejection_size_power', ['Proposed', 'Horváth et al. test', 'Liu et al. test']),
        (False, 'mean_abs_tau_error', 'linear_mean_localization', ['Proposed', 'Horváth et al. test', 'Liu et al. test']),
    ]:
        signals = [0, 2, 3, 4, 5, 6, 7, 8] if rejection else [2, 3, 4, 5, 6, 7, 8]
        x = np.arange(len(signals))
        fig, axes = plt.subplots(2, 3, figsize=(7.25, 4.65), sharex=False, sharey=False)
        for i, n in enumerate([200, 300]):
            for j, rho in enumerate([0., .35, .60]):
                ax = axes[i, j]
                if rejection:
                    ax.axhline(.05, color='#8F8F8F', linewidth=.75, linestyle=(0, (3, 2)), zorder=0)
                for method, color, marker, label in zip(methods, COLORS.values(), MARKERS.values(), labels):
                    g = df[(df.n == n) & (df.rho_x == rho) & (df.method == method)].set_index('C_delta').reindex(signals)
                    if g[metric].isna().any():
                        raise ValueError(f'Missing comparison values for {method}, {n}, {rho}')
                    ax.plot(x, g[metric].to_numpy(), color=color, marker=marker, markerfacecolor='white', markeredgewidth=.8, label=label, clip_on=False)
                ax.set_xlim(-.30, len(signals)-.70)
                ax.set_ylim(0, 1.02 if rejection else .17)
                ticks = [0, .25, .50, .75, 1.] if rejection else [0, .05, .10, .15]
                ax.set_yticks(ticks, ['0']+[f'{v:.2f}' for v in ticks[1:]])
                ax.set_xticks(x, [str(c) for c in signals])
                ax.tick_params(direction='out', pad=2, labelbottom=True, labelleft=True)
                ax.spines[['top','right']].set_visible(False)
                if i == 0:
                    ax.set_title(rf'$\rho_x={rho:g}$', pad=5)
                if j == 0:
                    ax.text(-.197, .50, rf'$n={n}$', transform=ax.transAxes, rotation=90, ha='center', va='center', fontsize=9.5)
        handles, labels = axes[0,0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(.54,1.005), handlelength=2., columnspacing=1.5)
        fig.supxlabel(r'Signal strength $C_\delta$', y=.012, fontsize=9.5)
        fig.supylabel('Empirical rejection probability' if rejection else 'Mean absolute error', x=.030, fontsize=9.5)
        fig.subplots_adjust(left=.11, right=.995, bottom=.105, top=.91, wspace=.30, hspace=.38)
        label_panels(axes)
        fig.savefig(outdir / f'{name}.pdf')
        fig.savefig(outdir / f'{name}.png', dpi=600)
        plt.close(fig)
