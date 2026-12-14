"""Component-plus-residual plots with linear and cubic spline fits."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plots.typography import configure_typography, label_panels
import numpy as np, pandas as pd
from sklearn.preprocessing import SplineTransformer
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, default=Path(__file__).parent / 'data/model_data.csv')
    p.add_argument('--out', type=Path, default=Path(__file__).resolve().parent / 'results')
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(a.data)
    cols = ['SO2', 'NO2', 'CO', 'O3', 'PRES', 'DEWP', 'WSPM', 'RAIN', 'TEMP']
    labels = ['$\\log(1+\\mathrm{SO}_2)$', '$\\log(1+\\mathrm{NO}_2)$', '$\\log(1+\\mathrm{CO})$', '$\\log(1+\\mathrm{O}_3)$', 'Pressure (hPa)', 'Dew point (°C)', 'Wind speed (m/s)', 'Rainfall (mm)', 'Temperature (°C)']
    x = df[cols].to_numpy()
    y = df['PM2.5'].to_numpy()
    n = len(y)
    xs = (x - x.mean(0)) / x.std(0)
    t = np.linspace(0, 1, n)
    base = np.column_stack([np.ones(n), t, xs])
    bl = np.linalg.lstsq(base, y, rcond=None)[0]
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False})
    configure_typography(9.2)
    fig, axes = plt.subplots(3, 3, figsize=(9.2, 7.7))
    records = []
    for j, (ax, c, lab) in enumerate(zip(axes.flat, cols, labels)):
        xx = xs[:, j:j + 1]
        s = SplineTransformer(n_knots=4, degree=3, include_bias=False, knots='uniform' if c == 'RAIN' else 'quantile', extrapolation='constant')
        b = s.fit_transform(xx)
        other = np.delete(base, j + 2, axis=1)
        design = np.column_stack([other, b])
        coef = np.linalg.lstsq(design, y, rcond=None)[0]
        f = b @ coef[-b.shape[1]:]
        r = y - design @ coef
        g = np.linspace(x[:, j].min(), np.quantile(x[:, j], 0.99) if c == 'RAIN' else x[:, j].max(), 200)
        fg = s.transform(((g - x[:, j].mean()) / x[:, j].std())[:, None]) @ coef[-b.shape[1]:] - f.mean()
        fl = (g - x[:, j].mean()) / x[:, j].std() * bl[j + 2]
        pr = r + f - f.mean()
        shown = x[:, j] <= g[-1] if c == 'RAIN' else np.ones(n, dtype=bool)
        ax.scatter(x[shown, j], pr[shown], s=5, c='0.50', alpha=0.22, linewidths=0, rasterized=True)
        ax.plot(g, fl, ls='--', color='0.35', lw=1.2, label='Linear fit')
        ax.plot(g, fg, color='#194f78', lw=1.65, label='Cubic spline')
        ax.axhline(0, color='0.8', lw=0.5)
        ax.set_xlabel(lab)
        ax.set_title(c, loc='center')
        if c == 'RAIN':
            ax.set_xlim(-0.035, g[-1] * 1.025)
            ax.text(0.97, 0.94, '0–99th percentile', transform=ax.transAxes, ha='right', va='top', fontsize=8.5 * 9.2 / 7.25, color='0.35')
        if j % 3 == 0:
            ax.set_ylabel('Partial residual / effect')
        dif = f - f.mean() - xx[:, 0] * bl[j + 2]
        records.append({'variable': c, 'rms_departure': np.sqrt(np.mean(dif ** 2)), 'linear_coef_per_sd': bl[j + 2], 'spline_rmse': np.sqrt(np.mean(r ** 2))})
    handles, legend = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, legend, loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
    label_panels(axes)
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=1.2, w_pad=1.2)
    fig.savefig(a.out / 'partial_relationships.png', dpi=600, bbox_inches='tight')
    fig.savefig(a.out / 'partial_relationships.pdf', bbox_inches='tight')
    plt.close(fig)
    pd.DataFrame(records).to_csv(a.out / 'relationship_summary.csv', index=False)
    print(pd.DataFrame(records).to_string(index=False))
if __name__ == '__main__':
    main()
