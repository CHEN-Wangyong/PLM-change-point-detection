# Beijing air quality application

Data preparation, estimation, testing and visualisation for the Beijing air quality application.

## Reproduce the analysis

From the repository root, install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python application_beijing/reproduce.py --jobs 2
```

On Windows, activate the environment with `.venv\Scripts\activate` instead. Use `--jobs 1` to run the cross-validation folds sequentially. To start from the supplied daily data rather than the original hourly archive:

```bash
python application_beijing/reproduce.py --prepared --jobs 2
```

To regenerate the figures after running the analysis:

```bash
python application_beijing/plot_relationships.py --data application_beijing/results/model_data.csv --out application_beijing/results
python application_beijing/plot_cusum.py --out application_beijing/results
```

The plotting scripts use the shared `plots/typography.py` settings (TeX Gyre TermesX, Computer Modern, 600 dpi PNG; A–I panel labels for the partial residual figure).

## Data and model

Chen, S. (2017). Beijing Multi-Site Air Quality [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5RK5G. The original archive is distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Eight sites: Aotizhongxin, Dongsi, Guanyuan, Gucheng, Nongzhanguan, Tiantan, Wanliu and Wanshouxigong. A station-day is retained if at least 12 hourly records are complete across all ten selected variables. Daily regional averages are equally weighted over the eligible sites, with at least six sites required. The longest consecutive complete daily interval is retained: 21 February 2014 to 28 February 2017 (1,104 days). The five pollutant concentrations are log(1+x) transformed after aggregation. The supplied `data/model_data.csv` already contains these transformed values.

Response: log(1+PM2.5). Linear covariates: log(1+SO2), log(1+NO2), log(1+CO), log(1+O3), pressure, dew point, wind speed and daily mean hourly precipitation. Nonparametric covariate: temperature. The response and linear covariates are standardized over the sample; temperature is rescaled to [0,1]. Six cubic B-splines, five buffered blocked CV folds, trimming 0.15, 2,000 Gaussian multiplier replications (seed 9317). The spline objective is solved by an affine candidate with KKT verification or by an equivalent epigraph quadratic program (CasADi/IPOPT). The Lasso, precision estimation and bootstrap routines are imported from `semiparametric/src/score_core.py`.

## Files

- `data.py`: original hourly data aggregation.
- `spline_solver.py`: penalized spline path optimization.
- `run_analysis.py`: estimation, test and change-point location.
- `plot_relationships.py`: component-plus-residual plots, controlling for the remaining linear covariates and a linear time trend.
- `plot_cusum.py`: standardized maximum CUSUM process.
- `results/`: model data, CV criteria, optimizer status, test summary, CUSUM coordinates and both figures in PDF and PNG formats.

## Reference output

`n=1104`, `p=8`, `T=2.3898543327`, `critical=1.6797712509`, `pvalue=1/2001`, `khat=472`. The first day of the estimated second segment is 8 June 2015 (the first segment ends on 7 June 2015).

The data are distributed under CC BY 4.0; see `data/README.md`. The research code license is in the repository root.
