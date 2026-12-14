# Weekly Gold Returns: Co-movement or Forecasting Information?

> **Team: please read [TEAM_NOTE.md](TEAM_NOTE.md) first.** This folder is an AI-generated first draft for reference, not our agreed direction. The note explains the background, why it uses a U.S. weekly panel instead of the [Kaggle dataset](https://www.kaggle.com/datasets/somyaagarwal69/gold-forecasting), and that it has not produced a strong insight yet. Data snapshots and forecast files are not committed; see the note for how to get or rebuild them.

Consolidated all-English Time Series Analytics project. The release was rebuilt from fixed inputs, with the extended VARIMA and time-frequency comparisons rerun where the dataset had outgrown the earlier results.

| Start here | Use it for |
|---|---|
| [notebooks/gold_weekly_tsa.ipynb](notebooks/gold_weekly_tsa.ipynb) | Step-by-step notebook of the core analysis (data, ARIMA, co-movement, VAR) with outputs |
| [REPORT.md](REPORT.md) | The complete analysis, in the order used for the talk |
| [PRESENTATION_PLAN.md](PRESENTATION_PLAN.md) | Four parts for team members to claim and develop, for the 18-minute slot |
| [ANALYSIS_COVERAGE.md](ANALYSIS_COVERAGE.md) | Which data and dates each experiment uses; which models were rerun |
| [Generated scorecard](results/release_scorecard.csv) | Verified numbers, grouped by the 365-week or 353-origin comparison |
| [DATASET_CHOICE_AND_LIMITS.md](DATASET_CHOICE_AND_LIMITS.md) | Original Kaggle comparison and what the results can and cannot support |
| [APPENDIX.md](APPENDIX.md) | Technical index and supporting analyses, not a second main report |

**Takeaway:** Cross-market co-movement is clearer than cross-market forecasting information. At longer horizons, changing the benchmark alters how a model's apparent improvement should be interpreted. The RNN near-constant check and the WPD error-availability check illustrate why a score alone is not enough.

## Reproduce the analysis

Use Python 3.11 or newer. Open a terminal in the extracted directory:

```bash
python -m venv .venv
source .venv/bin/activate
# On Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python run.py
```

The data snapshots are shared privately as `reference-us-weekly-gold_data.zip` (unzip it here so the files land in `data/`). Without the ZIP, run `python src/fetch_data.py` then `python src/build_oil_input.py` and `python src/build_macro_input.py` first. Provider downloads may be rate-limited or revised, so a freshly downloaded panel need not match the snapshot exactly. The fetch scripts do not overwrite the snapshots by default.

| Path | Purpose |
|---|---|
| [src/diagnostics.py](src/diagnostics.py) | Weekly alignment checks, stationarity, ACF/PACF, ARIMA/SARIMA, and ordinary VAR |
| [src/orders.py](src/orders.py) | EACF, CCM/ECCM, and comparable restricted VARMA order grids |
| [src/oil_tsa.py](src/oil_tsa.py) | Matched oil forecasts, residual tests, lead-lag checks, and horizon comparisons |
| [src/relationships.py](src/relationships.py) | Same-week and lagged associations, HAC inference, and year-by-year sensitivity |
| [src/robustness.py](src/robustness.py) | Error correction and conditional volatility |
| [src/recurrent.py](src/recurrent.py), [src/spectrum.py](src/spectrum.py) | RNN/LSTM and FFT/STFT extensions |
| [src/wavelet.py](src/wavelet.py), [src/wavelet_all.py](src/wavelet_all.py) | Pairwise and conditional Morlet analysis |
| [src/macro_btc_tsa.py](src/macro_btc_tsa.py) | Matched macro and Bitcoin forecasting extension |
| [src/rollout.py](src/rollout.py) | Recursive 1-, 4-, and 13-week forecasts with fixed or sequentially updated fits |
| [src/neural_rollout.py](src/neural_rollout.py) | Direct and recursive RNN/LSTM with matched test origins, macro/BTC increments, and constant-output checks |
| [src/expanded_panel_checks.py](src/expanded_panel_checks.py) | Reruns VARIMA and time-frequency checks after adding the macro/BTC block |
| [src/release_scorecard.py](src/release_scorecard.py) | Produces the canonical scorecard directly from saved model outputs |
| [tests/check_outputs.py](tests/check_outputs.py) | Output checks: split, timing, target alignment, and model grids |
| [results/](results/) | Figures, logs, fitted-model summaries, and forecast outputs |

This is a GitHub-ready folder, not a published repository. Before sharing publicly, leave out provider-derived input snapshots and detailed forecasts that contain the realized returns. The input files and such forecast outputs are ignored by Git. The private package includes them so the team can reproduce the report without re-downloading the data.
