# Presentation Plan: Claim a Part, Then Go Deeper

**Core question:** If a market moves with gold, does it give useful information *before* next week's gold return is known?

**Course format:** 18-minute presentation and 3 minutes of Q&A. Every member presents and states their own contribution in English. The professor asks us to explain:

1. how we preprocessed and curated the data
2. which (multivariate) methods we used, and why
3. the objectives of the analysis
4. our own critical commentary on the results, and the non-trivial insights

## How to use this plan

The current material is an **AI-generated first pass** (see [TEAM_NOTE.md](TEAM_NOTE.md)). The four parts below follow the [report](REPORT.md). Each person claims one part, checks the existing work, and then goes deeper using the ideas listed, or their own. If we have fewer than four people, merge Parts C and D. If we have more, split Part D.

| Part | Topic | Owner | Suggested time |
|---|---|---|---|
| A | Data, preprocessing and univariate models | *TBD* | 4 min |
| B | Co-movement and lead–lag relationships | *TBD* | 4.5 min |
| C | Multivariate forecasting: VAR/VARIMA and benchmarks | *TBD* | 4.5 min |
| D | Longer horizons and advanced methods | *TBD* | 3.5 min |
| — | Opening, takeaway and contributions (shared) | All | 1.5 min |

Write your name in the Owner column when you claim a part.

---

## Part A: Data, preprocessing and univariate models

**Covers requirement 1 (preprocessing) and sets up the objective.**

- **Already done:** dataset switch rationale; weekly alignment of eight series; log returns; ADF/KPSS tests; ACF/PACF/EACF; ARIMA/SARIMA selection. The no-drift random walk (forecast: next week's return = 0) is chosen as the benchmark.
- **Key files:** [notebook §1–3](notebooks/gold_weekly_tsa.ipynb), [REPORT.md §1–2](REPORT.md), [DATASET_CHOICE_AND_LIMITS.md](DATASET_CHOICE_AND_LIMITS.md), [data/README.md](data/README.md), `src/diagnostics.py`, `results/weekly_diagnostics.png`, `results/weekly_all_acf.png`
- **Ideas to go deeper:**
  - Test for structural breaks (e.g., Chow or Bai–Perron), rather than assuming the 2018/2019 split.
  - Show volatility clustering more clearly (squared returns, a GARCH fit; see [APPENDIX.md](APPENDIX.md)) and discuss what it means for the forecast intervals.
  - Do a sensitivity check of the alignment rules (e.g., Wednesday vs. Friday week endings) to see whether the results change.
- **Critical-commentary angle:** what GLD can and cannot represent; data-provider and timing limits.

## Part B: Co-movement and lead–lag relationships

**Covers the descriptive multivariate analysis, and is currently our best candidate for a non-trivial insight.**

- **Already done:** same-week and one-week-lead correlations for all series. The gold–S&P 500 sign switch (−0.13 → +0.23) mostly disappears after controlling for the dollar and real yields. GDX's lead weakens over time. Oil innovation correlations are also computed.
- **Key files:** [notebook §4](notebooks/gold_weekly_tsa.ipynb), [REPORT.md §4](REPORT.md), `src/relationships.py`, `src/oil_tsa.py`, `results/weekly_cross_relationships.png`, `results/gold_equity_sensitivity.csv`
- **Ideas to go deeper:**
  - Explain *when* the gold–equity relationship changed: rolling-window or event-based analysis (2020 COVID shock, 2022 rate hikes).
  - Try a time-varying model (rolling VAR, or a DCC-GARCH correlation) instead of a two-period split.
  - Run Granger causality tests with proper multiple-testing control, and present them as a clear table.
- **Critical-commentary angle:** the difference between correlation, conditional association and causation.

## Part C: Multivariate forecasting with VAR/VARIMA

**Covers requirement 2 (which multivariate methods, and why).**

- **Already done:** CCM/ECCM order screening; VAR and restricted VARIMA order selection; oil-added models; macro/Bitcoin extension. None of them beats the zero-return benchmark on 365 test weeks.
- **Key files:** [notebook §5](notebooks/gold_weekly_tsa.ipynb), [REPORT.md §3](REPORT.md), [MACRO_AND_BITCOIN.md](MACRO_AND_BITCOIN.md), `src/orders.py`, `src/oil_tsa.py`, `src/macro_btc_tsa.py`, `results/eccm_screen.png`, `results/release_scorecard.csv`
- **Ideas to go deeper:**
  - Add formal forecast comparison tests (Diebold–Mariano) next to the block-bootstrap intervals.
  - Compare against standard R tools (e.g., the `MTS` package) to cross-check our Python VARMA results.
  - Evaluate direction accuracy or forecast intervals, not only MAE. A model can fail on MAE but still help with risk.
  - Impulse response and forecast-error variance decomposition: they describe the system even when point forecasts do not improve.
- **Critical-commentary angle:** why a good in-sample fit does not guarantee out-of-sample gains, and why the benchmark matters.

## Part D: Longer horizons and advanced methods

**Shows the methods beyond the classical toolbox, with an honest evaluation.**

- **Already done:** recursive 1-, 4- and 13-week rollouts with fixed, expanding and rolling fits; RNN/LSTM with a constant-output check; wavelet packet decomposition (WPD) with residual ARIMA; FFT/STFT and wavelet coherence (descriptive only).
- **Key files:** [MULTI_WEEK_ROLLOUT.md](MULTI_WEEK_ROLLOUT.md), [NEURAL_ROLLOUT.md](NEURAL_ROLLOUT.md), [WPD_AND_RESIDUAL_ARIMA.md](WPD_AND_RESIDUAL_ARIMA.md), [APPENDIX.md](APPENDIX.md), `src/rollout.py`, `src/neural_rollout.py`, `src/wpd_residual.py`
- **Ideas to go deeper:**
  - Find out whether the RNN/LSTM 13-week gain is real: several random seeds, a significance test, and a check against the rolling mean.
  - Choose one time–frequency method (wavelet coherence is the most visual) and interpret one clear finding, instead of showing all of them.
  - Discuss whether long-horizon gains just reflect the historical upward drift of gold.
- **Critical-commentary angle:** more complex models vs. stronger simple benchmarks; the risk of finding patterns by trying many models.

---

## Shared opening and closing

- **Opening (all, ~30 s):** state the research question and why we chose a weekly dollar gold panel.
- **Closing (all, ~1 min):** one-sentence takeaway from each part, the main limitations, and each person's contribution in one sentence.
- **Handoffs:** A → B: "Now that the data are stationary, do these markets move together?" B → C: "Moving together is not the same as predicting. Let us test forecasts." C → D: "What about longer horizons and more flexible models?"

## Backup for Q&A

- *Why not the Kaggle dataset?* → [TEAM_NOTE.md](TEAM_NOTE.md), [DATASET_CHOICE_AND_LIMITS.md](DATASET_CHOICE_AND_LIMITS.md)
- *Is the test period truly unseen?* → No. It was examined during development; say so openly.
- *Which number should I quote?* → Use [results/release_scorecard.csv](results/release_scorecard.csv), and say whether it is a 365-week one-step or a 353-origin multi-week result.
