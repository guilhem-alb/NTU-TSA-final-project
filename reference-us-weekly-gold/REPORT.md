# Weekly Gold Returns: Does Co-movement Help Forecast Next Week?

**Time Series Analytics | U.S. weekly data, 2012–2025**

## Executive summary

Gold and U.S. equities did not move together in the same way throughout the sample. The same-week correlation of GLD with the S&P 500 moved from **−0.127** in 2012–2018 to **+0.226** in 2019–2025. Deleting any one year did not erase the raw sign change. After controlling for same-week dollar and real-yield movements, however, the estimated change was smaller and uncertain. Gold-mining stocks remained strongly related to gold within the same week, but their one-week lead weakened. WTI and Brent also carried some same-week information, yet neither improved one-week-ahead forecasts enough to beat a zero-return baseline. This study distinguishes **simultaneous co-movement**, **changes in relationships over time**, and **genuine forecasting information**.

## 1. Question, inputs, and evaluation design

1. What transformation makes weekly gold prices suitable for time-series modeling? After differencing, what structure remains in returns and volatility?
2. Do other markets have stable contemporaneous or lead-lag relationships with gold?
3. After checking model orders and residuals, do their lagged observations improve one-week-ahead prediction?

| Series | Weekly input | Role in the analysis |
|---|---|---|
| GLD (SPDR Gold Shares) | Adjusted-close log return, percentage points | Forecast target and proxy for dollar-denominated gold exposure; not an official spot fixing |
| GDX (VanEck Gold Miners ETF) | Adjusted-close log return, percentage points | Gold-linked equities; also exposed to operational and broad-market risks |
| SLV (iShares Silver Trust) | Adjusted-close log return, percentage points | A second precious-metal exposure, used to test whether metals behave alike |
| DXY (ICE U.S. Dollar Index) | Index log change, percentage points | Dollar strength against a currency basket, not a bilateral rate |
| TIPS | 10-year Treasury par real-yield change, basis points | Proxy for changes in the opportunity cost of holding a non-yielding asset, not a bond ETF return |
| S&P 500 | Price-index log return, percentage points | Broad equity performance, excluding reinvested dividends |
| WTI (CL=F) | Near-month futures log return, percentage points | Primary oil benchmark and test of incremental energy-market information |
| Brent (BZ=F) | Near-month futures log return, percentage points | Alternative oil benchmark; not an independent replicate of WTI |

This is a newly assembled U.S. weekly panel, not a resampling of the original Kaggle file. For the change in research question, the checks on the original data, and an assessment of how limited the insights are, see [Dataset Choice and Limits](DATASET_CHOICE_AND_LIMITS.md).

The last common trading date of the four core exchange-traded series defines each week. If the corresponding dollar, real-rate, or oil observation is missing, use the latest already-available quote within three calendar days and retain its source date. The negative daily WTI close on April 20, 2020, was not a sampled weekly endpoint; all weekly oil closes used for the log are strictly positive. The [data dictionary](data/README.md) explains alignment, units, providers, and near-month rollover limitations.

Use 365 weeks in **2012–2018** for transformation checks, order selection, and fitting, and another 365 in **2019–2025** for one-step forecasts with fixed parameters. At each origin, the latest observations and past residuals can be updated, but the model is not refitted on subsequently realized targets. The final period has already been examined during development, so this is chronological held-out evidence, not a previously untouched final replication. We do not infer identical intraday observation times from shared calendar dates.

For descriptive regressions, heteroskedasticity- and autocorrelation-consistent (HAC) intervals adjust the uncertainty estimates, not the coefficients. Block bootstrap intervals resample consecutive weeks rather than treating all weeks as independent. These tools quantify uncertainty in comparisons; neither identifies a causal effect.

## 2. Transformation and univariate diagnosis

The log puts price changes on a proportional scale; it does not make the price stationary. ADF takes a unit root as its null; KPSS takes stationarity around the specified deterministic terms as its null.

| GLD training series | ADF p-value | KPSS p-value |
|---|---:|---:|
| Price level, with intercept and trend | 0.703 | ≤0.01 |
| Log-price level, with intercept and trend | 0.662 | ≤0.01 |
| First log difference, with intercept | <0.001 | ≥0.10 |

Thus the analysis uses the first difference of log prices and indices. The real yield is already in percentage terms and can be negative, so it is differenced directly and expressed in basis points. For WTI and Brent, the level ADF p-values on log prices are 0.751 and 0.881; KPSS rejects trend stationarity at the displayed 0.01 bound. After log differencing, both ADF p-values are below 0.001 and KPSS p-values reach the displayed 0.10 bound. Test decisions support the working transformation; they do not rule out breaks or time-varying variance.

![Weekly prices, returns, ACF, and PACF](results/weekly_diagnostics.png)

**Figure 1.** GLD training series. The lag-1 ACF falls from **0.984** for log price to **0.073** for weekly returns. At lag 52, the return ACF is **−0.016**. The ACF and PACF show no clear low-order cutoff; the EACF's p = 0 row stays inside its screening band for q = 0–6. That makes a zero-order return model a reasonable starting point, not a proof of white noise.

![ACF diagnostics for all eight weekly inputs](results/weekly_all_acf.png)

**Figure 2.** ACFs for all eight transformed inputs; the dashed line marks lag 52. GLD returns show no clear mean autocorrelation (Ljung–Box lag 20 p = 0.699), but squared returns do (p ≈ 2.85 × 10⁻⁸; ARCH(5) p ≈ 3.09 × 10⁻⁷). Return direction and return variability need not have the same memory. See the [eight-series diagnostics](results/all_series_acf.csv) and [univariate order table](results/all_series_univariate_orders.csv).

### ARIMA and SARIMA

Compare low-order ARMA models on returns, with and without drift, and candidates with one seasonal AR or MA term at period 52. These correspond to models with d = 1 for log price and no seasonal differencing. Use the same conditional likelihood and discard the same first 55 weeks for comparisons.

| Criterion | Model for GLD log price | AIC | BIC | Held-out MAE |
|---|---|---:|---:|---:|
| Minimum AIC | ARIMA(2,1,0), no drift | 1306.88 | 1318.09 | 1.613 |
| Minimum BIC | ARIMA(0,1,0), no drift | 1313.68 | 1317.41 | **1.586** |
| Best seasonal candidate by BIC | SARIMA(0,1,0) × (1,0,0)₅₂, no drift | 1315.58 | 1323.05 | 1.586 |

MAE is measured in weekly return percentage points. The seasonal candidate rounds to the same value but is about 0.0003 worse. Lag-20 residual Ljung–Box p-values are 0.927 for ARIMA(2,1,0) and 0.348 for the no-drift random walk on the common conditional sample. We use the random walk as the benchmark: forecast last week's price, equivalently next week's return of zero. For oil itself, both criteria select MA(1) on WTI returns. BIC selects AR(1) for Brent returns; AIC includes a seasonal MA term that does not improve held-out Brent forecasts. Oil's own dynamics do not imply predictive value for gold.

## 3. Multivariate identification and forecast comparison

The **CCM** is a separate cross-correlation matrix at each lag: diagonal entries describe a series' own persistence and off-diagonal entries describe cross-series timing. The **ECCM** extends this screening to a table of joint p-values over tentative AR/MA orders. The Python implementation follows [Tiao and Tsay](https://doi.org/10.1080/07350015.1983.10509323) and the [MTS documentation](https://cran.r-project.org/web/packages/MTS/MTS.pdf#page=17). It passes a simulated VAR check and an EACF row check; it was not compared cell by cell with the R package. Tables at maximum MA lags 6 and 11 serve as a sensitivity check.

![Extended cross-correlation screens](results/eccm_screen.png)

**Figure 3.** ECCM screens for several variable groups. For the six-variable core, the (0,0) p-values were 0.0002 and 0.0029 under the two settings, while (1,0) gave 0.316 and 0.439. This makes VAR(1) worth checking, but does not uniquely identify an order. A larger p-value in a high-order cell is not evidence of better forecasts.

**Ordinary VAR:** Compare p = 0–6 on training data within each variable group. **Restricted VARIMA:** On differenced inputs, compare p = 0–3 and q = 0–2 (d = 1 in transformed levels). Each AR lag has a free coefficient matrix. Each MA lag uses a common scalar times the identity, retaining a full covariance matrix for simultaneous innovations. For each trial MA vector, apply the inverse MA filter to both the response and the design, estimate the regression, and minimize concentrated conditional Gaussian loss. Use the same 353 training rows after a 12-week burn-in and count all estimated parameters, including the innovation covariance. Screen for stability and invertibility. AIC/BIC are compared within the same likelihood and variable set, not across systems of different dimensions. Check VAR residuals with the adjusted multivariate Portmanteau statistic; for restricted MA models inspect residual CCM rather than reusing an ordinary VAR reference distribution.

| System | VAR p: AIC / BIC | Restricted grid (p,q): AIC / BIC | Fixed VAR(1) held-out MAE | VAR(1) Portmanteau p |
|---|---:|---:|---:|---:|
| Six-variable core | 1 / 0 | (1,2) / (0,0) | 1.631 | 0.081 |
| Add WTI | 0 / 0 | (0,2) / (0,0) | 1.627 | 0.022 |
| Add Brent | 0 / 0 | (0,2) / (0,0) | 1.626 | 0.028 |
| Add both | 0 / 0 | (0,2) / (0,0) | 1.626 | 0.003 |
| Zero return | N/A | N/A | **1.586** | N/A |

The fixed VAR(1) rows isolate the effect of adding inputs on the same forecast dates; they do not claim each VAR(1) adequately describes a whole system. The small oil-related MAE reductions versus the six-variable VAR(1) all have paired block intervals covering zero. Higher orders pass the lag-12 Portmanteau check for individual oil branches (p = 3 for WTI, p = 4 for Brent), but the held-out MAEs are worse: **1.678 and 1.674**. Both oils together fail that diagnostic at all tested ordinary VAR orders. The restricted VARIMA(0,1,2) selected by AIC with oil gives MAE about 1.601–1.602; the six-variable restricted AIC selection gives 1.634 (paired MAE difference vs. zero: +0.048, 95% block interval [+0.003, +0.093]). A high-order metals-only fit close to the MA invertibility boundary gives MAE 4.973, illustrating why in-sample fit alone is not decisive.

A BIC choice of zero dynamic lags means the fit gain did not pay for the additional parameters, not that the full system was proven to be temporally independent. A residual check and held-out forecasting answer different questions. **For mean forecasting in this study, keep the zero-return benchmark; use the multivariate fits to diagnose structure.** See the [restricted grid](results/VARMA_grid.csv), [oil model comparison](results/oil_VAR_increment.csv), [residual order grid](results/oil_VAR_residual_grid.csv), and [matched forecasts](results/oil_VAR_forecasts.csv).

## 4. What the multivariate analysis revealed

### 4.1 The gold–equity sign switch is weaker after conditioning

| Same-week GLD slope on the S&P 500 | 2012–2018 | 2019–2025 | Difference, HAC 95% interval |
|---|---:|---:|---:|
| Equity only | −0.147 | +0.183 | +0.329 [+0.137, +0.522] |
| Control for same-week DXY and real-yield changes | −0.108 | −0.009 | +0.098 [−0.062, +0.259] |
| Add GDX and SLV as a sensitivity check | −0.156 | −0.134 | +0.023 [−0.058, +0.103] |

The unadjusted correlation changes by +0.353 (13-week block interval [+0.121, +0.554]). Leaving out any single calendar year preserves the raw slope signs. After controlling for the dollar and real yield, the slope difference is smaller and the interval covers zero. A shift in common exposures is one possible interpretation, but the same-week controls cannot establish a causal mechanism or be treated as advance predictors. [Slope estimates](results/gold_equity_sensitivity.csv) and [leave-one-year-out results](results/equity_leave_one_year.csv).

### 4.2 Same-week co-movement is not a stable lead

| Other series | Same-week correlation: early → late | Other series leads GLD one week: early → late |
|---|---:|---:|
| GDX | +0.801 → +0.820 | +0.156 → −0.026 |
| SLV | +0.820 → +0.776 | +0.114 → −0.112 |
| DXY | −0.499 → −0.469 | +0.003 → +0.082 |
| TIPS change | −0.414 → −0.389 | −0.054 → +0.034 |
| S&P 500 | −0.127 → +0.226 | +0.036 → −0.141 |
| WTI | +0.038 → +0.155 | −0.014 → −0.142 |
| Brent | +0.042 → +0.128 | −0.033 → −0.102 |

![Trailing same-week correlations and one-week lead correlations](results/weekly_cross_relationships.png)

**Figure 4.** Trailing 52-week same-week correlations (top) and the early/late one-week lead correlations of the original variables (bottom). The rolling windows overlap and are descriptive. The table adds the two oil series using the same weeks and definition.

The GDX lead coefficient from the six-variable gold equation is about +0.107 in training (HAC p = 0.011, within-equation FDR-adjusted p = 0.054). In the later period, a descriptive refit yields +0.073, with adjusted p = 0.384. High and fairly stable same-week mining exposure is compatible with an unstable lead. A levels check also failed to replicate: Engle–Granger p for GLD–GDX is 0.008 in training and 0.368 later. The training-based error-correction model produces held-out gold MAE 2.992 and is not selected.

### 4.3 Oil: the same-week component survives, the apparent lead does not

In the later sample, after removing the movements explained by past observations in separate VAR(1) descriptive fits, the same-week innovation correlations are **+0.18 with WTI and +0.15 with Brent**. Their one-week innovation leads are both about **−0.02**. This does not prove that the lead is exactly zero: the oil VAR(1) system residuals fail the joint check. A later-period oil lag coefficient has a nominal HAC p = 0.049 for WTI but 0.396 when Brent is used instead, and the matched forecasts do not improve on zero. This is not credible evidence of a reusable oil lead.

Changing from weekly to overlapping 4-week or 13-week cumulative returns also changes the descriptive same-window comparison. The later WTI correlation goes +0.16 → −0.02 → −0.14; Brent goes +0.13 → approximately zero → −0.18. The longer-window intervals are wide. These sums mix frequencies and are not equivalent to isolating the 26–52-week band in the [advanced appendix](APPENDIX.md). None of these contemporaneous comparisons uses next-week gold as a forecast target. See the [oil lag checks](results/oil_lag_checks.csv), [innovation correlations](results/oil_innovations.csv), and [horizon comparison](results/oil_horizon_correlations.csv).

## 5. Interpretation and presentation

**Conclusion:** Cross-market relationships are real descriptive features of these weekly data, but they provide no reliable incremental one-week-ahead mean forecast in the tested models. The most informative result is the distinction between the equity sign switch, its smaller conditional counterpart, and the absence of an out-of-sample prediction gain. Oil is a matched model comparison, not a separate event narrative.

Limitations: GLD is a proxy for dollar gold exposure. The two date ranges are an analysis split, not a formally estimated structural break. The assets and oil series have different trading and product characteristics. Contemporaneous controls are descriptive; alternative predictors or models are not ruled out. The GARCH and time-frequency extensions remain in the [appendix](APPENDIX.md). The [matched RNN/LSTM rollout](NEURAL_ROLLOUT.md) provides a short forecasting comparison without replacing the classical TSA evidence.

A separate [macro and Bitcoin extension](MACRO_AND_BITCOIN.md) aligns CPI to release dates and checks the additional predictors on a common shorter training period. It does not change the core conclusion. A separate [multi-week rollout](MULTI_WEEK_ROLLOUT.md) compares fixed and walk-forward fits at 1, 4, and 13 weeks; at longer horizons, fitted historical drift is a stronger benchmark than zero return.

For delivery, use the [three-person presentation plan](PRESENTATION_PLAN.md); the core story does not require any advanced appendix slides.
