# Multi-week Rollout and Walk-forward Refitting

## Question

The main report predicts one week at a time. Does forecasting over 4 or 13 weeks change the answer? The experiment separates **recursive rollout** (predicting several future observations from one origin) from **updating parameters as new weeks become available** (walk-forward refitting).

## Protocol

- We fit the initial models on the same **209 weeks in 2015–2018**, permitting the Bitcoin and release-aligned macro inputs to enter on a comparable sample. We evaluate **353 common origins** for all 1-, 4-, and 13-week forecasts. An origin must have all 13 future test-week targets within 2019–2025.
- From each origin, predict one step at a time out to 13 weeks and feed predicted values back into the system. The 4- and 13-week targets and forecasts sum the associated weekly log returns. Do not insert realized future oil, CPI, Bitcoin, or gold values during a rollout. For the restricted VARIMA, use estimated shocks from already observed weeks only, and set expected future innovations to zero. The macro VAR predicts the future inputs jointly; it does not substitute the eventual CPI releases.
- Compare **fixed coefficients**, **expanding history with a scheduled refit every four weeks**, and **a trailing 209-week window with the same refit cadence**. Between refits, start each forecast with the latest observed data and update the filtered MA residual state. Once a path starts, there is no mid-path updating. Orders are fixed across the experiment rather than reselected by later performance.
- Compare the no-drift random walk (zero cumulative return) and a simple fitted historical mean under each refitting schedule. The latter projects the trailing or expanding sample mean over the horizon and uses no cross-market inputs. This is an important baseline because a recursive VAR with an intercept can approach a nonzero forecast mean.
- Models: no-drift ARIMA(2,1,0), core six-variable VAR(1), the core restricted VARIMA(1,1,2), a WTI-extended VAR(1) and restricted VARIMA(0,1,2), and a VAR(1) with oil, CPI, yield spread, VIX, and BTC. The VARIMA orders follow the earlier candidates; they are not freshly searched. Restricted MA coefficients are common scalars multiplying the identity. Every dynamic estimation in the table completed with the stability/invertibility screen applied.
- Score cumulative-return MAE in percentage points. Errors from overlapping targets are not independent: paired intervals use 26-week circular blocks. Dates, fitted parameter cutoffs, and actual cumulative returns are checked in the package tests. The 353 common-origin one-week figures should not be mixed with the earlier 365-week table.

## Results

| Scheme / selected model | 1-week MAE | 4-week MAE | 13-week MAE |
|---|---:|---:|---:|
| Zero return at all horizons | 1.560 | 3.199 | 6.621 |
| Fixed historical mean | 1.556 | 3.176 | 6.494 |
| Fixed core restricted VARIMA | 1.587 | 3.220 | 6.536 |
| Fixed macro and BTC VAR | 1.623 | 3.208 | 6.474 |
| Expanding historical mean | 1.546 | 3.117 | 6.183 |
| Expanding core restricted VARIMA | 1.579 | 3.160 | 6.185 |
| Expanding macro and BTC VAR | 1.590 | 3.150 | 6.164 |
| Rolling 209-week historical mean | **1.542** | 3.118 | **6.102** |
| Rolling 209-week core restricted VARIMA | 1.623 | 3.347 | 6.686 |
| Rolling 209-week macro and BTC VAR | 1.630 | 3.174 | 6.161 |

At 13 weeks, some models beat zero return by point estimates. The expanding macro/BTC VAR gives 6.164, against 6.621 for zero. But its matched expanding-mean benchmark already gives 6.183: the remaining difference is only **−0.019 percentage points**, with a paired interval of **[−0.066, +0.027]**. Under the rolling-window setting the simple mean has the lowest point-estimate error at 13 weeks, **6.102**; its improvement of −0.519 versus zero has an interval of [−1.185, +0.139]. More aggressive refitting is not automatically better: rolling core VARIMA has **0.584 pp greater** 13-week MAE than the rolling mean, with a paired interval of [+0.047, +1.326]. The oil-only restricted VARIMA, not listed above, gives 6.169 with expanding fits and 6.164 with rolling fits; its full results are in the score table.

**Why does the simple mean help at long horizons in this sample?** In the 13-week subperiod check, the rolling mean is worse than zero in 2019–2022 (5.84 vs. 5.69 MAE), but better in 2023–2025 (6.41 vs. 7.72). The average realized cumulative return rises from +1.81 to +7.01 percentage points across these subperiods. Updating the historical mean can follow part of that later rise; this is descriptive evidence consistent with a changing drift, not proof of a stable new predictor. Paths that cross the subperiod boundary are excluded only from this diagnosis.

![Multi-horizon forecast comparison](results/weekly_rollout.png)

**Figure.** MAE divided by the zero-return MAE at the same horizon; values below 1 beat zero in that sample. The important next comparison is with the fitted historical mean, not just with zero. See the [full score table](results/rollout_scores.csv), [subperiod check](results/rollout_subperiods.csv), [fit dates and AR/MA checks](results/rollout_fit_log.csv), and [individual predictions](results/rollout_predictions.csv).

## Use in the presentation

A concise time-series insight is: **A simple benchmark must match the forecast horizon.** Zero return was a useful one-week checkpoint. At 13 weeks, several models beat it in point estimates, but a rolling historical mean absorbs most or all of the improvement. This is more informative than saying either “complex models never work” or “VARIMA beats the baseline.” The experiment is exploratory on already examined data and does not establish an independent forecasting edge. Keep one comparison row or a single plot in reserve; the main report can still lead with the one-week evaluation.
