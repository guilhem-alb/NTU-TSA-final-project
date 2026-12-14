# Wavelet Packets and ARIMA Forecast-Error Correction

## Why test it?

Two different changes could help: wavelet packet decomposition (WPD) could reveal useful structure in the **inputs**, and an ARIMA correction could capture persistence left in the **forecast errors**. Neither follows from a visually interesting wavelet plot. We test both separately on the same 353 origins as the classical and neural rollouts.

## Design and timing

- **WPD is not the earlier CWT.** Start with the last 32 observed weekly changes of each input. Use a discrete Haar (db1) analysis filter, downsample by two on both branches, and split both low- and high-pass branches at each of three levels. That produces eight packets of four coefficients per series. Use each packet's last coefficient and root-mean-square energy as added features. The implementation uses NumPy; it checks exact inverse reconstruction and energy preservation. See the [PyWavelets packet-tree reference](https://pywavelets.readthedocs.io/en/stable/ref/wavelet-packets.html). It does not fit a separate ARIMA model to every packet.
- **Matched base models.** Raw ridge uses recent signed and absolute changes summarized over 1, 4, 13, and 32 weeks. WPD ridge uses those same features plus the packet summaries. Compare gold alone and the full market/macro/BTC block. Both models predict cumulative GLD return directly at each horizon; their training samples only include targets already complete at fitting. Tune regularization on the pre-2019 validation period and refit with expanding history every four weeks. The latest 32-week window is recomputed for each origin; no transform is estimated over the whole sample. A test perturbs future observations and confirms the origin's WPD features do not change.
- **Forecast-error correction.** A residual is the realized cumulative return minus a genuinely earlier forecast, not an in-sample fitted error. Fit low-order ARIMA(p,0,q) models to the available pre-2019 forecast errors, choosing among six orders by a conditional BIC on the same calibration rows. Keep parameters fixed and update the error history only when targets finish. Also compare a fixed mean-error correction and a residual random walk, ARIMA(0,1,0), as a differencing sensitivity. The latter simply projects the most recently known error.
- **Availability at horizon h.** At a date t, the error for a forecast made at t−1 is not yet known when h is 4 or 13. The latest usable error came from t−h. Therefore the residual model must forecast **h steps ahead** on the forecast-origin error index to correct today's prediction. The scripts record the most recent error's target-end date and check it does not exceed the origin. Paired MAE differences use 26-week block intervals because the targets overlap.

## Held-out results

**Full market and macro panel; MAE in cumulative GLD return percentage points.**

| Model | 1 week | 4 weeks | 13 weeks |
|---|---:|---:|---:|
| Zero return | 1.560 | 3.199 | 6.621 |
| Expanding historical mean | 1.546 | 3.117 | 6.183 |
| Raw ridge | **1.545** | **3.103** | 6.369 |
| WPD ridge | 1.553 | 3.117 | **6.169** |
| WPD ridge + fixed mean-error correction | 1.553 | 3.127 | 6.514 |
| WPD ridge + selected residual ARIMA | 1.558 | 3.153 | 6.480 |
| WPD ridge + residual random walk | 2.258 | 4.269 | 7.881 |

At 13 weeks, adding WPD reduces MAE by **0.201** versus matched raw ridge, but the paired interval is **[−1.120, +0.700]** and it is almost tied with the expanding historical mean (6.169 vs. 6.183). Correcting those WPD errors with the selected residual model makes the point estimate worse: **6.169 to 6.480**. The paired deterioration interval [−0.025, +0.637] crosses zero. No reliable improvement was seen in the gold-only branch either; at one week its selected ARIMA has no dynamic terms, and the constant-only bias adjustment does slightly better.

### Why strong residual autocorrelation was not enough

In the full WPD model, the lag-1 ACF of the 13-week forecast errors is **+0.888**, but the lag-13 ACF is **−0.111**. This distinction matters. Adjacent 13-week targets share 12 realized weeks, which can mechanically make neighboring errors look similar. The lag-1 residual is precisely the one that would not yet be available for a live forecast. By the time a residual matures, the relevant horizon is much longer. The calibration sample at this horizon contains only 92 overlapping errors, and the level tests are mixed (ADF p = 0.306; KPSS p = 0.045). We do not claim stationarity was established; the transparent d = 1 sensitivity (carrying the last mature error forward) makes the forecasts worse rather than resolving the issue.

![WPD and residual correction versus the expanding mean](results/wpd_residual_comparison.png)

**Readout for the presentation:** Keep this in reserve. If asked whether ARIMA could correct the residuals, the useful answer is: **“The long-horizon errors looked persistent, but adjacent targets overlap. Once we only used the errors that would already be known, ARIMA did not improve the forecast.”**

[Full results](results/wpd_scores.csv), [calibration diagnostics](results/wpd_residual_diagnostics.csv), [forecast and residual availability dates](results/wpd_forecasts.csv), and [code](src/wpd_residual.py).
