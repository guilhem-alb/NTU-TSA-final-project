# Macro and Bitcoin Extension

## Decision in brief

The earlier weekly panel included the U.S. dollar and the 10-year real yield, but not CPI or Bitcoin. This extension adds **U.S. headline CPI, the U.S. 10-year minus 2-year nominal yield spread, the Cboe VIX, and Bitcoin**. It uses the same 365 weeks in 2019–2025 for testing and re-estimates all comparison models on the same shorter pre-test history. None of the added variables materially improves weekly gold return or return-magnitude forecasts. The most interesting descriptive change is that Bitcoin's same-week association with gold moves from −0.08 to +0.19, but its one-week lead stays near zero and its later same-week partial relationship is uncertain.

The [main TSA report](REPORT.md) still uses the longer 2012–2018 fitting sample for the original models. This is a separate, matched-sample test, not a replacement of those tables.

## Inputs and timing

| Series | What goes into the model | Timing and interpretation |
|---|---|---|
| Headline CPI | Change in the latest available 12-month, not seasonally adjusted CPI-U inflation rate, in percentage points | Read actual publication dates from the [BLS archive](https://www.bls.gov/bls/news-release/cpi.htm). The underlying index is [CUUR0000SA0](https://data.bls.gov/timeseries/CUUR0000SA0). A week with no release has zero **information update**, not zero inflation. October 2025 had no published release. This uses the available-date mapping and current NSA historical values, not archived first-release index vintages. It is not an inflation surprise relative to a forecast. |
| 10y–2y spread | Weekly change in the difference between nominal U.S. Treasury par yields, in basis points | [U.S. Treasury nominal yield curve](https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView?type=daily_treasury_yield_curve); latest observed date at or before the market origin. This is different from the original 10-year **real** yield. |
| VIX | Weekly log change for signed returns; lagged log level in the magnitude experiment | [Cboe historical VIX data](https://www.cboe.com/tradable_products/vix/vix_historical_data/), an equity-market implied-volatility measure, not a macroeconomic release or gold's implied volatility. |
| Bitcoin | BTC-USD weekly log return | [Yahoo BTC-USD history](https://finance.yahoo.com/quote/BTC-USD/history/). Use the last completed UTC daily bar before the U.S. market origin (normally Thursday's UTC date). Bitcoin trades through weekends; a shared week label does not mean identical end instants for Bitcoin and GLD. |

The panel contains 209 pre-test weeks (2015–2018) and 365 test weeks (2019–2025). Refit the original market comparison on those dates too; otherwise a change in the error could reflect a different training period rather than the additional variable. Pre-test ADF/KPSS and ACF are reported in the [diagnostic table](results/macro_stationarity.csv). BTC and the yield spread are differenced after their level checks. Daily VIX has been aggregated to a weekly close; its raw log-level tests are mixed, so the return equation uses changes to capture weekly innovations. Lagged VIX level appears only as a forecasting feature for return magnitude. The release-sparse CPI update has many zeros; conventional tests on that weekly series should be read as diagnostics, not a claim that it is Gaussian white noise.

## Signed return: matched predictive comparison

The ARX blocks regress a weekly GLD return on up to four weeks of observed predictors. They use 205 identical training rows after initializing lags and the same 365 future targets. The market baseline uses GLD, GDX, SLV, DXY, real yields, S&P 500, and WTI. AIC/BIC compare orders within each block. BIC selects zero lags for all blocks. AIC selects four lags for the market baseline and the individual additions, but zero for the full extension. Compare fixed lag-one rows as a matched incremental check rather than selecting the best held-out model.

| Fixed lag-one specification | Held-out MAE | Change vs. shortened market baseline (95% block interval) |
|---|---:|---:|
| Zero next-week return | **1.5855** | Not an added-input model |
| Market baseline | 1.6109 | 0 |
| + CPI | 1.6184 | +0.0075 [−0.0061, +0.0205] |
| + CPI and term spread | 1.6519 | +0.0410 [+0.0109, +0.0706] |
| + VIX | 1.6047 | −0.0062 [−0.0177, +0.0034] |
| + Bitcoin | 1.6102 | −0.0008 [−0.0013, −0.0002] |
| + all four inputs | 1.6462 | +0.0353 [+0.0031, +0.0674] |

MAE is in GLD return percentage points. The BTC difference is approximately **0.0008 percentage point**, too small to be meaningful and still worse than zero return. The compact VAR systems tell a similar story: no lagged macro, crypto, or risk specification beats zero. The **constant-only** VAR forecast based on the shortened training mean scores 1.5815, about 0.004 better than zero; by construction it uses **none** of the added predictors. The common-burn ARX constant estimate instead scores 1.5876, illustrating the sensitivity of this tiny drift difference to the estimation sample. [Forecast grid](results/macro_ARX_grid.csv), [paired differences](results/macro_incremental_MAE.csv), [compact VAR and residual checks](results/macro_VAR_checks.csv), and [constant-reference check](results/macro_interpretation.csv).

## What the added variables actually show

- **Bitcoin:** GLD–BTC same-week correlation changes from **−0.084 to +0.192**, but BTC's one-week lead remains **−0.031 and −0.040**. Later Bitcoin also moves positively with U.S. equities (same-week r = +0.196), and the Bitcoin coefficient after contemporaneous equity, dollar, and real-yield controls has an interval that spans zero. This does not make Bitcoin a stable gold proxy or show that Bitcoin leads gold.
- **CPI:** Across the 83 usable CPI-release weeks in the test period, the CPI update's correlation with the next week's GLD return is **−0.019**. That is a check on changes in announced year-over-year inflation, not on unanticipated CPI news or on whether gold hedges inflation over years.
- **Rates and risk:** The unadjusted spread–gold same-week correlation changes from **−0.36** to **−0.03**, while the one-week lead is near zero in both periods. VIX and the added macro/BTC inputs also do not improve the separate absolute-return forecast: gold history alone scores **1.026**, versus **1.029** with VIX and **1.026** with the full added risk/macro/crypto block (rounded). None of this rules out other targets, longer horizons, or different data.

![Macro and Bitcoin co-movement and forecasts](results/macro_btc_comparison.png)

**Figure 1.** Trailing same-week correlations (descriptive, overlapping windows) and matched signed-return MAE. The horizontal axis of the MAE chart is zoomed, so small differences are not large gains. [Same-week and lagged checks](results/macro_correlations.csv) and [absolute-return results](results/macro_forecast_magnitude.csv).

**Presentation recommendation:** Keep the existing TSA main line. If there is room for an extra chart, use Bitcoin as a second illustration of changing same-week co-movement without a stable lead. Say in one sentence that release-aware CPI and the yield curve did not improve the held-out model. Do not present this extension as a stronger discovery or turn the talk into a list of failed models.
