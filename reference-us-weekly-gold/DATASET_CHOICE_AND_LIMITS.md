# Why We Changed Datasets, and What We Can Claim

## 1. The two datasets answer different questions

| | Original Kaggle dataset | Current project dataset |
|---|---|---|
| Name and origin | [Gold Forecasting](https://www.kaggle.com/datasets/somyaagarwal69/gold-forecasting), downloaded as `GoldUP.csv` | A new panel assembled from provider-level series; see [sources and definitions](data/README.md). It is **not** an updated Kaggle file or a merged India–U.S. dataset. |
| Frequency and coverage | **239 monthly observations**, October 2000–August 2020 | **730 weekly observations** in the analysis window, 2012–2025; 365 weeks for fitting and 365 for later evaluation. A few December 2011 inputs initialize returns. |
| Gold target | An Indian local gold price quoted in rupees. In the overlapping verification window, it matched the RBI Mumbai standard-gold monthly price per 10 grams after rounding. | USD-denominated returns of GLD, a U.S.-listed gold ETF. It is an investable exposure proxy, not the exact spot price or the exchange-rate-adjusted Mumbai series. |
| Other series | `Crude_Oil`, `Interest_Rate`, `USD_INR`, `Sensex`, `CPI`, `USD_Index` | GDX gold miners, SLV silver, S&P 500, DXY, the U.S. 10-year real yield, and separate WTI and Brent futures proxies. The shorter expanded panel additionally uses release-aware CPI, a nominal term spread, VIX, and BTC. |
| Main timing concern | A monthly date label does not tell us when a monthly average or a macro release would have been known. | Each week has a recorded last trading date and source observation dates. Missing values use earlier available quotes only. Same calendar date still does not guarantee simultaneous publication. |
| Natural project question | How do local Indian gold prices differ from dollar gold prices, and how much of that difference is consistent with currency translation? | Do dollar gold, other markets, and real rates move together within a week, and do past observations help forecast **next week's** gold return? |

**What we actually checked in the original file.** The local CSV contained 239 consecutive monthly labels and the columns shown above. The gold interpretation was checked over April 2018–August 2020: 29 of 29 monthly values matched, after rounding, the matching [RBI Mumbai gold tables](https://www.rbi.org.in/scripts/PublicationsView.aspx?id=21259) and [continuation](https://www.rbi.org.in/Scripts/PublicationsView.aspx?id=22640). That identifies the overlapping observations, not a row-by-row audit of all 239 prices. Also, dividing the crude-oil column by USD/INR made 234 of 239 observations agree within 1% with the [World Bank three-crude average](https://thedocs.worldbank.org/en/doc/74e8be41ceb20fa0da750cda2f6b9e4e-0050012026/world-bank-commodities-price-data-the-pink-sheet). This points to a rupee-converted international benchmark, not an independently verified Indian domestic oil series or a pure WTI/Brent quote.

## 2. Why switch?

1. **Match the data to the weekly research question.** A monthly panel cannot reveal one-week leads or provide a weekly held-out test. Interpolating monthly values would create additional rows, not additional market observations.
2. **Separate gold exposure from local currency translation.** In a rupee local-price study, USD/INR is part of how global dollar gold translates to a local quote, together with local price differences. That is an interesting question in its own right. Here, we want to ask whether the broad dollar has additional information about a gold proxy already quoted in USD.
3. **Make the comparisons easier to interpret and check.** We can identify the S&P 500 as an index, distinguish GLD from miners and silver, and test WTI and Brent separately. We can also track observation dates and omit monthly CPI rather than silently repeating it across weeks. The new panel still has data-provider, closing-time, and futures-roll limitations; it does not solve them by construction.

The switch changes the market, target, frequency, predictors, and period at once. It is **not** a controlled test that the U.S. panel or its predictions are better than Kaggle's. Do not rank forecast errors across the two panels. The original data remain a sensible choice if the group wants a local-price and currency-decomposition project.

## 3. The insights are real but limited

| Question | What we found | What not to claim |
|---|---|---|
| Is there a strong non-obvious market relationship? | The raw gold–equity same-week correlation changed from **−0.13 to +0.23** across the two periods. Controlling for contemporaneous DXY and real-yield changes substantially reduced the estimated slope difference, and its interval included zero. | This is an informative conditional comparison, not an identified causal mechanism or a new market law. Gold–miner co-movement and the negative gold–dollar association mostly quantify familiar patterns. |
| Does oil add useful next-week information? | Adding WTI or Brent to the six-variable VAR(1) changes held-out MAE only from **1.631 to about 1.626** percentage points. The paired uncertainty intervals include zero. The zero-return benchmark is better at **1.586**. | The result does not support a practical forecasting gain. It also does not prove gold is universally unpredictable or that oil can never matter. |
| Do advanced methods change the conclusion? | The original one-week RNN/LSTM comparison found no meaningful gain. In the matched 13-week rollout the recursive models have lower point errors, but the gain over the rolling mean is uncertain; the RNN is almost matched by its own fixed output. Wavelet and spectral views are centered, retrospective summaries. | These are supplementary descriptions, not independent replications or actionable lead signals. Trying many models, pairs, and bands raises the chance of seeing patterns that will not recur. |

There are only 365 weeks on each side of the split. Returns are noisy, financial relationships change across periods, several predictors overlap in what they measure, and overlapping rolling or wavelet cells are not independent observations. The held-out period has already been inspected during development and is not a fresh confirmation sample. Adding more variables or methods, by itself, would not fix these limits.

**Recommended presentation position:** This panel is useful for demonstrating disciplined TSA model selection and testing whether co-movement translates into a forecast. It is not especially strong for a headline discovery. The cleanest takeaways are (1) a same-week association can change after controls, and (2) at longer forecast horizons an apparent model gain can disappear against a stronger benchmark. See the [coverage table](ANALYSIS_COVERAGE.md) for exact sample differences. Use the equity result as the descriptive example and the oil experiment as the forecast check. Keep the more speculative scale patterns in the appendix.

### Suggested 25-second explanation for the group

> We started with the [Kaggle dataset](https://www.kaggle.com/datasets/somyaagarwal69/gold-forecasting), whose monthly rupee gold prices are better suited to a question about local prices and exchange rates. We rebuilt a U.S. weekly panel because our question is whether cross-market information helps predict next week's dollar gold return. The panel makes that comparison possible, but the forecasting gains were small or absent. The main result is the gap between same-week co-movement and useful advance information.
