# Note to the Team: U.S. Weekly Gold Panel (Reference Only)

Hi all,

This folder contains an alternative version of our project that I put together with help from an AI assistant. **It is a reference, not a decision.** We do not have to build the final project on it. Use whatever helps: the data pipeline, the model checks, or the slide structure. We can also drop it.

## 1. Why I did not stay with the Indian Kaggle dataset

The dataset proposed earlier is [Gold Forecasting (Kaggle, `somyaagarwal69/gold-forecasting`)](https://www.kaggle.com/datasets/somyaagarwal69/gold-forecasting), downloaded as `GoldUP.csv`. This is the dataset that `scripts/import_dataset.py` in this repo downloads. I see four problems with it for a time series course project:

1. **It is monthly and short.** It has 239 monthly observations (Oct 2000 – Aug 2020). That leaves few points for training and testing a multivariate model, and we cannot study short-term (week-to-week) dynamics.
2. **The gold price is an Indian rupee price.** The gold column matches the RBI Mumbai gold price (INR per 10 g) in the months we checked. A rupee price mixes two things: the world gold price and the USD/INR exchange rate. So any "relationship" we find with `USD_INR` partly comes from how the price is defined, not from market behavior.
3. **Some columns are hard to interpret.** For example, `Crude_Oil` looks like an international oil benchmark converted to rupees, not a separate Indian series. Monthly `CPI` and interest rates also have unclear release timing. We cannot tell when each value was actually known, which matters for honest forecasting.
4. **The Indian setting changes the question.** With this data, the natural project is about Indian local prices and currency translation, not about gold as a global market. A U.S. dollar setting is easier to explain and has more well-known related markets (miners, silver, equities, the dollar, real rates, oil).

## 2. What the new dataset is

This is **not** a Kaggle dataset. It is a weekly panel built from public provider data (Yahoo Finance, U.S. Treasury, BLS, Cboe):

- **Target:** weekly log return of GLD (SPDR Gold Shares), a proxy for the dollar gold price.
- **Other series:** GDX (gold miners), SLV (silver), S&P 500, U.S. Dollar Index (DXY), 10-year real yield (TIPS), WTI and Brent oil. A shorter extension also adds CPI (aligned to release dates), a yield-curve spread, VIX and Bitcoin.
- **Sample:** 730 weeks, 2012–2025. We fit on 2012–2018 and test on 2019–2025 (365 weeks each).

For details, see [`data/README.md`](data/README.md) and [`DATASET_CHOICE_AND_LIMITS.md`](DATASET_CHOICE_AND_LIMITS.md).

> **Data files are not in this repo.** The repo ignores `data/`, and the provider data should not be redistributed publicly. To run the code, either ask me for the private ZIP with the data snapshots, or run `python src/fetch_data.py`, `python src/build_oil_input.py` and `python src/build_macro_input.py` first. Freshly downloaded data may differ slightly from my snapshot. Then run `python run.py`.

## 3. Honest status: no strong insight yet

So far, **this dataset has not given us a clear non-obvious insight.** The professor asked us to emphasize non-trivial insights, so we should keep this in mind. What we have:

- **Mostly expected co-movement.** Gold moves with miners and silver, and against the dollar and real yields, within the same week. This is well known.
- **One interesting but fragile result.** The same-week gold–S&P 500 correlation changes from about −0.13 (2012–2018) to +0.23 (2019–2025). After controlling for the dollar and real yields, most of this change disappears and is no longer statistically clear.
- **No useful forecasting gain.** Adding oil, macro or Bitcoin to VAR/VARIMA models does not beat a simple "next week's return = 0" forecast at the one-week horizon. RNN/LSTM look slightly better at 13 weeks, but the difference is uncertain, and the RNN performs almost the same as its own constant output.

In short, the main message so far is "co-movement does not mean forecasting power." That is a reasonable methodological point, but it is not a strong discovery. If someone has an idea for a sharper question (with this panel, the Kaggle data, or a course dataset), I am happy to switch.

## 4. Where to start reading

| File | What it is |
|---|---|
| [`REPORT.md`](REPORT.md) | Full analysis |
| [`PRESENTATION_PLAN.md`](PRESENTATION_PLAN.md) | Draft slide and speaker plan (written for 3 speakers; adjust to our team) |
| [`DATASET_CHOICE_AND_LIMITS.md`](DATASET_CHOICE_AND_LIMITS.md) | Kaggle vs. new panel, and what we can and cannot claim |
| [`results/release_scorecard.csv`](results/release_scorecard.csv) | All forecast error numbers in one table |

Feedback welcome!
