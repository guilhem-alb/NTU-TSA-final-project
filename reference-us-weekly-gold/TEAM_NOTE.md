# Note to the Team

**TL;DR**
- This folder holds an AI-generated first draft of the project. Treat it as a starting point, not a final result.
- It uses a U.S. weekly gold panel instead of the [Kaggle dataset](https://www.kaggle.com/datasets/somyaagarwal69/gold-forecasting) (reasons in Section 2).
- The pipeline runs and the numbers check out, but **we do not have a strong, non-trivial insight yet.**
- Proposal: each of us claims one part of the [presentation plan](PRESENTATION_PLAN.md) and develops it further.

## 1. How this draft came about

1. A teammate proposed the Kaggle dataset [Gold Forecasting](https://www.kaggle.com/datasets/somyaagarwal69/gold-forecasting) (`somyaagarwal69/gold-forecasting`, file `GoldUP.csv`). The `scripts/import_dataset.py` script on `main` downloads it.
2. That dataset is centred on the Indian market (rupee gold prices, Sensex, USD/INR). So I asked an AI assistant (ChatGPT) to collect a comparable **U.S.-focused** gold dataset and run a first full analysis on it (see Section 2).
3. The AI assembled a U.S. weekly panel from public sources, then wrote the code, reports and a draft presentation plan in this folder.
4. I checked the package: the full pipeline reruns from the data snapshot, all built-in checks pass, and the reproduced scorecard matches the saved results.

**What this means:** this is a quick AI-assisted exploration. None of us has deeply reviewed the methods or the interpretations yet. Please read it critically. The professor wants our own critical commentary, so we should not present the AI's wording as our own conclusions without checking it.

## 2. Why a U.S.-focused dataset?

| Issue | Kaggle `GoldUP.csv` | This draft |
|---|---|---|
| Frequency and size | Monthly, 239 observations (Oct 2000 – Aug 2020) | Weekly, 730 observations (2012–2025): 365 weeks to fit, 365 to test |
| Gold price | Rupee price, INR per 10 g (matches the RBI Mumbai series) | GLD return in U.S. dollars |
| Interpretation | The rupee price mixes the world gold price with the USD/INR exchange rate, so a link with `USD_INR` partly comes from how the price is defined | Gold is quoted in dollars, so we can test the dollar index as a separate variable |
| Timing | Monthly CPI and rates have no release dates, so we cannot tell when each value was known | Each week records its observation dates; CPI is aligned to BLS release dates |
| Natural question | Local rupee prices and currency translation | Gold as a global market: co-movement with miners, silver, equities, the dollar, real rates and oil |

The Kaggle data could still support a project on local prices and exchange rates. The switch is a change of research question, not proof that one dataset is "better".

## 3. What is in the new dataset

This dataset is **not** from Kaggle. The AI built it from Yahoo Finance, the U.S. Treasury, BLS and Cboe data:

- **Target:** weekly log return of GLD (SPDR Gold Shares), a proxy for the dollar gold price.
- **Core series:** GDX (gold miners), SLV (silver), S&P 500, U.S. Dollar Index (DXY), 10-year real yield (TIPS), WTI and Brent oil.
- **Extension (2015–2025):** release-aligned CPI, 10y–2y yield spread, VIX, Bitcoin.

Full definitions: [`data/README.md`](data/README.md).

## 4. Honest status: no strong insight yet

| Finding | Why it is not enough yet |
|---|---|
| Gold moves with miners and silver, and against the dollar and real yields, in the same week | This is well known |
| The same-week gold–S&P 500 correlation moves from −0.13 (2012–2018) to +0.23 (2019–2025) | After controlling for the dollar and real yields, most of the change disappears and is no longer statistically clear |
| Adding oil, macro or Bitcoin to VAR/VARIMA does not beat a "next week's return = 0" forecast | A useful negative result, but not a discovery |
| RNN/LSTM look slightly better at a 13-week horizon | The gain is uncertain, and the RNN does almost as well as a constant forecast |

So far, the main message is "co-movement does not mean forecasting power". That is a fair methodological point but a weak headline. Finding a sharper insight is the main job ahead.

## 5. Running the code

The data files are **not** on GitHub: the repo ignores `data/`, and provider data should not be shared publicly. Ask me for `reference-us-weekly-gold_data.zip` and unzip it inside this folder, so the files end up in `reference-us-weekly-gold/data/`. Then:

```bash
pip install -r requirements.txt
python run.py        # about 2 minutes; rebuilds all results and runs the checks
```

For a guided walkthrough, open [`notebooks/gold_weekly_tsa.ipynb`](notebooks/gold_weekly_tsa.ipynb) in Jupyter or VS Code. It already contains its outputs, so you can also just read it on GitHub without running anything.

You can also rebuild the data with `python src/fetch_data.py`, `python src/build_oil_input.py` and `python src/build_macro_input.py`. Freshly downloaded data may differ slightly from the snapshot.

## 6. Where to read

| File | Read it for |
|---|---|
| This note | Context and status |
| [`notebooks/gold_weekly_tsa.ipynb`](notebooks/gold_weekly_tsa.ipynb) | The core analysis as a notebook: data, ARIMA, co-movement, VAR |
| [`PRESENTATION_PLAN.md`](PRESENTATION_PLAN.md) | The four parts to claim, with ideas for going deeper |
| [`REPORT.md`](REPORT.md) | The full analysis (Sections 1–4 map to the presentation parts) |
| [`DATASET_CHOICE_AND_LIMITS.md`](DATASET_CHOICE_AND_LIMITS.md) | A more detailed Kaggle comparison and the limits of the claims |
| [`results/release_scorecard.csv`](results/release_scorecard.csv) | All forecast error numbers in one table |
| [`APPENDIX.md`](APPENDIX.md) and the other `.md` files | Supporting details for specific parts |

## 7. Next steps

1. Everyone skims this note, the presentation plan and `REPORT.md`.
2. We decide together: keep this panel, go back to the Kaggle data, or use a course dataset.
3. If we keep it, each person claims one part of the presentation plan and develops it.
