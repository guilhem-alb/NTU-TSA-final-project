# Data Dictionary and Provenance

This panel was built for this project. It is not the [Kaggle dataset](https://www.kaggle.com/datasets/somyaagarwal69/gold-forecasting) discussed earlier. The analytic sample has 730 Fridays: 365 weeks in 2012–2018 and 365 in 2019–2025. The input snapshots also retain several December 2011 observations to initialize differencing. The incomplete week containing December 31, 2025 was excluded.

## Core snapshot: `weekly_input.csv`

| Field | Definition and model input | Source |
|---|---|---|
| `week_ending` | Friday label in the U.S. market calendar | Derived from New York trading dates |
| `Origin` | Last date in the week with a valid record in all four core exchange-traded series | Underlying market series |
| `GLD` | SPDR Gold Shares. Adjusted close (first observation = 100); model input is weekly log return × 100 | [Yahoo GLD history](https://finance.yahoo.com/quote/GLD/history/) |
| `GDX` | VanEck Gold Miners ETF. Adjusted close indexed to 100; weekly log return × 100 | [Yahoo GDX history](https://finance.yahoo.com/quote/GDX/history/) |
| `SLV` | iShares Silver Trust. Adjusted close indexed to 100; weekly log return × 100 | [Yahoo SLV history](https://finance.yahoo.com/quote/SLV/history/) |
| `DXY` | ICE U.S. Dollar Index, indexed to 100; weekly log change × 100 | [ICE index description](https://www.ice.com/fixed-income-data-services/index-solutions/currency-indices); fixed snapshot from [Macrosights' Yahoo-derived series](https://www.macrosights.com/data/us-dollar-index); optional refresh from [Yahoo DX-Y.NYB](https://finance.yahoo.com/quote/DX-Y.NYB/history/) |
| `TIPS` | U.S. Treasury 10-year par real yield level in percent; model input is the weekly basis-point change, not a TIPS ETF return | [U.S. Treasury par real yield curve](https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView?type=daily_treasury_real_yield_curve) |
| `SP500` | S&P 500 price index, excluding dividends, indexed to 100; weekly log change × 100 | [Yahoo S&P 500 history](https://finance.yahoo.com/quote/%5EGSPC/history/) |
| `DXY_observation`, `TIPS_observation` | Actual source dates; if the origin date has no reading, use the latest available value no more than three calendar days old | Derived; never forward-filled from a later date |

## Oil snapshot: `oil_weekly_input.csv`

| Field | Definition | Source |
|---|---|---|
| `WTI` | WTI near-month futures price series; indexed to 100, then converted to weekly log changes × 100 for modeling | [Yahoo CL=F history](https://finance.yahoo.com/quote/CL%3DF/history/) |
| `Brent` | Brent near-month futures price series; indexed and transformed as above | [Yahoo BZ=F history](https://finance.yahoo.com/quote/BZ%3DF/history/) |
| `WTI_observation`, `Brent_observation` | Oil observation dates aligned to `Origin`; at most three calendar days older | Derived |

WTI needed a prior-date quote once and Brent four times in the fixed snapshot. The negative WTI observation on April 20, 2020 did not coincide with a selected weekly endpoint, so it did not enter a logarithm. Every selected oil price was strictly positive. The analysis uses near-month provider series as oil-price proxies; they are not spot quotes, contract-roll-adjusted investment returns, or oil-equity returns. The two benchmarks are highly related and do not provide independent replication.

The archive contains weekly inputs for private reproduction, not the original daily quotes. These are historical snapshots, not point-in-time data vintages. A shared calendar date does not establish simultaneous releases; the next-week protocol treats that week's inputs as available only after the relevant source observations.

## Release-aware macro and Bitcoin snapshot

`macro_weekly_input.csv` adds BLS headline CPI-U updates, the nominal Treasury 10y–2y spread, the Cboe VIX and BTC-USD. `cpi_release_audit.csv` lists the archived release dates and source pages; the weekly file records the data available as of each origin. See [definitions, caveats and timing rules](../MACRO_AND_BITCOIN.md#inputs-and-timing). Regenerate these two inputs with `python src/build_macro_input.py` when a snapshot is not already present.


## Combined panel and evaluation counts

The three snapshots join to twelve available series over 2015–2025 (209 fitting weeks and 365 evaluation weeks before model-specific burn-in). The default expanded forecast block has eleven inputs because it uses WTI in place of Brent. Separate sensitivity fits use Brent or both. For long-horizon scoring, the subset of origins that has a complete future 13-week target has 353 rows; use that same subset for all horizons in the comparison. See [analysis coverage](../ANALYSIS_COVERAGE.md).
