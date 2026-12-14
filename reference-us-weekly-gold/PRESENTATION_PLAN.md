# Final Rehearsal Plan: Weekly Gold, Co-movement, and Prediction

**Core question:** If a market moves with gold, does it provide useful information before the next gold return is known?

**Format:** Three people with **4 / 4 / 5 minutes of core material**, plus about 1–2 minutes for the opening, handoffs and close. Rehearse for 14–15 minutes; these are planning estimates, not measured delivery times. The course slot is 18 minutes with a separate 3-minute Q&A. Each speaker should state their actual contribution in English. The [main report](REPORT.md) uses the same sequence.

## Slide and speaker plan

| Timing | Owner | Slide and claim | Evidence or suggested wording |
|---|---|---|---|
| 0:00–0:30 | Speaker 1 | **1. Research question** | “Markets can move with gold in the same week. We wanted to see whether that means they help predict the next week.” |
| 0:30–2:00 | Speaker 1 | **2. Weekly panel and forecast time** | The original Kaggle data were monthly Indian prices; the question changed to weekly dollar gold. Eight long-history market series, four additions in the shorter common panel. Explain a forecast cutoff in plain language; do not list every variable or provider aloud. [Dataset choice](DATASET_CHOICE_AND_LIMITS.md). |
| 2:00–4:30 | Speaker 1 | **3. Why log returns, and why start simple?** | Show [price, returns, and ACF/PACF](results/weekly_diagnostics.png). Explain why differencing is needed, why lag 52 did not justify GLD seasonality, and why zero return is the first benchmark. |
| 4:30–6:30 | Speaker 2 | **4. Same-week co-movement** | Gold–S&P 500 raw correlation changes from −0.13 to +0.23. Use the controlled slope table to show why this is weaker after accounting for the dollar and real yield. Do not say those variables caused the change. |
| 6:30–8:30 | Speaker 2 | **5. Who leads?** | GDX is around +0.8 in the same week, but its one-week lead changes from +0.16 to −0.03. If time permits, mention that BTC's familiar narrative also did not produce a one-week lead. |
| 8:30–10:30 | Speaker 3 | **6. Is there a test-set gain from more inputs?** | A compact CCM/ECCM graphic motivates order checking; a paired forecast table is the answer. On the same 365 one-week test dates, no oil VAR(1) beats the zero benchmark. Say in one sentence that the expanded VARIMA refits did not establish a macro/BTC gain. Leave root constraints and grids for Q&A. |
| 10:30–13:30 | Speaker 3 | **7. Longer horizons: stronger benchmark, then a neural check** | Use the 353-origin chart or scorecard. At 13 weeks, expanding VAR only barely improves over its matched historical mean. RNN and LSTM score 5.85 and 5.93 vs. 6.10 for the rolling mean, but the differences are uncertain. Then show that RNN with its own constant forecast is almost unchanged (5.86). Give this neural contrast 45–60 seconds, in place of more selection details. |
| 13:30–15:00 | Team | **8. Takeaway, limitation, individual contributions** | Describe association and forecast gain separately. Say that the dates have been examined during project development; this is not an independent replication. Use the contribution statements that reflect actual work. |

## Handoffs

- **1 → 2:** “After removing the price trends, do these weekly changes move together, and does one usually move first?”
- **2 → 3:** “We have described relationships. Now we can test whether they improve a prediction made before the outcome.”
- **3 → close:** “At a longer horizon, matching the benchmark matters as much as choosing a more flexible model.”

## Backup only

- **Why not use the Kaggle dataset?** [Dataset Choice and Limits](DATASET_CHOICE_AND_LIMITS.md).
- **What happened after adding macro and crypto?** [Macro and Bitcoin](MACRO_AND_BITCOIN.md) plus the expanded VARIMA section of [the report](REPORT.md).
- **Did the neural model learn a sequence?** [Matched RNN/LSTM and the constant-output check](NEURAL_ROLLOUT.md).
- **Why not correct the residuals?** [WPD and residual ARIMA](WPD_AND_RESIDUAL_ARIMA.md). Neighboring errors overlap; use the maturity date, not an unavailable lag-one error.
- **What about spectrum or wavelet results?** [Appendix](APPENDIX.md). Do not introduce either into the main talk unless it replaces another slide.

If rehearsal runs long, omit BTC in slide 5 and keep only WTI, Brent, and zero in slide 6. If it runs short, explain why zero and rolling mean are different tests, rather than adding an appendix method.

**Example contribution statements, only if accurate:** “I prepared the release-aligned weekly inputs and diagnostics.” “I tested and interpreted the contemporaneous and lagged relationships.” “I implemented and checked the matched forecasts across horizons.”
