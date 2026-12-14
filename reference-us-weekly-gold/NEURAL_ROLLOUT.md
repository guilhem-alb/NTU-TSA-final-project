# RNN and LSTM: Does Sequence Learning Help at Longer Horizons?

## The presentation version

**When we ask for next week's return, RNN and LSTM are essentially tied with a zero-return baseline. When we forecast one week at a time and feed the predictions back for 13 weeks, the richer versions look better. The improvement over a rolling historical mean is still uncertain.** The point is not that LSTM is always better than RNN; the forecast horizon and how the forecast is constructed matter more here.

Suggested 45–60 seconds:

> We compared the two neural models using exactly the same forecast dates as the VAR. The RNN updates a running summary of the latest weeks. The LSTM can learn what to keep and what to forget. For one week neither materially improved on a simple forecast. At thirteen weeks, the recursive models using the full market and macro panel reached errors of about 5.85 and 5.93, below 6.62 for zero return. A rolling historical-mean benchmark already reached 6.10, however, and the remaining gain was uncertain. The RNN was almost as accurate if we gave it the same forecast every time. The LSTM improved a little over its own constant. That is a more informative check than declaring either architecture the winner.

## Design

- Inputs are the preceding **13 observed weeks** of signed and absolute changes. Compare **GLD alone**, **six core markets**, **the core plus WTI**, and the **same WTI system plus the release-aligned CPI update, nominal term spread, VIX change and Bitcoin return**. The last comparison distinguishes the added macro/crypto bundle from adding oil; it cannot isolate which member of that bundle matters.
- **Direct:** train a single network to output the three cumulative GLD returns (1, 4, and 13 weeks) from the currently observed input window. No predicted step is fed back.
- **Recursive:** train a network on one-step targets for all input series. From each origin, feed each predicted vector back as the next observation instead of using realized future observations. Sum predicted GLD log returns up to each horizon. Forecast CPI or other auxiliary values during rollout are model-generated, not observed inputs or literal forecasts of release schedules.
- Train on 2015–2016 and pick the stopping epoch on 2017–2018. Each training or validation label must finish before the following split. Refit with pre-2019 observations, fit standardization in-training only, and freeze neural weights for 2019–2025. Use five fixed initializations and average **predictions**, not their scores. The single-layer RNN and LSTM have different numbers of hidden units/parameters. This is an exploratory design comparison, not a hardware- or capacity-matched competition.
- Evaluate both at the exact **353 origins** of the classical rollout. Metrics are paired on the same realized cumulative weekly GLD returns, in percentage points. Paired intervals use 26-week blocks for overlapping forecasts. Forecasts from the fixed and adaptive historical means are both provided. The rolling historic mean is a stronger practical reference, but unlike the networks it is refitted.

## What happened

| Model or benchmark | 1 week | 4 weeks | 13 weeks |
|---|---:|---:|---:|
| Zero return | 1.560 | 3.199 | 6.621 |
| Fixed historical mean | 1.556 | 3.176 | 6.494 |
| Rolling historical mean | 1.542 | 3.118 | 6.102 |
| Fixed VAR(1), full market + macro/BTC | 1.623 | 3.208 | 6.474 |
| Direct RNN, full inputs | 1.616 | 3.277 | 6.793 |
| Direct LSTM, full inputs | 1.561 | 3.238 | 6.609 |
| Recursive RNN, full inputs | 1.562 | 3.114 | **5.852** |
| Recursive LSTM, full inputs | 1.558 | **3.103** | 5.934 |

**The result is horizon- and design-dependent.** At 13 weeks, the recursive LSTM beats the fixed historical mean by 0.560 percentage points (95% paired block interval **[−1.016, −0.080]**). The point estimate for the recursive RNN is lower still, but its interval versus the fixed mean is **[−1.370, +0.127]**. The intervals versus the rolling historical mean both include zero. In addition, seed-specific 13-week MAE ranges are about **5.85–6.39** for full recursive RNN and **6.05–6.56** for full recursive LSTM. These ranges and the held-out development history argue against declaring an architecture winner.

**The input addition helped the models differently.** At 13 weeks, the recursive LSTM improves from **6.509** with seven inputs including oil to **5.934** with the macro and Bitcoin block (paired difference −0.575, interval **[−1.084, −0.053]**). The recursive RNN was already at **5.863** with oil, and adding the block changes it to **5.852** (interval for the change **[−0.114, +0.099]**). The differences are exploratory, not separate or causal estimates of CPI, rates, VIX or Bitcoin value.

**What if the network is mostly predicting a constant?** Freeze each model's own average 13-week forecast, computed from forecasts at pre-2019 origins, and give that constant to every later origin. No test-period targets enter the constant. For the full RNN, the constant output of +3.043 pp gives MAE **5.856**, almost identical to **5.852** from the dynamic forecast (paired difference −0.004, interval [−0.038, +0.027]). For the full LSTM, the constant output of +2.006 pp gives **6.022** versus **5.934** when forecasts vary (difference −0.087, interval [−0.145, −0.031]). The LSTM's window-to-window variation improved on its own constant in this comparison. This check makes it clear why a good model score does not, by itself, demonstrate that the network learned broadly useful time-varying information.

![Direct and recursive neural forecasts relative to the fixed historical mean](results/neural_rollout.png)

**Read together:** A recursive and a direct model optimize different training targets. The observed recursive advantage does not show that predicting recursively is always better. Nor can a difference versus one benchmark on this already-inspected block substitute for new out-of-sample evidence. Do not compare these errors directly with the earlier 365-week, single-week RNN/LSTM results: the new table uses 353 common origins and a new training design.

[Complete comparison](results/neural_rollout_scores.csv), [oil versus added macro and BTC](results/neural_rollout_added_macro.csv), [subperiod summary](results/neural_rollout_subperiods.csv), [seed runs](results/neural_rollout_seeds.csv), [constant-output check](results/neural_rollout_constant_check.csv), [individual forecasts](results/neural_rollout_predictions.csv), and [classical rollout](MULTI_WEEK_ROLLOUT.md).
