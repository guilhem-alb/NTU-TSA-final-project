# Advanced Methods and Robustness Appendix

This appendix accompanies the [main TSA report](REPORT.md). It is optional presentation material, not evidence for replacing the main time-series workflow. No exploratory finding was used to revise the primary training/test split.

## A. Conditional volatility and long-run relationships

**Volatility.** The lag-20 Ljung–Box p-value is 0.699 for weekly GLD returns and approximately 2.85 × 10⁻⁸ for squared returns. An ARCH(5) test gives p ≈ 3.09 × 10⁻⁷. This motivates a fixed-parameter, zero-mean GARCH(1,1) comparison: forecast variance from the last squared return and previous conditional variance. On held-out weeks, QLIKE goes from 2.510 for constant variance to 2.490 for GARCH, where lower is better. The 95% block interval for the difference is [−0.098, +0.052]. The data show volatility clustering, but do not establish a stable GARCH forecasting improvement. The two simple EWMA checks also do not establish an improvement.

**Levels and error correction.** An Engle–Granger test asks whether a linear combination of nonstationary levels is stationary. GLD–GDX passes the initial-sample check (p ≈ 0.008) but does not replicate in the later period (p ≈ 0.368); GLD–SLV is not supported in either period (p ≈ 0.231 and 0.533). The early-sample GLD–GDX error-correction model gives held-out GLD MAE 2.992, against 1.586 for zero return. These results do not support a persistent error-correction mechanism. [Robustness output](results/robustness.txt).

## B. RNN and LSTM: does nonlinear sequence memory help?

An RNN updates a hidden state from the current input and the state it carried from the prior step. An LSTM adds gates that regulate what to store, forget, and output. See the [RNN definition](https://docs.pytorch.org/docs/main/generated/torch.nn.RNN.html) and [LSTM definition](https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html). We use a small NumPy implementation and validate backpropagation against numerical gradients; PyTorch is not needed to run the package. Ridge regression sees the same lagged features in a flattened vector, providing a simple linear comparison. RNN and LSTM have different parameter counts, so this is not an exhaustive architecture comparison.

Each model sees the preceding **13 weeks** of signed and absolute changes. We use either GLD alone or the original six series (GLD, GDX, SLV, DXY, TIPS, and S&P 500). The neural results are preserved from the six-series comparison; this early one-week experiment was not retrained with oil. For the new WTI and macro/BTC training blocks and the 1-, 4-, and 13-week forecasts, see [the matched neural rollout](NEURAL_ROLLOUT.md). Separately predict signed next-week GLD return and its absolute value, a one-week measure of return magnitude. Use 2012–2015 for initial fitting and 2016–2018 to select epoch or ridge penalty. Refit on the combined pre-2019 sample and evaluate fixed forecasts in 2019–2025. Average results in forecast space over five fixed neural seeds; normalization is training-only.

| Model | Return MAE: GLD only / six series | Magnitude MAE: GLD only / six series |
|---|---:|---:|
| Simple baseline | **1.586 / 1.586** | 1.063 / 1.063 |
| Ridge | 1.608 / 1.608 | 1.063 / 1.056 |
| RNN | 1.610 / 1.625 | 1.065 / 1.068 |
| LSTM | 1.607 / 1.603 | **1.053** / 1.086 |

The simple baseline is zero signed return or the trailing 13-week mean absolute return. No neural model beats the signed-return baseline. For magnitude, the GLD-only LSTM reduces MAE by about 0.010 percentage points, but the paired block interval [−0.066, +0.044] includes zero. The six-series LSTM does not improve on it. With only 365 pre-test weekly observations, this is evidence about these small designs, not a general claim that neural networks cannot help. [Forecast scores](results/recurrent_scores.csv) and [per-seed results](results/recurrent_seeds.csv).

## C. FFT and STFT: is there a stable cycle, or a scale-specific relationship?

The **FFT** computes a Fourier transform efficiently. We use a Hann-tapered periodogram of returns, not trending price levels, to inspect frequency power. The **short-time Fourier transform (STFT)** repeats an FFT within windows. Our descriptive plot uses 104-week Hann windows shifted by four weeks and shows each band's share of within-window power. The windows are centered and include later observations, so this is not a forecast feature. See the [SciPy periodogram reference](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.periodogram.html) and [STFT discussion](https://docs.scipy.org/doc/scipy/tutorial/signal.html).

The largest return-power peaks in the two seven-year periods correspond to **4.9 and 7.9 weeks**, not the same cycle. The search-adjusted Monte Carlo p-values are **0.589 and 0.154**; the frequency bins nearest 52 weeks are also unremarkable (p ≈ 0.321 and 0.281). The reference distribution flips the signs of centered returns, preserving the magnitude at each week while removing directional dynamics. This is a screening reference rather than a general test for every heteroskedastic process.

For the equity comparison, average cross-spectra across overlapping windows using Welch's method, and divide the real cross-power in a band by the geometric mean of the two band energies. Positive means relatively more in-phase variation; negative means more opposite-phase variation. The statistic does not identify lead or causality.

- Gold–equity co-movement in the **2–8 week** band moves from −0.16 to +0.27.
- In the **8–26 week** band it moves from −0.01 to +0.39.
- Both directions are unchanged in the four tested Welch window lengths (78, 104, 130, and 156 weeks). The 26–52 week band comprises only 2–4 bins and its sign depends on the window.

![Periodogram, STFT, and signed band co-movement](results/weekly_frequency.png)

**Figure A1.** Top: periodograms for the two periods. Middle: centered time-frequency distribution of within-window power. Bottom: equity band co-movement. Lines indicate sensitivity across window lengths, not confidence intervals. [Peak results](results/fft_periodogram.csv), [band results](results/spectral_band_comovement.csv), and [window sensitivity](results/spectral_equity_sensitivity.csv).

## D. Wavelets: where and when does co-movement change?

A **continuous wavelet transform (CWT)** uses narrower time windows at short scales and broader windows at longer scales, unlike the fixed time window in the STFT. We use a complex Morlet wavelet. The reported signed measure is the real part of the locally smoothed and normalized cross-spectrum; opposite signs indicate more in-phase or more opposite-phase variation. It is not the unsigned squared wavelet coherence. For a conditional comparison, remove the common local linear components associated with DXY and real yields from both series before calculating the signed measure. The approach draws on [Torrence and Compo (1998)](https://psl.noaa.gov/people/gilbert.p.compo/Torrence_compo1998.pdf) and [Grinsted et al. (2004)](https://doi.org/10.5194/npg-11-561-2004). Synthetic in-phase, opposite-phase, and common-input checks are in the code.

### D.1 Gold and U.S. equities

| Wavelet band | Raw signed co-movement: 2012–18 → 2019–25 | After adjusting for DXY and real yields |
|---|---:|---:|
| 4–8 weeks | −0.02 → +0.05 | −0.26 → −0.22 |
| 8–26 weeks | **−0.12 → +0.28** | **−0.23 → −0.12** |
| 26–52 weeks | −0.14 → −0.13 | −0.07 → −0.30 |

The entries are medians across eligible time–scale cells, excluding a conservative edge margin and neighborhoods around the period boundary for split summaries. The raw 8–26 week sign switch, and its absence after conditioning, survive nine smoothing combinations. Yearly medians for the raw 8–26 week band are positive in 2019–2023 and negative again in eligible windows in 2024–2025. Thus the late-sample average is not evidence that gold and equities permanently switched signs. The longer scales have fewer usable weeks. Centering, overlapping windows, and local smoothing rule out precise break dating or causal or predictive interpretation. There is no cellwise significance claim.

![Raw and conditional wavelet maps](results/weekly_wavelet.png)

**Figure A2.** Raw and conditional signed co-movement. Gray areas are excluded near the edges. See the [smoothing checks](results/wavelet_band_sensitivity.csv) and [annual profiles](results/wavelet_year_profile.csv).

### D.2 All eight series, including WTI and Brent

A common scale grid, common week panel, and common edge mask are used for **28 unordered pairs**. WTI and Brent are near-month futures benchmarks, not spot prices. Oil endpoint checks and caveats are in the [data dictionary](data/README.md).

| GLD versus | 4–8 weeks: early → late | 8–26 weeks: early → late | 26–52 weeks: early → late |
|---|---:|---:|---:|
| GDX | +0.84 → +0.86 | +0.89 → +0.90 | +0.73 → +0.85 |
| SLV | +0.87 → +0.84 | +0.91 → +0.78 | +0.80 → +0.69 |
| DXY | −0.60 → −0.50 | −0.44 → −0.55 | −0.43 → −0.55 |
| TIPS | −0.54 → −0.44 | −0.51 → −0.63 | −0.67 → −0.16 |
| S&P 500 | −0.02 → +0.05 | −0.12 → +0.28 | −0.14 → −0.13 |
| WTI | −0.08 → +0.27 | +0.09 → −0.02 | −0.05 → +0.32 |
| Brent | +0.03 → +0.22 | +0.02 → +0.05 | −0.06 → +0.31 |

- **Oil is not associated with gold uniformly across scales.** In 2019–2025, both benchmarks are close to zero at 8–26 weeks but about +0.31 at 26–52 weeks. After adjusting for the dollar and real yield at that scale, WTI and Brent remain about +0.24 and +0.23. The positive late-period long-band sign survives all nine smoothing settings. The longer scales are based on fewer usable weeks, the two oil benchmarks are not independent, and the result does not establish a lead.
- **Gold miners and silver are not interchangeable.** At 8–26 weeks, mining-stock co-movement is approximately +0.89 → +0.90, versus +0.91 → +0.78 for silver. After conditioning on both macro variables, the numbers are roughly +0.87 → +0.87 versus +0.89 → +0.67. Silver's different demand exposures are a possible interpretation, not a tested causal explanation.
- **The two negative macro relationships differ.** The dollar remains negatively associated with gold across all three bands. Later real yields remain negative at 8–26 weeks, but the long-band estimate is much weaker and is close to zero (+0.10) when adjusting for DXY. When the paired series itself is DXY or TIPS, the conditional comparison uses only the other macro variable.

The longer-band oil finding and the weak 13-week accumulated-return correlation need not contradict each other: summing returns over 13 weeks mixes frequencies and does not isolate the 26–52 week band. The main report's forecast and residual comparisons are the appropriate basis for conclusions about next-week prediction.

![Gold and the other seven variables, wavelet maps](results/wavelet_GLD_all.png)

**Figure A3.** Gold versus each other series on a common signed scale. See the [all-pairs matrix](results/wavelet_all_pairs.png), [all raw values and sensitivities](results/wavelet_all_pairs.csv), [conditional GLD statistics](results/wavelet_GLD_adjusted.csv), and [year-by-year comparisons](results/wavelet_GLD_by_year.csv).

## E. Wavelet packets and residual correction

A separate [WPD and residual ARIMA experiment](WPD_AND_RESIDUAL_ARIMA.md) distinguishes discrete packet features from the CWT maps above. It tests whether only already-matured forecast errors improve future predictions.
