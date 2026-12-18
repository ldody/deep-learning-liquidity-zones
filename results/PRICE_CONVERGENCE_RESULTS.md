# H2 | Subsequent price convergence

**The 15-minute results do not support a general price-attraction effect.** Zones were reached slightly less frequently than matched intervals under both candle conventions. The sign changes in some timing sensitivities. This evidence does not establish repulsion. The timestamp convention remains unresolved.

[Methods and matching assumptions](PRICE_CONVERGENCE.md) | [H1](CLUSTERING_RESULTS.md)

## Table 3 | Matched reach rates

Zone and control percentages pool all complete pairs at each horizon. The primary difference gives equal weight to each test date, so it can differ slightly from the subtraction of pooled rates. Bounds are exploratory 95% block-bootstrap limits in percentage points.

| Bar label | Minutes | Pairs | Zone % | Control % | Daily gap pp | Low | High | Holm p | Block Holm p |
|---|---|---|---|---|---|---|---|---|---|
| End | 1 | 380216 | 6.254 | 6.414 | -0.156 | -0.194 | -0.124 | 0.068 | 0.625 |
| End | 5 | 341893 | 13.333 | 13.549 | -0.213 | -0.332 | -0.135 | 0.020 | 0.625 |
| End | 15 | 288446 | 22.644 | 22.974 | -0.343 | -0.481 | -0.214 | 0.068 | 0.625 |
| End | 30 | 244410 | 30.584 | 31.012 | -0.431 | -0.551 | -0.312 | 0.023 | 0.625 |
| End | 60 | 176805 | 40.116 | 40.482 | -0.386 | -0.564 | -0.208 | 0.270 | 0.625 |
| Start | 1 | 367351 | 3.689 | 3.023 | 0.669 | 0.566 | 0.780 | 0.020 | 0.625 |
| Start | 5 | 330065 | 10.873 | 10.807 | 0.076 | -0.060 | 0.189 | 0.326 | 0.625 |
| Start | 15 | 278114 | 20.331 | 20.655 | -0.331 | -0.459 | -0.227 | 0.020 | 0.625 |
| Start | 30 | 235912 | 28.486 | 28.899 | -0.420 | -0.500 | -0.339 | 0.020 | 0.625 |
| Start | 60 | 170203 | 38.346 | 38.669 | -0.339 | -0.531 | -0.147 | 0.270 | 0.625 |

The 15-minute complete pairs account for roughly one quarter of all detected intervals. Results apply to that matched subset. No comparison passes the block-adjusted 5% threshold. The short-horizon sign depends on the candle clock. Do not choose the clock by its favorable result.

## Figure 3 | Cumulative intersections with censoring

![Date-averaged Kaplan-Meier contact estimates](reach/reach.png)

[Vector figure](reach/reach.pdf). Shading shows pointwise descriptive 95% bands. Curves use the available risk sets and thus differ from complete-window percentages.

## Conditional logistic analysis at 15 minutes

| Bar label | Discordant pairs | Zone odds ratio | Close gap OR | Log volatility OR | Signed imbalance OR |
|---|---|---|---|---|---|
| End | 42945 | 0.960 | 0.961 | 0.618 | 2.712 |
| Start | 39062 | 0.963 | 0.967 | 0.535 | 1.529 |

Both adjusted zone odds ratios are below one. Treat these as descriptive sensitivity estimates. The paired date tests above address the unadjusted rate differences.

## Sensitivity to direction and repeated observations

| Bar label | Subset | Pairs | Daily gap pp | Positive dates |
|---|---|---|---|---|
| End | Bid | 147029 | -0.190 | 3 |
| End | Ask | 141417 | -0.495 | 2 |
| End | Earlier controls | 143898 | -0.937 | 0 |
| End | Earlier by 16+ min | 26841 | -1.042 | 2 |
| End | Close distance within 1 tick | 172488 | -0.355 | 1 |
| End | Every 5 min | 57037 | -0.148 | 4 |
| End | Every 15 min | 18934 | 0.688 | 7 |
| Start | Bid | 142011 | -0.297 | 0 |
| Start | Ask | 136103 | -0.362 | 2 |
| Start | Earlier controls | 138655 | -1.029 | 0 |
| Start | Earlier by 16+ min | 25956 | -1.192 | 1 |
| Start | Close distance within 1 tick | 50079 | -0.319 | 3 |
| Start | Every 5 min | 54433 | -0.292 | 2 |
| Start | Every 15 min | 17678 | 0.334 | 7 |

The 15-minute clock subsample changes the sign under both conventions. This subsample uses only minute marks 00, 15, 30 and 45. It changes time composition as well as spacing. The earlier-by-16 subset avoids overlap between paired 15-minute outcome windows.

## Density quintiles at 15 minutes

| Bar label | Quintile | Pairs | Median relative density | Median distance ticks | Zone % | Control % |
|---|---|---|---|---|---|---|
| End | 1 | 57690 | 1.693 | 34.500 | 15.582 | 15.455 |
| End | 2 | 57689 | 2.159 | 30.000 | 24.096 | 23.965 |
| End | 3 | 57689 | 2.802 | 22.500 | 32.901 | 33.129 |
| End | 4 | 57689 | 3.884 | 26.500 | 24.008 | 24.561 |
| End | 5 | 57689 | 6.370 | 35.000 | 16.634 | 17.762 |
| Start | 1 | 55623 | 1.689 | 35.000 | 14.138 | 14.010 |
| Start | 2 | 55623 | 2.147 | 31.500 | 21.272 | 21.248 |
| Start | 3 | 55622 | 2.808 | 26.500 | 29.440 | 29.508 |
| Start | 4 | 55623 | 3.929 | 27.500 | 21.477 | 22.084 |
| Start | 5 | 55623 | 6.430 | 35.500 | 15.330 | 16.423 |

Quintiles are descriptive within each matched sample. Density and distance can co-vary. These rows do not identify a causal density effect.

[Full horizon tests](reach/horizons.csv) | [Subset checks](reach/sensitivity.csv)