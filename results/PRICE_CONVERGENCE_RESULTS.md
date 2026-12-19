# H2 | Subsequent price convergence

**The 15-minute results do not support a general price-attraction effect.** Zones were reached slightly less frequently than matched intervals. The sign changes in some timing sensitivities. This evidence does not establish repulsion. The local trade audit supports end-labelled candles.

[Methods and matching assumptions](PRICE_CONVERGENCE.md) | [H1](CLUSTERING_RESULTS.md)

## Table 3 | Matched reach rates

Zone and control percentages pool all complete pairs at each horizon. The primary difference gives equal weight to each test date, so it can differ slightly from the subtraction of pooled rates. Bounds are exploratory 95% block-bootstrap limits in percentage points.

| Minutes | Pairs | Zone % | Control % | Daily gap pp | Low | High | Holm p | Block Holm p |
|---|---|---|---|---|---|---|---|---|
| 1 | 380216 | 6.254 | 6.414 | -0.156 | -0.194 | -0.124 | 0.068 | 0.625 |
| 5 | 341893 | 13.333 | 13.549 | -0.213 | -0.332 | -0.135 | 0.020 | 0.625 |
| 15 | 288446 | 22.644 | 22.974 | -0.343 | -0.481 | -0.214 | 0.068 | 0.625 |
| 30 | 244410 | 30.584 | 31.012 | -0.431 | -0.551 | -0.312 | 0.023 | 0.625 |
| 60 | 176805 | 40.116 | 40.482 | -0.386 | -0.564 | -0.208 | 0.270 | 0.625 |

The 15-minute complete pairs account for roughly one quarter of all detected intervals. Results apply to that matched subset. No comparison passes the block-adjusted 5% threshold.

## Figure 3 | Cumulative intersections with censoring

![Date-averaged Kaplan-Meier contact estimates](reach/reach.png)

[Vector figure](reach/reach.pdf). Shading shows pointwise descriptive 95% bands. Curves use the available risk sets and thus differ from complete-window percentages.

## Conditional logistic analysis at 15 minutes

| Discordant pairs | Zone odds ratio | Close gap OR | Log volatility OR | Signed imbalance OR |
|---|---|---|---|---|
| 42945 | 0.960 | 0.961 | 0.618 | 2.712 |

At equal covariate values the estimated contact odds were 4.0% lower for zones. These are descriptive odds differences, distinct from percentage-point differences in contact rates. The paired date tests above address the unadjusted rate differences.

## Sensitivity to direction and repeated observations

| Subset | Pairs | Daily gap pp | Positive dates |
|---|---|---|---|
| Bid | 147029 | -0.190 | 3 |
| Ask | 141417 | -0.495 | 2 |
| Earlier controls | 143898 | -0.937 | 0 |
| Earlier by 16+ min | 26841 | -1.042 | 2 |
| Close distance within 1 tick | 172488 | -0.355 | 1 |
| Every 5 min | 57037 | -0.148 | 4 |
| Every 15 min | 18934 | 0.688 | 7 |

The 15-minute clock subsample changes the sign. This subsample uses only minute marks 00, 15, 30 and 45. It changes time composition as well as spacing. The earlier-by-16 subset avoids overlap between paired 15-minute outcome windows.

## Density quintiles at 15 minutes

| Quintile | Pairs | Median relative density | Median distance ticks | Zone % | Control % |
|---|---|---|---|---|---|
| 1 | 57690 | 1.693 | 34.500 | 15.582 | 15.455 |
| 2 | 57689 | 2.159 | 30.000 | 24.096 | 23.965 |
| 3 | 57689 | 2.802 | 22.500 | 32.901 | 33.129 |
| 4 | 57689 | 3.884 | 26.500 | 24.008 | 24.561 |
| 5 | 57689 | 6.370 | 35.000 | 16.634 | 17.762 |

Quintiles are descriptive within each matched sample. Density and distance can co-vary. These rows do not identify a causal density effect.

[Full horizon tests](reach/horizons.csv) | [Subset checks](reach/sensitivity.csv)

[Supplementary distance, arrival and movement tests](reach/paths.csv) use complete 15-minute windows. See the [path methodology](../docs/CLUSTERING_METHODS_PAPER.md#subsequent-price-convergence) and [Table S1](CLUSTERING_PAPER_APPENDIX.md#supplementary-analyses-of-contact-timing).

[Five-minute size and distance analysis](CLUSTERING_PAPER_APPENDIX.md#does-size-matter-more-near-the-market) · [Daily observations](reach/size_distance_days.csv) · [Interaction tests](reach/size_distance_tests.csv).

[Discrete-time hazard model](CLUSTERING_PAPER_APPENDIX.md#does-current-zone-visibility-predict-first-contact) · [Specification](CLUSTERING_PAPER_APPENDIX.md#a6-discrete-time-first-contact) · [Daily coefficients](reach/hazard_days.csv)

[Directional attraction](../docs/CLUSTERING_RESULTS_PAPER.md#directional-attraction) compares closing trades with quote midpoints. [Numerical results](reach/attraction.csv).
