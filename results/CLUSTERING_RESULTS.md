# H1 | Liquidity-zone identification, corrected October panel

**H1 receives partial support.** The ten-component diagonal Gaussian mixture (GMM) with guarded merging was selected in all ten rolling windows and all ten expanding windows under adjusted Eval. Both designs tested the same dates. The unrestricted single-price benchmark achieved higher concentration with about three times as many intervals. We retain guarded GMM as a compact target for reconstruction. The evidence establishes consistency within October but leaves significance against a randomized book untested.

## Panel and validation

Export 120875 contains all 39 securities on all 22 dates. Every asset-day reproduced the exported count, ELC and adjusted Eval from the corrected report. The test period covers 18-31 October 2023, 186,994 retained minutes, 101 invalid fits and 1,150,036 retained intervals. Invalid fits contribute zero detections to the structural summaries and are excluded from contact matching. The correction restored 16 missing asset-days and 10,492 test minutes. Relative to run 120730 the winner stayed the same and its mean adjusted Eval moved from 24.098 to 24.309 points.

## Figure 2 | All configurations ordered by Guarded Eval

![Filter and Guarded adjusted Eval](report/ranking_comparison.png)

[Vector figure](report/ranking_comparison.pdf) | [Complete ranking](report/ranking_comparison.csv) | [Fold selections](adjusted_wf/folds.csv)

The ranking averages minute-level ELC multiplied by the unaffected fraction of eligible clusters, with equal weights across available assets within day and across days. The single-price reference is evaluated separately. Full merging was excluded from the comparison.

| Window | Selection objective | Setting | Rule | Folds | Test Eval |
|---|---|---|---|---|---|
| expanding | eval_cluster | gmm_k10_diag | guarded | 10 | 24.309 |
| expanding | quality | gmm_k10_diag | filter | 10 | 24.109 |
| rolling | eval_cluster | gmm_k10_diag | guarded | 10 | 24.309 |
| rolling | quality | gmm_k10_diag | filter | 10 | 24.109 |

**Why the overlap adjustment matters.** Selecting on ELC alone favored Filter. Its mean ELC was 24.538 points versus 24.466 for Guarded. After multiplying each minute by the unaffected share of eligible groups, the ordering reversed. Guarded led by 0.200 points. The 2.413% incidence below measures minutes containing any eligible overlap. It is a different denominator from the fraction of groups affected within each minute.

**Comparison across families.** The highest Guarded Eval in each family was 24.309 for diagonal GMM (10 components), 22.825 for K-means (10 groups), 22.743 for OPTICS (3 samples, xi 0.05), 22.484 for HDBSCAN (size 3, 2 samples) and 19.144 for DBSCAN (radius 1.1, 2 samples). The second-ranked individual setting was diagonal GMM with eight components at 22.866 points. These are fixed-setting test summaries. The walk-forward choices above used only earlier sessions.

## Table 2 | Zone characterization

| Side | Intervals | Per minute | Width ticks | Midpoint to nearest edge, ticks | Relative density | Side volume covered % |
|---|---|---|---|---|---|---|
| Bid | 578534 | 3.094 | 2.593 | 26.832 | 3.503 | 38.256 |
| Ask | 571502 | 3.056 | 2.572 | 23.115 | 3.319 | 38.269 |

Width, distance and density are interval-weighted. Counts and enclosed side volume average over all retained minutes. The two sides use distinct volume denominators.

### Exact adjusted persistence

For 180,447 minutes with all three horizons observed, hold the original boundaries and original overlap weight fixed. Multiply future ELC by this weight before aggregation. Future volume is measured in the initial price range. Equal-weight asset-day means are averaged by date. Persistence measures concentration at those prices, without identifying individual resting orders.

| Horizon | Adjusted Eval | Change (pp) | Relative change % |
|---|---|---|---|
| Detection | 24.332 | 0.000 | 0.000 |
| +1 min | 19.177 | -5.154 | -21.183 |
| +5 min | 14.399 | -9.932 | -40.820 |
| +15 min | 11.247 | -13.085 | -53.778 |

[Daily persistence](reach/persistence.csv) | [H2 matched price convergence](PRICE_CONVERGENCE_RESULTS.md)

## Supplementary reviewer checks

### Sample and estimand (R1-G3, R2-2.3)

The ten test dates contain 390 of 390 possible asset-days and 186,994 retained asset-minutes. 10 observed asset-days have fewer than 481 minutes. The table below describes daily averages for each security. Percentiles therefore describe variation across asset-days, not the distribution of individual zones. Test means weight available assets equally within each date and then dates equally. Counts refer to the two sides together.

| Guarded diagonal GMM, K=10 | N | Test mean | SD | P5 | Median | P95 |
|---|---|---|---|---|---|---|
| Retained zones | 390 | 6.152 | 1.447 | 4.160 | 5.835 | 8.657 |
| Width (ticks) | 390 | 2.577 | 0.617 | 1.507 | 2.671 | 3.465 |
| Gap (ticks) | 390 | 13.668 | 5.478 | 5.982 | 13.435 | 22.325 |
| Relative density | 390 | 3.337 | 0.909 | 2.566 | 3.121 | 4.552 |
| Assigned levels per tick | 390 | 0.980 | 0.026 | 0.928 | 0.992 | 0.999 |
| Single-tick zones (%) | 390 | 53.789 | 9.047 | 39.998 | 52.921 | 70.385 |
| Minutes above ten zones (%) | 390 | 2.145 | 5.572 | 0.000 | 0.000 | 13.836 |
| Minutes with both sides (%) | 390 | 99.921 | 1.058 | 99.886 | 100.000 | 100.000 |
| Enclosed volume (%) | 390 | 38.259 | 5.155 | 30.861 | 37.709 | 48.117 |
| Price span (%) | 390 | 13.793 | 1.524 | 11.439 | 13.780 | 16.282 |
| Raw nesting incidence (%) | 390 | 92.439 | 11.165 | 67.037 | 98.005 | 100.000 |
| Eligible nesting incidence (%) | 390 | 0.002 | 0.021 | 0.000 | 0.000 | 0.000 |
| Eligible overlap incidence (%) | 390 | 2.413 | 1.999 | 0.000 | 2.119 | 5.936 |
| ELC (points) | 390 | 24.466 | 4.744 | 18.410 | 23.758 | 33.407 |
| Adjusted Eval (points) | 390 | 24.309 | 4.691 | 18.335 | 23.623 | 33.141 |

The SD uses the sample of available asset-day means. Uncovered volume includes rejected candidates and cannot be interpreted as algorithmic noise. Final zones have a one-tick separation requirement on each side. Preselection overlap diagnoses how often that constraint matters.

### Does clustering outperform simple price levels? (R1-G2, R2-2.1)

The single-price rule applies the same concentration and separation criteria to individual ticks. The top-ten sensitivity caps both methods at ten retained intervals in total by assigned volume. It compares ELC because the archive contains no adjusted top-ten score. The cap is a maximum, so realized counts can still differ.

| Rule | Zones | Volume % | Span % | Eval | ELC | Top-ten ELC | Top-ten coverage % |
|---|---|---|---|---|---|---|---|
| Guarded GMM | 6.152 | 38.259 | 13.793 | 24.309 | 24.466 | 24.440 | 38.216 |
| Filter GMM | 6.357 | 37.671 | 13.133 | 24.109 | 24.538 | 24.510 | 37.626 |
| Guarded K-Means | 3.945 | 38.524 | 15.699 | 22.825 | 22.825 | 22.824 | 38.524 |
| Single prices | 18.723 | 46.800 | 16.140 | 30.660 | 30.660 | 23.309 | 33.182 |

Guarded GMM minus single prices averaged -6.194 ELC points without a cap and +1.131 points at the ten-interval cap. At that cap GMM led on 10 of ten dates and 22 of 39 assets. The cap was examined after reviewing the unrestricted results. Treat this as a sensitivity analysis. Neither comparison measures execution performance.

### Supplementary unadjusted concentration of the original intervals (R2-2.4)

Freeze the detected boundaries and remeasure concentration at the same prices. Each row uses minutes with all three future measurements available. Report ELC in points and the relative change from the matched initial ELC. This measures displayed liquidity remaining in a price range. It cannot identify the same orders, price contact or execution.

| Rule | Available % | Initial | +1 | +5 | +15 | Change 1 % | Change 5 % | Change 15 % |
|---|---|---|---|---|---|---|---|---|
| Guarded GMM | 96.505 | 24.489 | 19.302 | 14.496 | 11.320 | -21.181 | -40.808 | -53.775 |
| Filter GMM | 96.505 | 24.568 | 19.259 | 14.283 | 11.126 | -21.610 | -41.865 | -54.712 |
| Guarded K-Means | 96.505 | 22.831 | 18.260 | 13.615 | 10.016 | -20.021 | -40.367 | -56.129 |
| Single prices | 96.505 | 30.673 | 24.100 | 18.420 | 14.449 | -21.428 | -39.945 | -52.894 |

### Sensitivity to missing observations and influential assets (R1-1.4)

| Sample | Asset-days | Assets | Leader | Eval | Gap to second (pp) |
|---|---|---|---|---|---|
| Available | 390 | 39 | gmm_k10_diag/guarded | 24.309 | 0.200 |
| All ten dates | 390 | 39 | gmm_k10_diag/guarded | 24.309 | 0.200 |
| 481 minutes | 380 | 39 | gmm_k10_diag/guarded | 24.185 | 0.197 |

Guarded GMM led in 10 of 10 leave-one-date-out comparisons. These checks hold configurations fixed and measure ranking sensitivity.

Guarded GMM led in 39 of 39 leave-one-asset-out comparisons. These checks hold configurations fixed and measure ranking sensitivity.

### Paired uncertainty (R1-1.4, R2-2.3, R2-2.4)

Differences below subtract each comparator from Guarded GMM on matched asset-days. Average across assets within date. Resample five adjacent two-session blocks with replacement 20,000 times (seed 42) for descriptive percentile intervals. The sign-flip tests use ten dates and five blocks respectively. Holm adjustment spans these three exploratory comparisons only. Selection used the same panel, so these intervals omit selection uncertainty. Five blocks yield a minimum two-sided p of 0.0625.

| Comparator | Gain pp | Lower 95% | Upper 95% | Assets won | Days won | Holm p | Block Holm p |
|---|---|---|---|---|---|---|---|
| Filter GMM | 0.200 | 0.168 | 0.233 | 30 | 10 | 0.006 | 0.188 |
| Guarded K-Means | 1.484 | 1.151 | 1.772 | 27 | 10 | 0.006 | 0.188 |
| Single prices | -6.351 | -6.506 | -6.183 | 0 | 0 | 0.006 | 0.188 |

### Market conditions (R1-1.4, R2-2.5)

For each security, split days at the median of its first ten sessions. Realized volatility is the square root of summed squared within-day log close changes. Volume sums traded volume. Use bars stamped 09:00 through 17:00 local time, excluding overnight returns. Regimes use the full day and serve only as retrospective descriptions. The daily OHLCV window can include minutes absent from the book sample. Differences can reflect sample composition.

| Variable | Training median | Asset-days | Zones | Width | Volume % | Eval |
|---|---|---|---|---|---|---|
| volatility | At or below | 147 | 6.027 | 2.536 | 38.267 | 24.269 |
| volatility | Above | 243 | 6.217 | 2.596 | 38.510 | 24.549 |
| volume | At or below | 123 | 5.866 | 2.489 | 38.427 | 24.363 |
| volume | Above | 267 | 6.281 | 2.586 | 38.524 | 24.583 |

### Interpretation and remaining evidence

Price enters the partition itself. A one-way ANOVA on those prices is descriptive and cannot independently establish economic validity. The Filter versus Guarded comparison isolates postprocessing for the same assignments. It provides no evidence about removing smoothing, peak amplification or volume weighting. Those inputs were held fixed.

GMM is a provisional representation for compact zone reconstruction. The single-price benchmark belongs in the main results. Report any advantage in compactness alongside the cost in concentration. Avoid claims about causal attraction, fills, transaction costs or markets beyond this October panel.

[Asset-day data](review/asset_days.csv) | [Paired tests](review/paired.csv)
