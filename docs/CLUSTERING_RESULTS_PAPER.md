# Liquidity concentrations and subsequent price convergence

## Identification and model comparison

Across all 390 security-days from 18 to 31 October 2023, we observed 186,994 security-minutes and 1,150,036 retained intervals. The 101 invalid fits contributed zero detections and were excluded from contact matching. Both walk-forward designs selected the ten-component diagonal Gaussian mixture (GMM) with guarded merging in every fold. Its daily Eval ranged from 23.739 to 24.921 points. It remained the leading clustering specification after omitting any one security or date.

**Table 2. Concentration and overlap by clustering family**

| Specification | Zones/min | Volume % | Span % | Overlap % | ELC | Eval |
|---|---:|---:|---:|---:|---:|---:|
| GMM 10 diagonal | 6.152 | 38.259 | 13.793 | 2.413 | 24.466 | 24.309 |
| K-means 10 | 3.945 | 38.524 | 15.699 | 0.001 | 22.825 | 22.825 |
| OPTICS 3, ξ = 0.05 | 8.961 | 34.698 | 11.954 | 0.000 | 22.743 | 22.743 |
| HDBSCAN 3, 2 | 6.954 | 35.428 | 12.943 | 0.019 | 22.485 | 22.484 |
| DBSCAN 1.1, 2 | 5.707 | 27.462 | 8.318 | 0.000 | 19.144 | 19.144 |
| Single prices | 18.723 | 46.800 | 16.140 | 0.000 | 30.660 | 30.660 |

*Each family is represented by its highest-ranked guarded specification. Parameter order follows Table 1. Volume and span measure the shares of displayed depth and ticks enclosed by retained zones. Overlap is the percentage of valid minutes with intersecting eligible intervals before final separation. ELC and Eval are in points. The single-price benchmark has no merging stage.*

**Figure 2. All 32 specifications ranked by guarded Eval**

![Filter and Guarded Eval for all clustering specifications](../results/report/ranking_comparison.png)

[Vector figure](../results/report/ranking_comparison.pdf) · [Full numerical results](../results/CLUSTERING_PAPER_APPENDIX.md)

## Why the processing rule matters

**Table 3. Processing the same diagonal GMM assignments**

| GMM rule | Raw nesting % | Eligible nesting % | Overlap % | Affected % | ELC | Eval |
|---|---:|---:|---:|---:|---:|---:|
| Filter | 92.439 | 9.921 | 11.760 | 1.768 | 24.538 | 24.109 |
| Guarded | 92.439 | 0.002 | 2.413 | 0.581 | 24.466 | 24.309 |

*Nesting and overlap columns measure the incidence of at least one such pair in valid minutes. Affected is the mean percentage of eligible groups involved in overlap, conditional on having eligible groups. Eval averages minute-level products. Multiplying the two reported means would give a different result.*

Guarded merging reduced eligible overlap by 9.35 percentage points. Filter retained a small ELC advantage, but the overlap penalty reversed the ranking. Both rules eliminated final intersections by construction.

**Table 4. Guarded GMM minus each comparator, in Eval points**

| Comparator | Daily ΔEval | Block ΔEval | Dates won | Assets won |
| --- | ---: | ---: | ---: | ---: |
| Filter GMM | +0.200<sup>***</sup> | +0.200 | 10/10 | 30/39 |
| Guarded K-Means | +1.484<sup>***</sup> | +1.484 | 10/10 | 27/39 |
| Single prices | -6.351<sup>***</sup> | -6.351 | 0/10 | 0/39 |

Stars denote Holm-adjusted two-sided p-values below 0.10 (∗), 0.05 (∗∗) and 0.01 (∗∗∗). Daily and block columns repeat the same estimate with separate tests over ten dates and five two-session blocks. An unstarred tested difference has p ≥ 0.10. Holm adjustment covers three comparisons. [Appendix A](../results/CLUSTERING_PAPER_APPENDIX.md) reports p-values and uncertainty intervals.

Individual prices captured more concentration and retained about three times as many intervals. With an exploratory ten-interval cap, GMM led on all ten dates, averaging 24.440 versus 23.309 points of unadjusted ELC. We retained GMM for prediction because it represented depth with fewer intervals.

## Structure and persistence

**Table 5. Guarded GMM zones by book side**

| Side | Intervals | Zones/min | Width in ticks | Relative density | Volume % |
|---|---:|---:|---:|---:|---:|
| Bid | 578,534 | 3.094 | 2.593 | 3.503 | 38.256 |
| Ask | 571,502 | 3.056 | 2.572 | 3.319 | 38.269 |

*Width and relative density weight intervals equally. Density compares assigned depth per tick with the side average. Counts and coverage average across retained minutes. Table 2 weights securities and dates equally.*

**Table 6. Concentration within the original boundaries**

| Time | Eval | Change in points | Relative change |
| --- | ---: | ---: | ---: |
| Detection | 24.332 | 0.000 | 0.00% |
| +1 min | 19.177 | -5.154 | -21.18% |
| +5 min | 14.399 | -9.932 | -40.82% |
| +15 min | 11.247 | -13.085 | -53.78% |

*The 180,447 minutes observed at all horizons share a common baseline. The initial overlap penalty remains fixed. Changes use unrounded scores.*

Single ticks accounted for 53.789% of zones on average. Concentration declined by more than half within fifteen minutes. **H1 receives partial support.** Localized depth was consistently identifiable, but the paired tests compare methods and cannot establish cluster significance against randomized books.

## Subsequent price convergence

We ask whether prices reach a detected zone more often than a matched interval without a detected zone. Each pair comprises one zone and its control, observed at different minutes. We follow each from its own starting minute. A contact at minute three counts toward the five-minute and longer horizons when follow-up is complete.

**Table 7. Percentage of detected zones and matched controls reached within each horizon**

| Min | Pairs | Zone hit % | Control hit % | Δ daily test | Δ block test |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 380,216 | 6.254 | 6.414 | -0.156<sup>*</sup> | -0.156 |
| 5 | 341,893 | 13.333 | 13.549 | -0.213<sup>**</sup> | -0.213 |
| 15 | 288,446 | 22.644 | 22.974 | -0.343<sup>*</sup> | -0.343 |
| 30 | 244,410 | 30.584 | 31.012 | -0.431<sup>**</sup> | -0.431 |
| 60 | 176,805 | 40.116 | 40.482 | -0.386 | -0.386 |

*Min gives the follow-up horizon. Pairs counts observations with complete follow-up for both intervals. The two hit rates pool all pairs. The last two columns report the same difference in percentage points with different significance tests.*

**Reading the 15-minute row.** Among 288,446 pairs, prices reached 22.644% of detected zones and 22.974% of controls within fifteen minutes. The pooled gap was −0.330 percentage points. Computing the zone-minus-control gap separately each day and averaging the ten days equally gives −0.343 points. A positive difference would favor H2. The negative difference here indicates slightly fewer contacts with detected zones.

Stars denote Holm-adjusted two-sided p-values below 0.10 (∗), 0.05 (∗∗) and 0.01 (∗∗∗). Daily and block columns repeat the same estimate with separate tests over ten dates and five two-session blocks. An unstarred tested difference has p ≥ 0.10. Holm adjustment covers the original ten timing comparisons.

**Figure 3. Cumulative probability of price contact**

![Contact probabilities for zones and matched controls](../results/reach/reach.png)

*The curves include observed follow-up until contact or censoring. Table 7 requires complete windows for both members. Shading shows pointwise descriptive 95% bands.* [Vector figure](../results/reach/reach.pdf)

At fifteen minutes, only about one quarter of detected intervals entered the comparison. The adjusted conditional odds ratio was 0.960. Sampling every fifteen minutes reversed the direction of the difference. No comparison reached 5% significance under the block tests. Contact rates provide no clear evidence of attraction or repulsion.

## Conditional attraction

**Figure 4. Excess probability of contact within 15 minutes, in percentage points**

![Matched contact differences by size, distance, density and prior persistence](../results/reach/conditional.png)

*Quartile 1 denotes the nearest, smallest or least dense observations. Green indicates more contacts than controls and brown fewer. Persistence requires overlap in all three preceding minutes. [Vector figure](../results/reach/conditional.pdf) · [Appendix A12](../results/CLUSTERING_PAPER_APPENDIX.md#a12-conditional-attraction)*

All 39 securities contributed to the 288,446 matched pairs at 15 minutes. Nearby, large, dense zones had the highest contact rate among the eight median-based groups (58.62%). Their controls were reached even more often (60.86%). Nearby large zones of lower density showed a much smaller difference in the opposite direction (+0.23 points). These patterns offer no consistent evidence that higher concentration attracts prices.

**Table 7b. Contact within 15 minutes by nearby competitors and focal volume rank**

| Other nearby zones | Focal rank | Pairs | Assets | Zone % | Control % | Gap (pp) |
|---|---|---:|---:|---:|---:|---:|
| None | Unranked | 1,057 | 31 | 75.22 | 75.97 | -0.75 |
| Same side only | Largest | 488 | 32 | 63.63 | 67.61 | -3.98 |
| Same side only | Smaller | 870 | 32 | 45.69 | 50.41 | -4.72 |
| Opposite side only | Largest | 9,928 | 38 | 73.26 | 72.79 | +0.47 |
| Opposite side only | Smaller | 17,788 | 38 | 60.72 | 60.85 | -0.13 |
| Both sides | Largest | 10,474 | 38 | 64.53 | 66.19 | -1.66 |
| Both sides | Smaller | 65,482 | 39 | 42.43 | 43.40 | -0.96 |

*All 106,087 focal zones are nearby. Side is relative to the focal zone. Rates weight the ten dates equally. Gaps subtract matched control rates before rounding. [Full numerical tables for Figure 4 and all rival configurations](../results/reach/CONTACT_TABLES.md).*

Among zones with nearby competitors, prices reached 68.69% of local volume leaders and 46.34% of smaller zones. The corresponding controls reached 69.34% and 47.16%. The difference between the two contact gaps was only +0.17 percentage points (adjusted p = 0.832). The small positive gap for leaders facing only opposite-side competition disappeared when competitors were present on both sides.

The contact gap was +0.69 points when sampling at quarter hours, but only six of fifteen possible starting minutes produced positive differences. Conclusions drawn from a single sampling grid would therefore be sensitive to its alignment.

**Table 7c. Probability that the midpoint ends closer to the original interval**

| Minutes | Assets | Matched pairs | Zone % | Control % | Gap (pp) |
|---:|---:|---:|---:|---:|---:|
| 1 | 39 | 380,131 | 45.41 | 45.90 | -0.49* |
| 5 | 39 | 341,843 | 45.68 | 46.21 | -0.53** |
| 15 | 39 | 288,383 | 43.79 | 44.41 | -0.61* |
| 30 | 37 | 244,337 | 41.59 | 42.15 | -0.57 |
| 60 | 35 | 176,738 | 38.90 | 39.37 | -0.47** |

*Each matched pair receives equal weight. Gaps use unrounded rates. One and two stars denote adjusted daily p below 0.10 and 0.05. No two-day block contrast reaches 10%. [Conditional contact and convergence tables](../results/reach/CONVERGENCE_TABLES.md).*

At 15 minutes the midpoint ended closer less frequently for detected zones than for controls. Scaling distance changes by the initial distance gave a small positive gap (+0.60 percentage points, adjusted p = 1.00), whereas scaling by the initial midpoint gave a negative gap (-0.223 basis points). The evidence for H2 remains weak across these measures.

A broader [exploratory screen](../results/reach/COMBINATIONS.md) found positive gaps on all four outcomes at all horizons for 129 of 24,763 overlapping configurations. The ten dates cannot resolve significance across this search.

At 15 minutes, [maximum progress](../results/reach/FIRST_PASSAGE.md) averaged 45.26% for zones and 45.61% for controls. Prices reached or crossed 22.73% and 23.08% of targets respectively. Among 21,994 pairs where both arrivals took more than one minute and occurred within fifteen, path efficiency was nearly identical (60.40% versus 60.49%).

## Directional attraction

**Table 8. Price movement toward the side with greater proximity-weighted volume**

| Price and signal | Min | Toward % | Away % | Flat % | Signed bp |
|---|---:|---:|---:|---:|---:|
| Trades | 1 | 49.33 | 34.85 | 15.82 | +1.052<sup>**</sup> |
| Trades | 5 | 49.70 | 42.99 | 7.31 | +1.018<sup>**</sup> |
| Trades | 15 | 49.60 | 46.04 | 4.36 | +0.977<sup>**</sup> |
| Midpoint, same signal | 1 | 45.10 | 45.36 | 9.54 | -0.028 |
| Midpoint, same signal | 5 | 47.65 | 48.16 | 4.19 | -0.113 |
| Midpoint, same signal | 15 | 48.41 | 49.09 | 2.50 | -0.127 |
| Midpoint, all zones | 1 | 43.89 | 44.62 | 11.48 | -0.075 |
| Midpoint, all zones | 5 | 47.64 | 47.69 | 4.67 | -0.094 |
| Midpoint, all zones | 15 | 48.52 | 48.73 | 2.75 | -0.113 |

*Positive returns indicate movement toward the stronger side. The three panels contain 130,475, 130,456 and 178,052 security-minutes respectively. Two stars indicate adjusted daily p < 0.05. No block comparison reaches 10%. [Appendix A7](../results/CLUSTERING_PAPER_APPENDIX.md#a7-directional-attraction) reports the full estimates.*

Closing trades moved toward the stronger side more often than away from it. The mean signed return was +1.052 basis points after one minute and +0.977 after fifteen. With the same directional signal and nearly identical observations, the corresponding midpoint returns were −0.028 and −0.127 basis points. Including all retained zones yielded a similar midpoint result.

Greater imbalance did not consistently predict stronger movement toward the dominant side. At 15 minutes the mean signed midpoint return was −0.110 basis points in the weakest decile and −0.139 in the strongest. Adding intensity and persistence to the benchmark left forecast error virtually unchanged ([Appendix A8](../results/CLUSTERING_PAPER_APPENDIX.md#a8-intensity-and-persistence)).

When weights reflected volume, width and location, the combined signal pointed away from the strongest individual zone in 20,779 of 176,098 observations (11.8%). In those cases, signed midpoint returns toward the combined signal averaged +0.023, +0.057 and −0.187 basis points at 1, 5 and 15 minutes. The direction varied with the horizon ([Appendix A10](../results/CLUSTERING_PAPER_APPENDIX.md#a10-competing-liquidity-zones)).

Refreshing zones did not improve directional alignment. At five-minute intervals, prices reversed after 48.51% of side switches compared with 49.01% when dominance persisted, conditional on previous movement toward the dominant side ([Appendix A11](../results/CLUSTERING_PAPER_APPENDIX.md#a11-refreshing-zones-and-price-reversals)).

**H2 receives no robust support.** The positive pattern in trades disappears when we measure changes in the midpoint between the best quotes. This is consistent with trades alternating between bid and ask while quotes change little. The comparison cannot identify that mechanism conclusively. The directional measure was developed after examining October contact rates and requires independent replication.

At 15 minutes, among 21,994 pairs where both paths reached the boundary after the first minute, mean speed was 2.623 ticks per minute for zones and 2.635 for controls. Path efficiency averaged 60.40% and 60.49%, respectively. These conditional comparisons provide little indication of faster or more direct movement. [First-passage analysis](../results/reach/FIRST_PASSAGE.md).

### Conditional first passage

Among zones in the nearest distance quartile that ranked first in volume and lay on the deeper side of the book, 86.75% were reached within 15 minutes versus 86.27% of controls. Mean maximum progress was 89.96% versus 90.20%. Among 506 paired multi-minute arrivals, prices approached at 1.16 versus 1.27 ticks per minute with 46.28% versus 49.89% path efficiency. High contact probability alone therefore offers limited support for H2. [Exploratory rankings](../results/reach/PATH_RANKINGS.md) identify other configurations with positive differences on all four measures. They require independent confirmation.
