# Identification of liquidity zones and subsequent price convergence

## Order book observations

Motivated by the correspondence between book depth peaks and support or resistance levels ([Kavajecz and Odders-White, 2004](https://doi.org/10.1093/rfs/hhg057)), we define a liquidity zone as a narrow interval containing a disproportionate share of displayed depth on one side of the book. We assess identification stability (H1) and subsequent price convergence (H2).

For 39 securities over 22 sessions from 2 to 31 October 2023, we retain the last observed book each minute between 09:00 and 17:00 local time. We remove duplicates, apply security-specific price limits around the best quotes and exclude books missing either side or containing fewer than nine price-side combinations. We measure distances in ticks using fixed increments for 32 securities and empirical price-dependent increments for seven.

## From displayed depth to candidate zones

Each minute, we estimate a volume-weighted Gaussian kernel density on each side with a bandwidth of 1.5 ticks. We multiply the density at each price by displayed quantity and rescale the product to the unit interval within the book. Local maxima in a centered five-row window appear three times during fitting. Volume calculations count each level once.

We fit five clustering algorithms independently at each minute. Their inputs are price in ticks and rescaled depth multiplied by $\sqrt{10}$. DBSCAN and HDBSCAN also receive a side indicator coded as $\pm100{,}000$ to separate bids and asks. We fit the other models separately by side. Density-based methods can leave isolated levels unassigned. For every method, we project each group onto the inclusive interval between its lowest and highest assigned prices.

**Table 1. Clustering specifications evaluated at each minute**

| Model | Parameter combinations | Settings |
|---|---|---:|
| HDBSCAN | Minimum group size 3, 5 or 8 × minimum samples 2 or 4 | 6 |
| DBSCAN | Radius 1.1, 1.5 or 2.1 × minimum samples 2 or 4 | 6 |
| OPTICS | Minimum samples 3 or 5 × extraction threshold ξ of 0.05 or 0.10 | 4 |
| K-means | 3, 5, 8 or 10 groups per side | 4 |
| Gaussian mixture (GMM) | 3, 5, 8 or 10 components per side × full, diagonal or spherical covariance | 12 |

K-means and GMM use ten and three initializations, respectively, with seed 42. The final zone count varies with eligibility.

## Eligibility, merging and separation

Let $V_s$ denote displayed volume on side $s$ and $N_s$ the number of ticks between its observed price extremes, including empty ticks. A candidate of inclusive width $w$ and assigned volume $v$ qualifies if

$$
w\leq10,\qquad v/V_s\geq0.01,\qquad v/w>1.5\,V_s/N_s.
$$

Single ticks can qualify. We developed these thresholds on October data, limiting independent confirmation.

Projecting groups onto price can produce overlapping intervals. **Filter** evaluates groups separately. **Guarded** starts with the narrowest parent intervals and merges each with its immediate children only when the combined mass and parent width satisfy all three criteria. Otherwise, the groups remain separate. Both rules retain eligible intervals in descending order of volume per tick, requiring an intervening tick between zones on the same side.

## Evaluation and chronological selection

Drawing on the excess-mass approach of [Polonik (1995)](https://www.jstor.org/stable/2242426) and [Goix et al. (2015)](https://proceedings.mlr.press/v38/goix15.html), we construct a study-specific measure of excess liquidity concentration (ELC). For the union $A_s$ of retained ticks, $V_s(A_s)$ includes all displayed volume within the boundaries. We compute

$$
\mathrm{ELC}_t=\frac{1}{2}\sum_s
\left[\frac{V_s(A_s)}{V_s}-\frac{|A_s|}{N_s}\right],
\qquad
\mathrm{Eval}_t=\mathrm{ELC}_t(1-O_t).
$$

ELC measures volume share above tick share. The overlap fraction $O_t$ is the proportion of eligible groups affected by same-side intersections before final separation. We count each nested child and both participants in a partial overlap once per group. Invalid fits and empty selections score zero. We average minute-level products and report percentage points.

We compare 64 model-rule combinations in ten walk-forward folds. The first uses 2-13 October for history, 16-17 October for validation and 18 October for testing. We advance one session per fold, retaining ten historical sessions for rolling windows or all prior history for expanding windows. Both designs use two validation sessions and the same ten one-day tests.

**Figure 1. Walk-forward windows across the 22 October sessions**

![Rolling and expanding windows for folds 1, 2 and 10](../results/report/walk_forward.png)

*Each column is a trading day. Both designs test the same dates. Only the historical window changes.* [Vector figure](../results/report/walk_forward.pdf)

We average minutes within security-days, then days within securities and finally securities equally. We maximize the equally weighted mean of historical and validation Eval, requiring positive scores in both windows and no mixed-side groups. We evaluate the selected configuration the following day, weighting securities equally within dates and dates equally.

Individual prices face identical eligibility and separation criteria. An exploratory comparison caps both methods at ten intervals by assigned volume. We measure persistence at 1, 5 and 15 minutes on a common sample, holding initial boundaries, reference bands and overlap penalties fixed.

## Liquidity attraction

H2 predicts that prices move toward concentrations of displayed liquidity. We examine both the direction of price changes and whether prices reach particular intervals. A price can move toward a zone without reaching it, or touch it and subsequently reverse.

For each minute, we sum the assigned volume of zones on each side, giving greater weight to zones closer to the quote midpoint. For side $s$, let $V_{j,t}$ denote the displayed quantity assigned to zone $j$ and $d_{j,t}$ the distance in ticks from the midpoint to its nearest edge. We define

$$
A_{s,t}=\sum_{j\in s}\frac{V_{j,t}}{1+d_{j,t}},\qquad
S_t=\operatorname{sign}(A_{ask,t}-A_{bid,t}).
$$

A stronger ask side predicts an upward move and a stronger bid side predicts a downward move. We freeze this direction at detection and measure the signed return $10^4 S_t\log(P_{t+h}/P_t)$ after 1, 5 and 15 minutes. Positive values indicate movement toward the stronger side. We report unchanged prices separately. This measure captures direction even if prices subsequently cross the target.

Our first calculation uses closing trades and includes bid zones strictly below the close and ask zones strictly above it. We then follow the quote midpoint using the same direction. Finally, we use the midpoint and all retained zones to avoid conditioning the signal on the last trade. We require positive spreads, eligible zones on both sides, unequal weighted volumes and observations at all three horizons within the session. We average minutes within security-days, then securities within dates and dates equally.

We also divide the difference between weighted ask and bid volume by their sum. The absolute value measures imbalance intensity. We classify a zone as persistent when its interval overlaps a same-side zone in each of the preceding two minutes. This describes recurring liquidity at those prices without requiring the same orders to remain.

We also examine whether several nearby zones can outweigh a single large concentration on the opposite side. For a zone of width $w_j$ ticks, we combine assigned volume and volume per tick through their geometric mean and discount by the distance to the interval center. Its weight is $V_j/[\sqrt{w_j}(1+d_j+(w_j-1)/2)]$. We compare the strongest zone with the sum of weights on each side. We allow the contribution of multiple zones on the same side to vary with their combined strength and the balance between sides.

We also update the dominant side every 1, 5 or 15 minutes using the zones visible at each decision. We compare subsequent midpoint changes over identical 15-minute paths. When the midpoint had moved toward the previously dominant side, we compare the frequency of price reversals after a change in dominance with the frequency when dominance remained unchanged.

## Contact with individual zones

We align each book with the candle ending that minute. The 10:01 candle covers 10:00–10:01 and follow-up begins with the 10:02 candle. Both candle extremes matched recorded fills in 99.92% of 32,216 audited minutes across four securities.

We compare each eligible zone with a price interval at another minute for the same security, day and half-hour. We preserve side, width, spread and distance to the midpoint. The control lies beyond its own closing price and avoids detected zones on that side. Observations must be at least five minutes apart. We choose the closest volatility match within a trailing volatility ratio of 0.8 to 1.25.

Each interval remains fixed. Contact occurs when a subsequent candle’s high–low range intersects it. We compare the proportions reached within 1, 5, 15, 30 and 60 minutes, requiring complete follow-up for both intervals. The focal horizon is 15 minutes. Higher contact rates for zones than for comparable controls would support attraction.

## Conditional attraction

We classify intervals using each security’s first twelve sessions. Near zones have distances at or below the historical median. Large zones have above-median volume shares and dense zones have above-median relative density. Within each group we subtract the contact rate of matched controls from that of detected zones. This distinguishes proximity to the market from an additional tendency to reach the zone.

We also distinguish total displayed volume from volume assigned to zones on each side. We consider competing zones, recent volatility, trading volume, spread, book concentration and overlap with same-side zones in each preceding minute over 1, 3, 5 or 10 minutes. We sample detections every 1, 5 or 15 minutes. Within each comparison, the original boundaries remain fixed throughout follow-up. This separates how often we observe zones from how long we allow prices to reach them.

For each nearby zone, we identify all other nearby zones in the same security and minute. We distinguish competitors on the same side, the opposite side or both. A local leader has at least as much assigned volume as every nearby competitor. We report isolated zones separately. We also identify the rival nearest to the focal interval, the one closest to the midpoint and the one with the greatest volume across the book. The control inherits the focal zone's category, so these comparisons describe associations with the initial configuration.

We measure partial convergence at 1, 5, 15, 30 and 60 minutes. Let D be the distance from the quote midpoint to the original interval, zero inside it. We record whether D falls and the fraction of the initial distance closed. A price that crosses the interval and moves away can register contact yet end farther away. We also scale the distance decrease by the initial midpoint and divide by elapsed minutes to measure average net approach speed. The pooled analysis gives each matched pair equal weight and requires observable endpoints for both intervals. Regressions of paired differences compare observations within the same security, date and half-hour.

An exploratory analysis crosses distance, size, density, persistence, depth imbalance, volatility, volume leadership, intervening liquidity and nearby rivals on either side. Each condition can be present, absent or unrestricted. [Appendix A15](../results/CLUSTERING_PAPER_APPENDIX.md#a15-joint-conditions-and-competing-zones) describes coverage.

We also measure maximum progress from the initial trade close toward the nearest zone boundary using subsequent candle highs for ask zones and lows for bid zones. The first touch or crossing fixes progress at 100% even if price reverses. For paths reaching their targets, we divide initial distance by elapsed minutes to measure speed and by cumulative absolute price changes to measure directness. The path ends at the boundary in the arrival minute.

We also measure the greatest fraction of the initial close-to-edge distance covered by subsequent candle extremes. The first touch or crossing fixes progress at 100%. We measure speed to the boundary and divide initial distance by cumulative absolute close changes, ending at that boundary, to quantify path efficiency. We compare volatility over three one-minute returns before and after passage, omitting the crossing candle. [Definitions and coverage](../results/reach/FIRST_PASSAGE.md).
