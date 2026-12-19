# First passage and approach paths

[All 650 results](first_passage.csv) include the full sample and each of the 129 previously screened configurations at five horizons. [Overall tests](first_passage_tests.csv) cover six measures at each horizon. The original [endpoint analysis](CONVERGENCE_TABLES.md) answers a separate question about where the midpoint finishes.

## Maximum progress from the initial close

For an ask zone use the lower boundary and each subsequent candle high. For a bid zone use the upper boundary and each low. Divide the greatest favorable excursion from the initial closing trade by the initial distance to the boundary and clip to [0,1]. Each path retains its best score. A touch, overshoot or jump past the entire interval earns 100% from then onward. A jump does not establish execution or disappearance of displayed orders. The first passage time is the first qualifying candle number. Minute bars cannot determine the exact second.

All rates weight matched pairs equally and require complete candle follow-up. Entries show zone / control. Maximum progress is a mean percentage. The remaining columns give percentages of paths reaching each threshold.

| Minutes | Pairs | Assets | Mean best progress | At least 25% | At least 50% | At least 75% | Reached or crossed |
|---|---:|---:|---:|---:|---:|---:|---:|
|1|380,216|39|15.86 / 16.22*|18.02 / 18.56|9.95 / 10.28|7.00 / 7.27|6.29 / 6.45|
|5|341,893|39|31.45 / 31.78*|40.55 / 40.92|23.90 / 24.29|16.46 / 16.75|13.41 / 13.64*|
|15|288,446|39|45.26 / 45.61|59.07 / 59.51|39.04 / 39.44|28.21 / 28.50|22.73 / 23.08|
|30|244,410|37|54.40 / 54.72|69.23 / 69.52|50.01 / 50.46|37.71 / 38.00|30.66 / 31.10*|
|60|176,805|35|63.48 / 63.81|77.61 / 77.83|60.87 / 61.54|48.43 / 48.67|40.17 / 40.56|

## When both members reach their targets

The observed path starts at the initial close, includes closes strictly before passage and ends at the near edge. Speed divides initial distance by the passage minute. For cross-security comparisons divide price points per minute by the initial close and multiply by 10,000. Efficiency divides the initial distance by the sum of absolute path steps. A monotone approach has 100% efficiency even if speed varies. Step SD is the population standard deviation of signed one-minute price changes scaled by 10,000 over initial close. It measures variation in pace. Intraminute reversals are unobserved.

| Minutes | Both reached | Mean time (min) | Points/min | bp/min | Efficiency % | Step SD (bp) |
|---|---:|---:|---:|---:|---:|---:|
|1|14,364|1 / 1|0.0540 / 0.0579|3.160 / 3.316*|100 / 100|0 / 0|
|5|27,788|1.755 / 1.727|0.0617 / 0.0652|3.782 / 3.945*|86.86 / 87.78|1.85 / 1.78|
|15|44,678|4.421 / 4.364|0.0665 / 0.0689|3.904 / 4.041*|72.85 / 73.75|3.84 / 3.76|
|30|56,871|8.549 / 8.388|0.0629 / 0.0651|3.522 / 3.636*|62.31 / 63.19|4.82 / 4.78|
|60|58,947|16.443 / 16.084*|0.0587 / 0.0614|3.063 / 3.178*|52.19 / 53.19*|5.60 / 5.56|

Stars mark paired differences with daily sign-flip p below 0.10 after Holm adjustment over 30 overall contrasts. None reaches 0.05 or survives the two-day block check at 0.10. The intermediate thresholds and raw price speeds are descriptive. Ten dates limit inference.

Excluding one-minute arrivals on either side leaves 21,994 pairs at 15 minutes. Efficiency is 60.40% versus 60.49% and speed is 4.081 versus 4.095 bp/min. Conditioning on both arrivals selects successful paths. It cannot establish attraction in the full population.

## Reading the CSV

Zone and ref denote actual and matched targets. Best measures maximum progress. Pass includes jumps. Cross_only measures the percentage passing without a candle intersecting the interval anywhere within the horizon. Reached columns average each side's own successful paths. Paired requires both arrivals. Multi additionally requires both times above one minute. SD and efficiency describe the path up to first passage. The original 129 groups were selected on other outcomes in the same sample and remain exploratory.

## Full first-passage grid

[All 267,707 nonempty rows](passage_combinations.csv.gz) cover every yes, no or unrestricted combination of the ten [core filters](COMBINATIONS.md) at five horizons. [Overall and single filters](passage_summary.csv) give a smaller table. The 650-row file above remains the earlier shortlist. First passage requires candle coverage and does not require a reconstructible endpoint midpoint. Gaps in the endpoint data can therefore change counts.

| Horizon | Both hit | Both after minute one | Speed in ticks/min, zone / control | Efficiency %, zone / control | Complete volatility windows |
|---:|---:|---:|---:|---:|---:|
|1|14,364|0|n/a|n/a|0|
|5|27,788|5,645|3.021 / 3.020|73.85 / 74.18|0|
|15|44,678|21,994|2.623 / 2.635|60.40 / 60.49|8,073|
|30|56,871|36,190|2.203 / 2.233|50.25 / 50.70|23,574|
|60|58,947|43,263|1.841 / 1.889|41.17 / 42.04|34,137|

The table uses multi for speed and efficiency. In the CSV, hits uses each arm's successful paths, paired requires both paths to reach, and multi also excludes first-minute passages. Points are price units per minute. Ticks use each security's tick grid. Efficiency divides distance by total absolute movement, stopping at the edge. Path SD scales the population standard deviation of stopped price increments by initial price in basis points. One-step paths mechanically have 100% efficiency and zero dispersion.

Window requires both passages between minutes 4 and h minus 3. Pre and post are population standard deviations of three log returns on each side in basis points, excluding the contact return. At 15 minutes mean volatility rose from 5.267 to 6.081 bp for zones and 5.241 to 5.924 for controls. This subset offers no descriptive evidence of immediate stabilization. These conditional estimates select on future contact and cannot establish causation. Blank values indicate zero eligible observations. The full grid is descriptive.

For additional combinations of the 31 explorer fields, run this example from the repository root after reproduction. Change or combine field codes from src/models/combinations.py. Binary fields use 0 or 1, quartiles use 1 to 4, and 255 selects unavailable observations. The analysis reads an ignored local parquet file.

```bash
python src/models/passage_grid.py results/reach near=1 large=1 persist3=0 nearest_same=1
```

## Path rankings

[Rankings by reach, progress, speed and efficiency](PATH_RANKINGS.md) report raw and excess outcomes on the complete ten-factor grid. At 15 minutes 1,096 of 22,467 groups with enough paired multi-minute arrivals had positive differences on all four measures. Related groups reuse many of the same observations.

### Closest quartile, largest zone and greater depth on its side

We also examined the nearest historical distance quartile rather than the median cutoff. The leader is the largest individual zone by assigned volume, allowing ties. Its own side must hold more total displayed depth than the other side. This filter covers 5,237 pairs across 38 securities at 15 minutes. Only 506 pairs qualify for the multi-minute path comparisons.

| Outcome | Zone | Control |
|---|---:|---:|
| Reached or crossed | 86.75% | 86.27% |
| Maximum convergence | 89.96% | 90.20% |
| Ticks per minute | 1.16 | 1.27 |
| Efficiency | 46.28% | 49.89% |

Reproduce with `python src/models/passage_grid.py results/reach distance_Q=1 leader=1 book_heavy=1`. The high contact rate is consistent with proximity. These comparisons do not show faster or more direct convergence.
