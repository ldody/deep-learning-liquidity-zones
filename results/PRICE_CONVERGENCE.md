# H2 | Price convergence methodology

## R2-2.4 and R1-1.4

We test whether a future one-minute price range reaches a zone more often than a matched interval. The unit is a detected interval at a given minute. Repeat appearances count separately. The analysis describes association. A range intersection establishes neither a transaction at that price nor a causal attraction effect.

Use the ten October test dates, one-minute local OHLCV and the fixed guarded diagonal GMM with ten components per side. The book minute is rounded down. The end-stamped candle at t+1 covers book minute t. Follow-up begins with the next candle. The local trade audit matched both high and low in 32,190 of 32,216 common minutes across four securities.

For each valid positive-spread minute from 09:15 onward, reconstruct the midquote in tick coordinates from the nearest zone boundary, side and exported distance. All zones in a minute must imply the same coordinate. Require a positive 15-return rolling standard deviation of log closes. Bid zones must lie strictly below the closing price and ask zones strictly above it.

Translate the interval to a different minute on the same asset and date in the same half-hour clock bin. Preserve side, spread in ticks, tick width and exact midquote-to-boundary distance. Require at least five minutes of separation and a ratio of trailing volatilities between 0.8 and 1.25. The translated interval must lie beyond that close and avoid all retained zones on that side. Select the smallest absolute log volatility difference, breaking ties by earlier time. Require a recoverable midpoint at both times. Controls can repeat and can occur later than the focal minute. This is a retrospective comparison. Earlier-only sensitivities restrict the matched sample after selection. Controls lack an identified overlapping interval but may still have displayed liquidity.

Freeze both price intervals. A hit requires a future high at or above the lower edge and a low at or below the upper edge. A jump entirely across the interval without intersection does not count. Stop paired follow-up at the first missing or nonfinite high or low, before 17:00, or after 60 bars, whichever comes first for either member. Complete-window rates require both full windows even for early hits. This limits the sample and may select more actively traded periods. The Kaplan-Meier curves use all observable time until hit or censoring and assume noninformative censoring conditional on the design.

The focal horizon is 15 minutes. Average contact differences within each date and then weight dates equally. A positive difference means more contacts for detected zones.

For directional attraction, divide each zone’s assigned volume by one plus its midpoint distance in ticks and sum by side. Follow price changes toward the side with the larger sum. See [manuscript methods](../docs/CLUSTERING_METHODS_PAPER.md#liquidity-attraction).
