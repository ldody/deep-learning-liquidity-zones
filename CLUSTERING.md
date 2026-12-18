# Current liquidity zones | Clustering and walk-forward evaluation

## Corrected October analysis, export 120875

Use [corrected H1 results](results/CLUSTERING_RESULTS.md), [H2 methods](results/PRICE_CONVERGENCE.md) and [H2 results](results/PRICE_CONVERGENCE_RESULTS.md) for the manuscript. Run 120730 predates five additional grid corrections.

Seven assets use price-dependent tick coordinates. The remaining 32 use fixed ticks. The two-rule analysis compares Filter and Guarded on the same 32 configurations. For each minute multiply ELC by the unaffected fraction of eligible clusters before final separation. Nesting counts the child and partial overlap counts both participants once. At future horizons use the same original penalty and fixed boundaries. For selection, average days within asset then assets within window. Give history and validation equal weight, exclude mixed-side settings and require positive scores in both windows. Break ties by validation score, setting and rule. Test on the next date. The same ten test dates underlie both designs.

Run `python reproduce.py` from the project root. See [input requirements](README.md).

## 1. What happens during one minute

1. Read a final LOB file from `data/processed/FOB/LOB/`. Match its ISIN to `Tick_step` and `1min` in [assets.csv](data/assets.csv). These give the minimum price increment and the asset-specific price radius.
2. Restrict the book to the requested dates, inclusive, and timestamps from 09:00 through 17:00. Group timestamps by minute and keep the last observed snapshot in each group. Remove exact duplicate rows. A minute without observations contributes no row.
3. Keep prices between the best bid minus the radius and the best ask plus the radius. This defines the book used to calculate coverage.
4. Apply the existing [LOB preprocessing](src/models/clustering_preprocessing.py). On each side, estimate a Gaussian kernel density over prices weighted by displayed size. The bandwidth is **1.5 ticks**. Multiply the estimated density at each price by its size, then scale the result to the interval [0, 1] within the snapshot.
5. Flag local peaks using a centered five-row maximum. Add two copies of each flagged row, giving it three appearances during fitting. This makes dense peaks more influential. Scoring counts each price and side pair once. The rolling maximum follows the input row order, so check price ordering and side boundaries before interpreting peaks.
6. Fit all 32 configurations on this snapshot. An assigned group is a candidate zone. A label of `-1` means noise. The next minute starts a fresh fit. Cluster identifiers have no persistent meaning across minutes.
7. Record diagnostics. The worker skips snapshots with a missing side or fewer than nine distinct retained price and side pairs. It fails if no usable snapshots remain.

The minute label and observation time are separate columns. For example, a last snapshot at 10:39:52 belongs to the minute labelled 10:39. It becomes observable at 10:39:52. Before pairing labels with OHLCV bars, verify bar-open versus bar-close conventions, time zones and when each input becomes available.

## 2. Models and parameter grid

HDBSCAN and DBSCAN identify dense groups and can leave isolated levels unassigned. Neither requires a predetermined number of zones. HDBSCAN builds a hierarchy across density scales. DBSCAN uses a fixed neighborhood radius. There are no training epochs, neural-network weights or early stopping in this stage.

| Specification | Implementation | Values tried | Fits per snapshot |
|---|---|---|---:|
| HDBSCAN sensitivity grid | `hdbscan.HDBSCAN` | `min_cluster_size` in {3, 5, 8} crossed with `min_samples` in {2, 4} | 6 |
| DBSCAN sensitivity grid | `sklearn.cluster.DBSCAN` | `eps` in {1.1, 1.5, 2.1} crossed with `min_samples` in {2, 4} | 6 |
| K-Means | sklearn.cluster.KMeans | k = 3, 5, 8, 10 per side, 10 starts | 4 |
| GMM | sklearn.mixture.GaussianMixture | 3, 5, 8, 10 components per side crossed with full, diag, spherical covariance, 3 starts | 12 |
| OPTICS | sklearn.cluster.OPTICS | min_samples = 3, 5 crossed with xi = 0.05, 0.10 | 4 |

The additional 20 settings fit bids and asks separately using price in ticks shifted by each side's minimum and smoothed size times sqrt(10). K-Means and GMM use seed 42. OPTICS reuses each side's ordering for the two xi thresholds. If a side has too few unique levels, its labels are noise. Insufficient levels or a nonconverged GMM give the setting zero quality for that minute. The twelve joint settings retain their joint geometry.

- **Minimum cluster size** governs how small a group HDBSCAN can retain. Replicated peaks count toward this threshold, so a cluster of three fitted rows can represent fewer than three distinct prices.
- **Minimum samples** controls the local density requirement. Larger values generally demand stronger density evidence. The two libraries use different counting conventions, so equal values need not imply identical thresholds.
- **Epsilon** controls how far DBSCAN searches for neighbors. A larger radius can connect nearby groups. Its units reflect both tick distance and smoothed size.

### Shared coordinates

The twelve density-grid alternatives use Euclidean distance on three transformed coordinates.

| Coordinate | Transformation |
|---|---|
| Price | Price divided by tick size |
| Side | +100,000 for buy and −100,000 for sell |
| Smoothed size | Normalized size multiplied by √10 |

The large side separation discourages mixed zones. Compare the twelve density-grid alternatives with one another to study model and parameter effects under shared coordinates.

The price radius, smoothing bandwidth, peak replication, feature weights and one-minute sampling interval are fixed throughout this grid. The script exhaustively evaluates the combinations. It does not use Optuna.

## 3. Reading the results

| Output field | Meaning and interpretation |
|---|---|
| `zones` | Number of distinct non-noise clusters before interval postprocessing. A low count can indicate broad groups. A high count can indicate fragmentation. |
| `levels` | Number of distinct retained price and side pairs used for scoring. |
| `noise_fraction` | Fraction of those levels left unassigned. Each level counts equally. |
| `volume_coverage` | Assigned displayed size divided by total retained size. This measures volume within the filtered price band. |
| `mixed_side_zones` | Number of groups containing both buy and sell levels. Investigate any positive value. |
| `within_side_silhouette` | Separation of assigned groups using tick price and scaled size. Computed separately on eligible sides, then averaged. Higher values indicate better separation in that geometry. |
| `sides_scored` | Zero, one or two. A side needs at least two clusters and more assigned levels than clusters. Undefined silhouette values are omitted from summary means. |


### Economic evaluation

### Economic definition and statistical basis

We define a displayed liquidity zone as a bounded interval on one side of the limit order book containing an unusually large quantity of resting orders relative to its price extent. An interval may comprise one price level. A retained zone describes visible depth at the observation time. Hidden orders, executed volume and subsequent fills require distinct evidence.

[Kavajecz and Odders-White (2004), *Technical Analysis and Liquidity Provision*, Review of Financial Studies 17, 1043-1071](https://doi.org/10.1093/rfs/hhg057) document correspondence between support and resistance levels and peaks in book depth. [Cellier and Bourghelle (2007), *Limit Order Clustering and Price Barriers on Financial Markets*, working paper](https://doi.org/10.2139/ssrn.966454) document clustering around prominent prices on Euronext. These findings motivate studying local concentrations and their relationship with price. They leave the numerical thresholds and forecasting performance open to empirical investigation.

We adapt the excess-mass approach of [Polonik (1995), *Measuring Mass Concentrations and Estimating Density Contour Clusters*, Annals of Statistics 23, 855-881](https://www.jstor.org/stable/2242426). [Goix, Sabourin and Clémençon (2015), *On Anomaly Ranking and Excess-Mass Curves*, PMLR 38, 287-295](https://proceedings.mlr.press/v38/goix15.html) provide a related framework for unsupervised evaluation. We call our order-book adaptation **excess liquidity concentration (ELC)**. The name and operational choices are study-specific. [Goix et al. (2015), Section 3, Equation (2)](https://proceedings.mlr.press/v38/goix15.pdf#page=3) give the continuous optimization problem

$$
\max_{\Omega}\{\Pr(X\in\Omega)-t\,\mathrm{Leb}(\Omega)\}.
$$

For each side $s$, let $v_{si}$ denote the displayed volume at tick $i$, including zeros for empty ticks, and $V_s$ the total across the $N_s$ ticks of the filtered band. We replace probability mass by the share of displayed volume and geometric size by normalized tick count. For the union $A_s$ of the retained intervals,

$$
P_s(A_s)=\sum_{i\in A_s} v_{si}/V_s,\qquad U_s(A_s)=|A_s|/N_s.
$$

The uniform reference $U_s$ gives every tick the same weight. With ordinary counting measure the penalty coefficient would be $\lambda/N_s$. Averaging the two side-specific candidate scores gives

$$
Q_\lambda(A)=\frac12\sum_s\left[P_s(A_s)-\lambda\frac{|A_s|}{N_s}\right].
$$

We evaluate each algorithm's proposed union of intervals. We do not compute the supremum over all sets. The study-specific score uses $\lambda=1$. A loss for minimizing the same selection objective would be $-Q_1$. Individual estimators retain their own fitting algorithms. ELC selects configurations across sessions and does not train the neural network. Equal bid and ask weights prevent a large side from dominating. The density eligibility multiplier and the penalty on tick share are separate choices.

At $\lambda=1$, an equivalent expression for one side is $\sum_{i\in A_s}(v_{si}/V_s-1/N_s)$. Each included tick contributes its volume share above or below the uniform reference. An empty tick costs $1/N_s$. For example, intervals containing 40% of volume in 10% of ticks score 30 percentage points on that side. Selecting the whole band scores zero. Sparse books can favor isolated high-volume levels, motivating the single-price benchmark. The uniform reference is a descriptive baseline, not an empirical claim about typical depth or a statistical significance test.

### Implementation and interpretation of robustness checks

* The primary comparison uses all qualifying zones. The ten largest by assigned volume provide a secondary comparison reflecting the ANN capacity. Non-overlap prevents ambiguous attribution. The intervening tick is a design choice. Report raw overlap frequency and pair counts before filtering.
* Compare with a simple rule treating every distinct price as its own candidate, applying the same density, mass and separation constraints. This benchmark is excluded from model selection. Singletons can score highly because they omit empty ticks. Compare persistence and counts alongside ELC.
* Keeping each selected setting fixed, recompute ELC changing one extraction criterion at a time. Compare maximum widths of 5 and 20 ticks, density multipliers of 1 and 2, and minimum side shares of 0.5% and 2% with the primary 10, 1.5 and 1%. These diagnostics reuse memberships. They do not independently retune each model.
* Evaluate $\lambda$ in $\{0.5,1,1.5,2,3\}$ on the same retained intervals. This penalty sensitivity curve is linear for each fixed selection. A change in ranking quantifies sensitivity to the price-space penalty. It is distinct from an optimized excess-mass curve.
* For persistence report the mean and fraction of available observations at each horizon. Different horizons can have different eligible samples. Empty selected sets score zero when observable. Analyze daily differences and asset dispersion alongside pooled means. Sparse books and different tick sizes warrant separate scrutiny.
* Further external validation would compare price touches, time to first touch, reversal and penetration rates, and execution outcomes against random and VWAP benchmarks. Match initial distance, width, volatility, side and time of day, account for censoring and define observation windows in advance. These require separate price and trade analyses and remain outside the clustering job.

### Primary interval extraction and score

**Tick-grid audit.** On each side, subtract the lowest retained price and divide by the registered tick increment. If any offset differs from its nearest integer by more than $10^{-5}$ ticks, the recovery worker excludes that asset-minute from all 33 contemporaneous comparisons. The worker records the first failing side, anchor, tick, example price and maximum discrepancy in `skipped.csv`. Report exclusions by asset and date and verify that usable sessions still cover the intended folds. Repeated mismatches warrant checking the source precision and historical tick schedule before interpreting results. Changing the tick requires recomputing the affected fits under a new configuration. Future persistence still uses nearest-tick mapping within the original bands, so review affected future observations separately.

We evaluate each partition by the concentration of displayed volume in narrow price intervals. The primary outcome is **excess liquidity concentration (ELC)**, a study-specific descriptive measure. The same extraction rule applies to all 32 configurations. We use original displayed sizes and count each distinct price on each side once.

On each side, the reference band runs from the lowest to the highest observed price after filtering. Let $N_s$ count all ticks in this band, including empty ticks, and let $V_s$ be its volume. For a group with assigned volume $v$ and inclusive width $w=1+(p_{max}-p_{min})/\delta_i$, where $\delta_i$ is the asset tick, require

$$
w\leq 10,\qquad v/V_s\geq 0.01,\qquad v/w > 1.5 V_s/N_s.
$$

Single-price concentrations have width one. Within each side, consider candidates in descending order of volume per tick, then assigned volume, then ascending lower price. Reject any interval that overlaps an accepted interval or leaves no intervening tick. Keep all survivors across both sides in descending assigned volume order, breaking ties by lower price. Invalid fits, mixed-side partitions and empty selections receive zero quality. This rule permits background liquidity even for methods that assign every level.

Let $A_s$ be the union of retained ticks on side $s$. With $V_s(A_s)$ denoting all volume inside that union, including any levels labelled as noise, the minute score is

$$
Q=\mathrm{ELC}=\frac12\sum_{s\in\{bid,ask\}}\left[\frac{V_s(A_s)}{V_s}-\frac{|A_s|}{N_s}\right].
$$

A side with no retained zone contributes zero. Capturing 45% of volume in 15% of ticks yields 30 percentage points of excess concentration on that side. A uniform book gives zero excess for any interval. Wide gaps can raise this score by lowering average volume per tick. Report coverage and span separately and examine variation by asset and tick size.

**Secondary evaluation.** Freeze the intervals and reference bands at minute $t$. Recompute the volume shares using the last book in minute $t+h$ for $h$ in $\{1,5,15\}$ minutes within those original bands and subtract the original tick shares. If the later minute is absent or either band has zero later volume, omit this persistence observation and report availability. The persistence measure never enters selection. It describes displayed depth at the same prices and cannot establish order survival, fills or trading profitability.

The report distinguishes raw label noise (fraction of levels) from background (mean side volume share outside the intervals). It also reports raw overlapping interval pairs on valid fits, retained zone counts, two-sided retention and the previous statistical score for comparison. The latter multiplies raw assigned volume share by positive mean within-side silhouette and scores zero if either side is unscorable, the fit is invalid or groups mix sides.

**Scope of inference.** The ten-tick width cap and density rule are development choices informed by an exploratory Airbus pilot in October 2023. Those dates contributed to design decisions. Treat October as exploratory and freeze the protocol before confirming it on untouched dates. The default job produces the one-factor sensitivity results jointly. Report them separately without using test rankings to revise the primary rule.

In `snapshots.csv`, `intervals` contains JSON arrays of [side, lower price, upper price, assigned volume] with +1 for bids and -1 for asks. Raw `zones` and `volume_coverage` describe labels. In the global tables `quality`, `coverage`, `span`, `zones` and `both_sides` describe ELC, enclosed volume, tick share, retained count and two-sided retention. `future_elc` and `future_available` describe persistence and its observation rate.

### Carry the original results analysis into the comparison

The following table lists further analyses from earlier work. Touch and execution studies remain separate.

| Research question | Original analysis | Recommended comparison |
|---|---|---|
| Are price groups separated? | [One-way ANOVA](src/models/clustering.py) and [score plots](notebooks/clustering_evaluation.ipynb) | Retain the F statistic for continuity. Price enters the clustering itself, so small p-values alone cannot validate a partition. |
| Are zones distinct? | [Gap and overlap checks](src/evaluation/clustering_eval.py) using `gap_min`, `gap_max` and `err` | Sort intervals by price within snapshot and side. Report nested and partially overlapping intervals separately, before any removal. |
| Where does displayed volume concentrate? | [Zone construction](src/models/clustering_postprocessing.py) | Compare zone width in ticks, volume share (`ratio`), volume per price unit (`density`) and the combined share of the ten largest zones. Count replicated peaks once. Use one tick as the denominator width for a single-price zone. |
| Does price reach a zone? | [Crossing logic](src/analysis/clustering_analysis_preprocessing.py) and [touch analysis](notebooks/analysis_clustering.ipynb) | Report touch probability and elapsed trading minutes (`delta`) by book side, zone volume share, distance from the close to the zone midpoint (`dist`) and MACD signal sign. |
| How does timing vary with liquidity? | [Spearman and Pearson correlations](notebooks/analysis_clustering.ipynb) | Reproduce correlations on observed hits, report the number of misses separately and show cumulative touch rates for all eligible zones. Correlations among hits alone describe only zones reached during observation. |
| Does the difference matter for execution? | [Execution comparisons](notebooks/backtest/results.ipynb) | Compare liquidity-aware execution with random and VWAP benchmarks on matched orders, separately for buys and sells. Preserve paired comparisons and account for dependence across orders within a trading day. |

**Optional touch study.** Compare the fraction of zones touched within 30 trading minutes at comparable initial distances, separately for bids and asks. Treat 5 and 15 minutes as sensitivity checks. These horizons are proposed choices. Freeze them before reviewing test results. Keep side, width, distance and time of day comparable because wider or closer intervals are easier to reach. Report how many zones each method contributes.

The original `touch` means the first subsequent bar whose low reaches or passes the upper bid-zone edge, or whose high reaches or passes the lower ask-zone edge. A touch does not establish a full traversal, a reversal or a filled order. The original search runs to the end of available data, so zones created earlier have more opportunity to register a hit.

For a fixed horizon, require the full observation window inside the same session and evaluation block. Exclude incomplete windows from both numerator and denominator and report their number. Count an eligible zone with no hit as a miss. A validation observation must never use test prices. Use subsequent prices only for scoring after the snapshot has been clustered.

For K-Means and GMM with hard assignment, every retained level normally gets a label. Overall coverage then reaches 100% by construction. Compare the volume captured by the ten largest zones, their widths and subsequent touch rates across model families. Keep the original raw results separate from the harmonized comparison so changes in filters or peak accounting remain visible.

## 4. Walk-forward tuning protocol

The snapshot job fits each candidate once per minute. A separate selection job reuses its diagnostics. It chooses one configuration across assets for each fold. No historical order books are pooled into a single clustering fit.

| Strategy | History | Validation | Test block | Folds with 22 sessions |
|---|---|---|---|---:|
| expanding | Starts at 10 sessions and grows by one | Latest 2 sessions | 1 session | 10 |
| rolling | Latest 10 sessions before validation | Latest 2 sessions | 1 session | 10 |

All strategies first test on session 13. For the last daily fold, expanding uses sessions 1–19, rolling uses 10–19, both validate on 20–21 and test on 22. The calendar is the union of dates with usable observations. Missing asset-days are omitted. Check coverage in `daily.csv` and the worker skip logs before comparing assets. At least 13 sessions are required.

### Parameter selection

1. Use contemporaneous ELC for each minute. Reserve all persistence horizons for evaluation.
2. Average minutes within each asset-day. For each block, average available days within each asset and then average assets equally. Give the historical and validation blocks equal weight. This makes the length of the historical window matter even though snapshot fitting has no memory.
3. Exclude settings with mixed-side clusters anywhere in either block or zero quality in either block. Stop if none qualifies. Choose the highest combined score, breaking ties by validation score and then alphabetically by setting name.
4. Score the frozen choice on the next unseen block. Average test assets within each date, then dates equally. Save all candidate rankings for audit. The original crossing-time analysis remains separate.

The score is a proposed research choice. Freeze or revise it using development data before interpreting test results. The job reads fixed asset ranges from `assets.csv`. Verify their historical availability before claiming a leakage-free experiment. The ANN runner still has its own 10/3/3 defaults and reads existing targets.

For an end-to-end ANN study, reserve an inner chronological validation period within the training history for clustering selection if the ANN will use the outer validation block for early stopping. Generate consistent labels for the entire fold using the frozen specification. Keep the outer test block untouched by both choices. Compare alternative target definitions against a common economic outcome before claiming superior liquidity detection.

## Computational design and replication of ELC v2

The full design has up to 39 x 22 x 481 = 412,698 asset-minutes and 13,619,034 configuration evaluations. These are upper bounds. Several methods fit each side separately or use multiple starts. The two walk-forward strategies share these fits. A five-minute clock grid anchored at 09:00 retains up to 97 snapshots per session, 83,226 asset-minutes and 2,746,458 evaluations. Missing scheduled minutes are omitted. Each horizon still uses the exact future minute from the original book. Selecting every fifth minute changes the observation sample and may miss short-lived liquidity. Record the stride and avoid pooling frequencies. A reduced-frequency experiment keeps all 39 assets and all session splits when data are complete.

The primary experiment uses one-minute sampling. Run from the repository root with prior overrides cleared.

```bash
unset PER_DAY DRY_RUN RESUME_JOB WAIT_FOR_ARRAY MAX_TICKS DENSITY STRIDE REPLAY_JOB
# Primary one-minute experiment
STRIDE=1 MAX_PARALLEL=20 bash slurm/cluster_comparison.bash --walk-forward 2023-10-02 2023-10-31
```

The v2 worker retains unique price, side, displayed size and all 33 label vectors in `chunks/*.parquet`. The paired CSVs retain fit status and diagnostics. Replay reads these files and the original book for persistence. It skips all clustering fits and writes a separate array directory including a copy of the memberships. For example, to rerun selection with a five-tick primary cap from a completed one-minute v2 array, replace 123456 with the source array ID.

```bash
REPLAY_JOB=123456 STRIDE=1 MAX_TICKS=5 bash slurm/cluster_comparison.bash --walk-forward 2023-10-02 2023-10-31
```

Use the same source files, asset metadata, dates, stride, limits and candidate grid. Replay cannot supply unsampled minutes. Arrays without matching initialization counts require a fresh fit. The worker records both counts in config.json. Use `RESUME_JOB` for interrupted v2 runs with identical options. Checkpoints are committed every 100 sampled minutes. Keep the original data, Git revision and hashes for reproducibility.

Within the walk-forward report directory, `sensitivity.csv` compares the frozen choices, `penalty_curve.csv` reports the penalty grid for strategies, fixed settings and the price-level benchmark, and `persistence.csv` compares future ELC and availability. Unsuffixed future fields refer to five minutes. The first ten entries in each snapshot's `intervals` provide the size-ranked ten-zone comparison. ANN label conversion remains separate.

## Nested intervals and separation

The KDE smooths size in price space before clustering. It does not impose contiguous membership along the price axis. An algorithm may put levels at ticks 1 and 5 in one group and levels at 2 and 4 in another. Projecting these labels onto price creates containment even when their transformed features are well separated. The replay holds the KDE and memberships fixed. Evaluating the effect of smoothing itself would require a separate fit with alternative bandwidths or no smoothing.

We compare every unordered pair on the same book side using inclusive tick endpoints. A nested pair has one interval entirely inside another. Partial overlap is intersection without containment. Adjacent intervals have consecutive endpoints with no common tick. Distinct zones must leave at least one intervening tick. For a three-level chain there are three nested pairs and two distinct children. We distinguish the fraction of valid snapshots containing any nesting, the number of distinct children divided by the number of clusters, and nested pairs divided by all same-side pairs. Pooled ratios use summed counts. Mean incidence weights dates equally after averaging available asset-day means. Undefined ratios are omitted. A child with more than one container is assigned to the narrowest container, breaking ties by lower endpoint.

We compare three rules using the same fitted labels and the same eligibility thresholds.

1. **Filter.** Apply width, assigned mass and density thresholds and resolve conflicts in descending density order.
2. **Merge.** Absorb all contained groups into their outermost assigned ancestor before eligibility checks. Sum each original member's size once and keep the outer bounds. A wide, sparse parent may cause the combined group to fail even if a child would have passed.
3. **Guarded.** Starting with the narrowest parents, absorb the immediate children only when their union with the parent satisfies all three thresholds. Otherwise leave the separate candidates available. Partial overlaps and adjacency remain subject to the common density-priority rule.

The workflow measures structure on the original groups, the candidates after combination and the eligible intervals before conflict resolution. It reports the share of assigned children and their mass, pair counts, any overlap and any adjacency separately, and the amount of assigned volume discarded by conflict resolution relative to total book volume. For retained zones we measure width, relative assigned density, assigned levels divided by interval width, singleton share, mean same-side gap when defined, count, two-sided presence, and the frequency of exceeding ten zones. ELC uses all displayed volume inside retained intervals, including unassigned levels. Ordinary and ten-slot outputs have concentration, volume, span and persistence at 1, 5 and 15 minutes. The price-level benchmark uses the same ten-slot budget. Strict ELC scores a whole minute zero if eligible candidates intersect or are adjacent. Treat this as a stress test because it conflates two types of conflict. Invalid fits contribute zero current quality and are excluded from raw structural incidence.

For each rule, repeat the expanding and rolling selections on contemporaneous ELC, ten-slot ELC and strict ELC separately. Test comparisons use paired asset-days, averaging differences across assets before inference. We enumerate all 1,024 daily sign patterns for the two-sided absolute mean difference over ten dates. This is exact under independent sign symmetry of date differences under the null. Serial dependence and common market shocks make this assumption uncertain. A sensitivity analysis flips five consecutive two-session blocks, giving only 32 patterns. Holm correction covers all 496 fixed-model pairs separately per metric and processing rule. For merge effects we adjust jointly across two merger rules, 32 settings and six outcomes. Missing dates prevent a test. Interpret effect sizes and dispersion alongside exploratory p-values. These tests compare fixed settings or paired processing changes and do not test the post-selection performance of the best model.

### Overlap-adjusted test score

**Combined evaluation.** For each fixed configuration we compute $\mathrm{Eval}_{raw}=\overline{\mathrm{ELC}}(1-\bar O_{raw})$ using the unrounded test means. Overlap is the fraction of valid snapshots with at least one same-side nested or partially overlapping pair before filtering. A value of 5% enters as 0.05. We average minutes within asset-days, securities within dates, and dates equally. The product of means differs from averaging minute-level products. This study-specific penalty treats one overlap and many overlaps in a snapshot equally. It can penalize raw candidates that would fail the economic filters anyway. In the membership replay, $\mathrm{Eval}_{eligible}$ uses incidence after eligibility checks and any merging, just before conflict resolution. Adjacency is measured separately. Both scores use final ELC. Neither changes the original selection decisions.

For a separation requirement, enforce the minimum gap on every final output, then maximize ELC among admissible settings using history and validation only. Prespecify any ceiling on pre-resolution overlaps before using new test dates. Report unadjusted ELC and overlap alongside Eval. The raw score compares fitting procedures and the eligible score also reflects the choice of merging rule. Both are descriptive outputs.
