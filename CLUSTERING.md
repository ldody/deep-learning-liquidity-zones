# Current liquidity zones | Clustering and walk-forward evaluation

**The first server job compares 13 ways of grouping price levels in the current limit order book (LOB).** It fits each configuration independently at each minute and saves diagnostic scores. The research question is whether the detected zones capture substantial displayed volume while preserving distinct concentrations of liquidity on each side of the book.

| Stage | Current status |
|---|---|
| Compare clustering configurations on the same snapshots | Implemented in [cluster_comparison.py](src/models/cluster_comparison.py) |
| Distribute LOB files across workers | Implemented in [cluster_comparison.bash](slurm/cluster_comparison.bash) |
| Select clustering settings using historical folds | Implemented in [cluster_walk_forward.py](src/models/cluster_walk_forward.py) as a second job after the snapshot array. |
| Export selected alternatives as price intervals | Pending. The [original clustering job](slurm/clustering.bash) generates the original specification only. |
| Estimate current intervals from 100 OHLCV rows | Separate [ANN walk-forward runner](src/models/walk_forward.py) using existing LOB labels |

## 1. What happens during one minute

1. Read a final LOB file from `data/processed/FOB/LOB/`. Match its ISIN to `Tick_step` and `1min` in [assets.csv](data/assets.csv). These give the minimum price increment and the asset-specific price radius.
2. Restrict the book to the requested dates, inclusive, and timestamps from 09:00 through 17:00. Group timestamps by minute and keep the last observed snapshot in each group. Remove exact duplicate rows. A minute without observations contributes no row.
3. Keep prices between the best bid minus the radius and the best ask plus the radius. This defines the book used to calculate coverage.
4. Apply the existing [LOB preprocessing](src/models/clustering_preprocessing.py). On each side, estimate a Gaussian kernel density over prices weighted by displayed size. The bandwidth is **1.5 ticks**. Multiply the estimated density at each price by its size, then scale the result to the interval [0, 1] within the snapshot.
5. Flag local peaks using a centered five-row maximum. Add two copies of each flagged row, giving it three appearances during fitting. This makes dense peaks more influential. Scoring counts each price and side pair once. The rolling maximum follows the input row order, so check price ordering and side boundaries before interpreting peaks.
6. Fit all 13 configurations on this snapshot. An assigned group is a candidate zone. A label of `-1` means noise. The next minute starts a fresh fit. Cluster identifiers have no persistent meaning across minutes.
7. Record diagnostics. The worker skips snapshots with a missing side or fewer than nine distinct retained price and side pairs. It fails if no usable snapshots remain.

The minute label and observation time are separate columns. For example, a last snapshot at 10:39:52 belongs to the minute labelled 10:39. It becomes observable at 10:39:52. Before pairing labels with OHLCV bars, verify bar-open versus bar-close conventions, time zones and when each input becomes available.

## 2. Models and parameter grid

Both algorithms identify dense groups and can leave isolated levels unassigned. Neither requires a predetermined number of zones. HDBSCAN builds a hierarchy across density scales. DBSCAN uses a fixed neighborhood radius. There are no training epochs, neural-network weights or early stopping in this stage.

| Specification | Implementation | Values tried | Fits per snapshot |
|---|---|---|---:|
| Original HDBSCAN reference | [HDBSCAN_model](src/models/clustering.py) | `min_cluster_size=3`, `min_samples=2`, custom distance | 1 |
| HDBSCAN sensitivity grid | `hdbscan.HDBSCAN` | `min_cluster_size` in {3, 5, 8} crossed with `min_samples` in {2, 4} | 6 |
| DBSCAN sensitivity grid | `sklearn.cluster.DBSCAN` | `eps` in {1.1, 1.5, 2.1} crossed with `min_samples` in {2, 4} | 6 |

- **Minimum cluster size** governs how small a group HDBSCAN can retain. Replicated peaks count toward this threshold, so a cluster of three fitted rows can represent fewer than three distinct prices.
- **Minimum samples** controls the local density requirement. Larger values generally demand stronger density evidence. The two libraries use different counting conventions, so equal values need not imply identical thresholds.
- **Epsilon** controls how far DBSCAN searches for neighbors. A larger radius can connect nearby groups. Its units reflect both tick distance and smoothed size.

### What changes between the reference and the grid

The reference preserves the original column order for reproducibility. The caller supplies price, side and smoothed size. The original distance function reads the last two fields in reverse. It treats price differences of at most one tick as zero, adds 100,000 to the squared distance for unequal smoothed sizes and uses ten times the square of one plus the absolute side difference. Even identical points have a positive distance. Interpret this as a historical specification. Investigate the effect of correcting the column order in a separate experiment before attributing differences solely to the clustering algorithm.

The twelve alternatives use Euclidean distance on three transformed coordinates.

| Coordinate | Transformation |
|---|---|
| Price | Price divided by tick size |
| Side | +100,000 for buy and −100,000 for sell |
| Smoothed size | Normalized size multiplied by √10 |

The large side separation discourages mixed zones. The grid also removes the original one-tick tolerance and size offset. Compare the reference with `hdbscan_size3_samples2` to examine distance sensitivity at fixed parameters. Compare the twelve alternatives with one another to study model and parameter effects under shared coordinates.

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
| `agreement_with_legacy` | Adjusted Rand index against the original partition of the same snapshot, including noise as a label. A value of one indicates identical assignments up to relabelling. This measures agreement with the reference, not persistence over time. |

**Example from the local Airbus check, 2 October 2023 at 09:00.** The original method grouped 57 levels into 10 zones and covered 84.0% of filtered volume. HDBSCAN with the shared distance and the same 3 and 2 settings found 12 zones and covered 86.1%. Within-side silhouette fell from 0.549 to 0.467. One snapshot illustrates the trade-off but cannot establish a winner.

High coverage can result from merging most of each side into a single zone. Conversely, a high silhouette can come from discarding most levels as noise. Always report coverage, zone counts and silhouette eligibility together. The ANN uses up to ten zones ranked by size, so examine how much volume survives that later truncation as well. This last measure requires exported intervals.

### Carry the original results analysis into the comparison

The following measures come from the project's earlier analysis. Adding them to the comparison requires exporting zone memberships and bounds for each candidate. The current 13-setting job only writes snapshot diagnostics. K-Means, GMM and OPTICS remain proposed extensions.

| Research question | Original analysis | Recommended comparison |
|---|---|---|
| Are price groups separated? | [One-way ANOVA](src/models/clustering.py) and [score plots](notebooks/clustering_evaluation.ipynb) | Retain the F statistic for continuity. Price enters the clustering itself, so small p-values alone cannot validate a partition. |
| Are zones distinct? | [Gap and overlap checks](src/evaluation/clustering_eval.py) using `gap_min`, `gap_max` and `err` | Sort intervals by price within snapshot and side. Report nested and partially overlapping intervals separately, before any removal. |
| Where does displayed volume concentrate? | [Zone construction](src/models/clustering_postprocessing.py) | Compare zone width in ticks, volume share (`ratio`), volume per price unit (`density`) and the combined share of the ten largest zones. Count replicated peaks once. Use one tick as the denominator width for a single-price zone. |
| Does price reach a zone? | [Crossing logic](src/analysis/clustering_analysis_preprocessing.py) and [touch analysis](notebooks/analysis_clustering.ipynb) | Report touch probability and elapsed trading minutes (`delta`) by book side, zone volume share, distance from the close to the zone midpoint (`dist`) and MACD signal sign. |
| How does timing vary with liquidity? | [Spearman and Pearson correlations](notebooks/analysis_clustering.ipynb) | Reproduce correlations on observed hits, report the number of misses separately and show cumulative touch rates for all eligible zones. Correlations among hits alone describe only zones reached during observation. |
| Does the difference matter for execution? | [Execution comparisons](notebooks/backtest/results.ipynb) | Compare liquidity-aware execution with random and VWAP benchmarks on matched orders, separately for buys and sells. Preserve paired comparisons and account for dependence across orders within a trading day. |

**Primary proposed outcome.** Compare the fraction of zones touched within 30 trading minutes at comparable initial distances, separately for bids and asks. Treat 5 and 15 minutes as sensitivity checks. These horizons are proposed choices. Freeze them before reviewing test results. Keep side, width, distance and time of day comparable because wider or closer intervals are easier to reach. Report how many zones each method contributes.

The original `touch` means the first subsequent bar whose low reaches or passes the upper bid-zone edge, or whose high reaches or passes the lower ask-zone edge. A touch does not establish a full traversal, a reversal or a filled order. The original search runs to the end of available data, so zones created earlier have more opportunity to register a hit.

For a fixed horizon, require the full observation window inside the same session and evaluation block. Exclude incomplete windows from both numerator and denominator and report their number. Count an eligible zone with no hit as a miss. A validation observation must never use test prices. Use subsequent prices only for scoring after the snapshot has been clustered.

For K-Means and GMM with hard assignment, every retained level normally gets a label. Overall coverage then reaches 100% by construction. Compare the volume captured by the ten largest zones, their widths and subsequent touch rates across model families. Keep the original raw results separate from the harmonized comparison so changes in filters or peak accounting remain visible.

## 4. Walk-forward tuning protocol

The snapshot job fits each candidate once per minute. A separate selection job reuses its diagnostics. It chooses one configuration across assets for each fold. No historical order books are pooled into a single clustering fit.

| Strategy | History | Validation | Test block | Folds with 22 sessions |
|---|---|---|---|---:|
| expanding | Starts at 10 sessions and grows by one | Latest 2 sessions | 1 session | 10 |
| rolling | Latest 10 sessions before validation | Latest 2 sessions | 1 session | 10 |
| static | First 10 sessions, frozen | Sessions 11 and 12, frozen | 1 session | 10 evaluations of one choice |
| expanding_2day | Starts at 10 sessions and grows by two | Latest 2 sessions | 2 sessions | 5 |

All strategies first test on session 13. For the last daily fold, expanding uses sessions 1?19, rolling uses 10?19, both validate on 20?21 and test on 22. Static always reuses the first choice. The two-day strategy drops an incomplete final pair. The calendar is the union of dates with usable observations. Missing asset-days are omitted. Check coverage in `daily.csv` and the worker skip logs before comparing assets. At least 13 sessions are required.

### Provisional parameter-selection rule

1. Score each minute as filtered volume coverage multiplied by the positive part of the within-side silhouette. Score zero when either side cannot be scored or a cluster mixes sides. This penalizes collapsed partitions. It does not measure subsequent price behavior.
2. Average minutes within each asset-day. For each block, average available days within each asset and then average assets equally. Give the historical and validation blocks equal weight. This makes the length of the historical window matter even though snapshot fitting has no memory.
3. Exclude settings with mixed-side clusters anywhere in either block or zero quality in either block. Stop if none qualifies. Choose the highest combined score, breaking ties by validation score and then alphabetically by setting name. The original configuration is eligible. The static strategy freezes the first winner, which need not be the original configuration.
4. Score the frozen choice on the next unseen block. Average test assets within each date, then dates equally. Save all candidate rankings for audit. The original crossing-time analysis remains separate.

The score is a proposed research choice. Freeze or revise it using development data before interpreting test results. The job reads fixed asset ranges from `assets.csv`. Verify their historical availability before claiming a leakage-free experiment. The ANN runner still has its own 10/3/3 defaults and reads existing targets.

For an end-to-end ANN study, reserve an inner chronological validation period within the training history for clustering selection if the ANN will use the outer validation block for early stopping. Generate consistent labels for the entire fold using the frozen specification. Keep the outer test block untouched by both choices. Compare alternative target definitions against a common economic outcome before claiming superior liquidity detection.

## 5. Run the first experiment on SLURM

From the server repository root, preview the submission first.

```bash
DRY_RUN=1 bash slurm/cluster_comparison.bash 2023-10-02 2023-10-02 30
```

Submit the pilot after checking the file list and dates.

```bash
bash slurm/cluster_comparison.bash 2023-10-02 2023-10-02 30
```

The wrapper calls `sbatch` itself. It assigns one task to each matching `data/processed/FOB/LOB/*_final_LOB.parquet*` file. Up to ten tasks run concurrently by default. Each requests one CPU, 8 GB and 24 hours. Set `MAX_PARALLEL=4` before the command to reduce concurrency. Each worker reads the full file before filtering dates.

The final argument limits the first 30 observed minute groups per file across the entire requested range, before skips. Omit it or use zero to process all eligible minutes. With 30 valid minutes, expect 390 diagnostic rows per file. This pilot checks execution and data quality. It is too short to select the study specification.

| Location | Contents |
|---|---|
| `LOB_compare_JOB_TASK.out` | SLURM log with source file, dates, limit and output path |
| `results/cluster_comparison/slurm_JOB/TASK_ISIN/snapshots.csv` | One row per successful minute and configuration |
| `summary.csv` in the same directory | Per-setting arithmetic means over that file's successful minutes |
| `skipped.csv` in the same directory | Observed minutes skipped and reasons |

Before scaling up, verify 13 rows per successful minute, inspect skipped observations, review peak memory and confirm both sides are represented. Keep the submission command, Git revision and package versions with the experiment. Use `snapshots.csv` for chronological analysis because the summary discards the dates.

### Run the walk-forward pipeline

Run the following from the project root on the server. Each command is independent. The dry run previews submission. The pilot samples the first two observed minutes per session and is for checking execution only. The full run processes all observed minutes.

```bash
DRY_RUN=1 bash slurm/cluster_comparison.bash --walk-forward 2023-10-02 2023-10-31
PER_DAY=2 bash slurm/cluster_comparison.bash --walk-forward 2023-10-02 2023-10-31
bash slurm/cluster_comparison.bash --walk-forward 2023-10-02 2023-10-31
```

The selection job runs only after every array task succeeds. Check `LOB_walk_forward_JOB.out` and `results/cluster_comparison/slurm_ARRAYID/walk_forward_TIMESTAMP/`. The folder contains daily candidate diagnostics in `daily.csv`, all historical and validation scores in `rankings.csv`, calendar cutoffs and winners in `selections.csv`, held-out observations in `test_by_asset.csv` and strategy averages in `summary.csv`.

To reuse a complete existing array without rerunning clustering, replace 123456 and 39 with its actual array job ID and file count.

```bash
sbatch slurm/cluster_walk_forward.bash 123456 39
```

## 6. Handoff to ANN training

The comparison CSVs contain diagnostics only. To use an alternative in [walk-forward training](WALK_FORWARD.md), first export cluster memberships, remove replicated observations from volume totals, construct lower and upper price bounds, apply consistent [postprocessing](src/models/clustering_postprocessing.py) and rank zones by size. Store each fold and configuration separately. Verify matching timestamps and label provenance before training. The current ANN loader reads the original LOB results and cannot automatically switch to a comparison candidate.

## 7. Global analysis across the array

Open report.html in the new walk_forward_TIMESTAMP folder. The updated selection job automatically generates the report. To analyze an existing completed array, deploy src/models/cluster_report.py, src/models/cluster_walk_forward.py and slurm/cluster_walk_forward.bash alongside the existing scripts. Run from the server project root. Replace 123456 with the clustering array ID and 39 with the number of input files submitted.

    sbatch slurm/cluster_walk_forward.bash 123456 39

For a short experiment without enough sessions for walk-forward selection, request only descriptive analysis.

    sbatch slurm/cluster_walk_forward.bash 123456 39 --descriptive-only

Each invocation creates a fresh directory. Snapshot CSVs are reused. Keep experiments with different job IDs separate. The HTML file is self-contained and can be downloaded alone. Look for its path in LOB_walk_forward_JOB.out.

| File | Interpretation |
|---|---|
| input_audit.csv | Source, dates, available minutes and skips for each task |
| global_settings.csv | Full-sample descriptive ranking, equal weight per asset, including mean rank, dispersion, number of top finishes including ties and assets beating the reference |
| settings_by_asset.csv and settings_by_day.csv | Variation across instruments and dates |
| family_leaders.csv | Best observed configuration in each family, with the original reference separate |
| matched_strategies.csv and matched_days.csv | Held-out comparison with original HDBSCAN on dates and assets shared by every strategy |
| fixed_settings_test.csv and fixed_settings_days.csv | Exploratory results for each fixed parameter combination on those same test observations |
| selection_frequency.csv and fold_scores.csv | Choice frequencies and held-out performance per fold |
| strategies_by_asset.csv | Held-out strategy averages for each asset |

Use matched_strategies.csv for the main walk-forward comparison. Unlike the original summary.csv it excludes any unmatched final date. Test rankings should never be used to retune the same experiment. The current diagnostics do not include price bounds, crossings or executions.
