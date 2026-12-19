# Identification and evaluation of displayed liquidity zones

[Manuscript methods](CLUSTERING_METHODS_PAPER.md) | [Manuscript results](CLUSTERING_RESULTS_PAPER.md) | [Detailed H1 results](../results/CLUSTERING_RESULTS.md) | [Matched price analysis](../results/PRICE_CONVERGENCE.md)

## Scope and replication

The analysis uses export 120875, covering 39 securities and 22 trading sessions from 2 to 31 October 2023. The primary comparison crosses 32 configurations with two rules for handling nested groups. A single-price benchmark is evaluated separately. The same ten dates support both walk-forward designs.

Follow the [replication instructions](../README.md) and verify the input hashes before running `python reproduce.py`. This rebuilds tables and figures from saved diagnostics, guarded intervals and OHLCV. Re-estimating the order-book partitions requires the underlying book files. The manuscript drafts are separate from the generated reports.

## 1. What happens during one minute

1. Read a final LOB file from `data/processed/FOB/LOB/`. Match its ISIN to `Tick_step` and `1min` in [assets.csv](../data/assets.csv). These give the minimum price increment and the asset-specific price radius.
2. Restrict the book to the requested dates, inclusive, and timestamps from 09:00 through 17:00. Group timestamps by minute and keep the last observed snapshot in each group. Remove exact duplicate rows. A minute without observations contributes no row.
3. Keep prices between the best bid minus the radius and the best ask plus the radius. This defines the book used to calculate coverage.
4. Apply the existing [LOB preprocessing](../src/models/clustering_preprocessing.py). On each side, estimate a Gaussian kernel density over prices weighted by displayed size. The bandwidth is **1.5 ticks**. Multiply the estimated density at each price by its size, then scale the result to the interval [0, 1] within the snapshot.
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

Seven securities use the [empirical October grids](../src/models/tick_recovery.py). For these books, apply the euro radius before converting to cumulative tick indices across price bands. The other 32 use fixed increments. A later off-grid observation can invalidate a persistence horizon independently of the current detection. The radii and grids should be frozen on prior data before prospective use.

## 3. Defining and separating zones

We define a displayed liquidity zone as a bounded interval on one side of the limit order book containing an unusually large quantity of resting orders relative to its price extent. An interval may comprise one price level. A retained zone describes visible depth at the observation time. Hidden orders, executed volume and subsequent fills require distinct evidence.

[Kavajecz and Odders-White (2004), *Technical Analysis and Liquidity Provision*, Review of Financial Studies 17, 1043-1071](https://doi.org/10.1093/rfs/hhg057) document correspondence between support and resistance levels and peaks in book depth. [Cellier and Bourghelle (2007), *Limit Order Clustering and Price Barriers on Financial Markets*, working paper](https://doi.org/10.2139/ssrn.966454) document clustering around prominent prices on Euronext. These findings motivate studying local concentrations and their relationship with price. They leave the numerical thresholds and forecasting performance open to empirical investigation.

The KDE smooths size in price space before clustering. It does not impose contiguous membership along the price axis. An algorithm may put levels at ticks 1 and 5 in one group and levels at 2 and 4 in another. Projecting these labels onto price creates containment even when their transformed features are well separated. The replay holds the KDE and memberships fixed. Evaluating the effect of smoothing itself would require a separate fit with alternative bandwidths or no smoothing.

We compare every unordered pair on the same book side using inclusive tick endpoints. A nested pair has one interval entirely inside another. Partial overlap is intersection without containment. Adjacent intervals have consecutive endpoints with no common tick. Distinct zones must leave at least one intervening tick. For a three-level chain there are three nested pairs and two distinct children. We distinguish the fraction of valid snapshots containing any nesting, the number of distinct children divided by the number of clusters, and nested pairs divided by all same-side pairs. Pooled ratios use summed counts. Mean incidence weights dates equally after averaging available asset-day means. Undefined ratios are omitted. A child with more than one container is assigned to the narrowest container, breaking ties by lower endpoint.

The [interval implementation](../src/models/zone_structure.py) uses inclusive width $w=1+i_{max}-i_{min}$ in tick coordinates. Assigned volume $v$ sums each member level once. The reference side contains $N_s$ ticks from its lowest through highest observed price, including gaps, and total displayed volume $V_s$. Require

$$
w\le 10,\qquad v/V_s\ge 0.01,\qquad (v/w)/(V_s/N_s)>1.5.
$$

The last ratio is relative density. These choices reflect exploratory work on Airbus in October. They are design parameters rather than thresholds established in the literature.

1. **Filter** applies these thresholds directly to each group.
2. **Guarded** considers the narrowest parents first. Sum the assigned mass of a parent and its immediate children within the parent bounds. Only absorb the children if the pooled group qualifies. Otherwise the separate candidates remain available.

For either rule, sort eligible groups by decreasing assigned density, decreasing assigned volume and increasing lower price. Within each side discard intervals that intersect or are adjacent to an accepted one. Every final pair on the same side has at least one intervening tick. There is no primary limit on zone count. Raw noise comprises unassigned levels. Background depth comprises volume outside retained intervals, including rejected groups. These quantities differ even for a model assigning every price.

## 4. Concentration and overlap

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

We evaluate each algorithm's proposed union of intervals. We do not compute the supremum over all sets. The study-specific score uses $\lambda=1$. A loss for minimizing the same selection objective would be $-Q_1$. Individual estimators retain their own fitting algorithms. ELC supplies the concentration term for selection across sessions. Equal bid and ask weights prevent a large side from dominating. The density eligibility multiplier and the penalty on tick share are separate choices.

At $\lambda=1$, an equivalent expression for one side is $\sum_{i\in A_s}(v_{si}/V_s-1/N_s)$. Each included tick contributes its volume share above or below the uniform reference. An empty tick costs $1/N_s$. For example, intervals containing 40% of volume in 10% of ticks score 30 percentage points on that side. Selecting the whole band scores zero. Sparse books can favor isolated high-volume levels, motivating the single-price benchmark. The uniform reference is a descriptive baseline, not an empirical claim about typical depth or a statistical significance test.

### Primary selection and test score

For each minute, let $C_t$ be the eligible candidates on both sides after any guarded merging but before final separation. Compare pairs only within side. Form a set $D_t$ containing each nested child and both participants in each partial overlap. Count each affected group once. Adjacency affects separation only. Define $O_t=|D_t|/|C_t|$ when candidates exist and zero otherwise.

$$
\mathrm{Eval}_t=\mathrm{ELC}_t(1-O_t).
$$

Compute the product **before** averaging. For example, if one of five eligible groups is a nested child and ELC is 25 points, Eval is 20 points. The fraction of minutes with any overlap is a separate descriptive statistic. Final ELC includes all original volume within accepted boundaries, even levels labelled as noise. A side without zones contributes zero. Invalid fits and empty selections contribute zero to the score. Exclude invalid fits from structural incidence ratios.

## 5. Walk-forward tuning protocol

The snapshot job fits each candidate once per minute. A separate selection job reuses its diagnostics. It chooses one configuration across assets for each fold. No historical order books are pooled into a single clustering fit.

| Strategy | History | Validation | Test block | Folds with 22 sessions |
|---|---|---|---|---:|
| expanding | Starts at 10 sessions and grows by one | Latest 2 sessions | 1 session | 10 |
| rolling | Latest 10 sessions before validation | Latest 2 sessions | 1 session | 10 |

All strategies first test on session 13. For the last daily fold, expanding uses sessions 1–19, rolling uses 10–19, both validate on 20–21 and test on 22. The calendar is the union of dates with usable observations. Missing asset-days are omitted. Check coverage in `daily.csv` and the worker skip logs before comparing assets. At least 13 sessions are required.

### Parameter selection

The [selection script](../src/models/adjusted_walk_forward.py) uses `eval_cluster` (Eval) for the main comparison. In each window, average minute scores within security-days, days within securities and securities equally. Exclude candidates with mixed-side groups or nonpositive window means in either block. Maximize the average of the history and validation scores, each weighted 50%. Break ties by higher validation score, then ascending configuration and rule names. Freeze the choice for the next test day. Average securities equally within each test date, then average dates equally.

The [fold table](../results/adjusted_wf/folds.csv) records both joint selection and selection restricted to each rule. The `quality` sensitivity selects on unadjusted ELC. The `strict_elc` sensitivity gives zero to a minute with any eligible intersection or adjacency. The columns `test_eval` and `test_elc` always report the two respective outcomes regardless of selection objective. Multiply stored fractions by 100 for points. The [full ranking](../results/report/ranking_comparison.csv) describes fixed configurations over test days and orders them by Guarded Eval.

## 6. Benchmarks and persistence

Apply the same eligibility and separation rules to individual ticks. In a supplementary comparison keep at most ten intervals across both sides by assigned volume. This exploratory cap was examined after the unrestricted results. Only unadjusted ELC is available for the capped comparison.

For persistence, freeze the original intervals, reference bands and unaffected fraction. At 1, 5 and 15 minutes recompute enclosed shares using later volume within the original bands, subtract the original tick shares and apply the initial penalty. Require all three horizons within session and positive later volume on each side. The matched initial score can therefore differ from the full test mean. This measures depth at the same prices, without tracking order identities. Future outcomes never enter selection.

Check fixed rankings on complete 481-minute days and by removing one security or date at a time.

For H2, follow the [matched-control protocol](../results/PRICE_CONVERGENCE.md) and [contact results](../results/PRICE_CONVERGENCE_RESULTS.md). The 15-minute comparison uses subsequent high-low intersections using end-labelled candles. Its sample and denominator differ from the fixed-band persistence experiment.
