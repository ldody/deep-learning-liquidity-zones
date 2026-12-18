# Estimating liquidity zones from one-minute OHLCV observations

## Research question and scope

How accurately can an observer with access to one-minute open, high, low, close and traded volume (OHLCV) data reconstruct the location and extent of displayed bid and ask liquidity zones? Does temporal attention improve reconstruction over simpler architectures on the same observations?

**The prediction horizon is zero.** The input ends with the completed candle for the minute represented by the order book. The last book update may precede the last trade within that minute. The experiment therefore measures retrospective reconstruction. Claims about forecasting future liquidity, execution performance or trading profitability require separate tests.

The order book supplies the reference labels. Each fitted model receives only normalized OHLCV windows, with asset metadata used to construct coordinates. No future book, cluster identifier, order size, asset identifier or previous true zone mask enters the neural network. The task estimates membership, without estimating the full distribution of standing volume.

### Evidence status

| Comparison | Current implementation | Role in the paper |
|---|---|---|
| Frequency, MLP, CNN, GRU, CNN-GRU, CNN-GRU with attention | Common rolling runner in [zone_segmentation.py](src/models/zone_segmentation.py) | Primary six-model experiment once all folds finish |
| Logistic regression and polynomial SVC | Proposed | Machine-learning benchmarks |
| Rolling pivot, support and resistance levels | Proposed | Technical benchmark |

The batch runs the six implemented models. Section 7 specifies the three additional benchmarks planned for the same rolling evaluation.

## 1. Panel, timing and label provenance

The intended panel covers 39 assets and 22 trading sessions from 2 to 31 October 2023. The observational unit is an eligible asset-minute. The worker pools available observations across assets. Consequently a more frequently observed asset contributes more training examples. Report realized coverage by asset and day, including absences. This design evaluates later sessions for the same universe. It does not test transfer to unseen assets.

1. Choose a single exact clustering setting for all architectures. Archive the setting name, preprocessing and filtering rules, tick convention, selection criterion and selection dates with the run. See [clustering methodology](CLUSTERING.md). The upstream ECL and overlap measures evaluate label construction. ANN scores measure agreement with those labels.
2. Export 120875 contains guarded GMM K10 diagonal zones for all 39 assets on all 22 dates. Seven assets use empirical price-dependent grids. Validate these conventions before prospective claims.
3. [zone_dataset.py](src/models/zone_dataset.py) reads minutes.parquet and zones.parquet for each security. It verifies per-minute counts and unique timestamps. Exclude invalid fits and unmatched windows. Keep valid minutes with no detections as background examples. The end-labelled pilot matches 405,954 windows. The grid clips or excludes 2,551 of 2,440,480 intervals, including 2,550 for Worldline. Report the grid limitation and confirm the bar convention before final analysis.
4. For book minute $t$ rounded down, match the OHLCV timestamp $t$ for `start` or $t+1$ minute for `end`. Confirm the vendor convention, local clock and session boundaries before analysis. The runner takes exact matches and uses the available OHLCV rows without an additional intraday filter.

**Selection risk.** If the clustering setting or asset radii were chosen using all October data, describe the results as conditional on that definition. For a prospective claim, freeze both using earlier data and evaluate on untouched later sessions. Choosing the winning architecture from the ten test days also calls for independent confirmation of its performance.

## 2. Input representation

For each eligible asset $a$ and minute $t$, collect 100 consecutive observed bars ending at the matched candle. The tensor has dimension $100\times5$. Historical rows can cross session boundaries or time gaps. A window of 100 bars can span more than 100 clock minutes. Discard matches with fewer than 99 preceding rows. Forward-fill close within the asset, fill missing open, high and low from that row's close, and replace missing volume with zero. Nonfinite retained windows stop cache creation.

Let $C_{a,t}$ denote the closing price of the matched bar and $r_a$ the asset's configured `1min` radius in [assets.csv](data/assets.csv). For each OHLC component $P$ and each row $j$ in the window, use

$$
x^P_{a,j}=\frac{P_{a,j}-C_{a,t}}{r_a},
\qquad
x^V_{a,j}=\frac{V_{a,j}-\min_W V_a}{\max(\max_W V_a-\min_W V_a,10^{-8})}.
$$

Here $W$ is the current 100-row window. Constant volume maps to zero. Prices can exceed the unit interval. No panel-wide standardization is fitted. Archive the source and estimation period of each radius.

## 3. From intervals to a variable number of zones

Let $g_a(p)$ map a price to its integer tick coordinate. For a fixed tick $\delta_a$, use nearest-integer rounding of $p/\delta_a$. For the recovered books, use cumulative tick indices across the price bands. Set $c=g_a(C_{a,t})$. Enumerate $k=-128,\ldots,128$ separately for bid and ask. For saved intervals $[L_z,U_z]$ assigned to side $s$, define

$$
y_{a,t,s,k}=\mathbf{1}\{\exists z\text{ on side }s\text{ with }g_a(L_z)\le c+k\le g_a(U_z)\}.
$$

Each observation has 514 binary labels. All ticks inside an interval are positive, including gaps between constituent orders. Every positive tick receives equal weight regardless of volume. The target records the union of intervals on each side. Overlapping, nested and directly adjacent intervals on one side become one connected run. The original cluster count can therefore differ from the reference run count.

| Tick offset | −3 | −2 | −1 | 0 | +1 | +2 | +3 |
|---|---|---|---|---|---|---|---|
| Example bid | 1 | 1 | 0 | 1 | 0 | 0 | 0 |
| Example ask | 0 | 0 | 0 | 0 | 1 | 1 | 1 |

The example has two bid zones and one ask zone. Decode predictions by finding consecutive positive ticks on each side and converting their inclusive endpoints back to euros. Zero runs are allowed. There is no preset number of output intervals. The finite grid limits the representable range. An interval beyond the grid may be truncated or entirely lost. Report `clipped / intervals` from the cache metadata, counting each asset once. Independent outputs permit conflicting bid and ask predictions at one tick. Audit this before economic interpretation.

## 4. Rolling walk-forward evaluation

Use the sorted union of OHLCV session dates in the study period. Each worker initializes a new model, fits ten sessions, validates on the next two and tests on the following session. Shift all three windows by one session. All assets share the date boundaries. The runner expects exactly 22 sessions. The table gives inclusive trading dates in October 2023 and zero-based worker IDs.

| Fold | Training | Validation | Test |
|---:|---|---|---:|
| 0 | 2–13 | 16–17 | 18 |
| 1 | 3–16 | 17–18 | 19 |
| 2 | 4–17 | 18–19 | 20 |
| 3 | 5–18 | 19–20 | 23 |
| 4 | 6–19 | 20–23 | 24 |
| 5 | 9–20 | 23–24 | 25 |
| 6 | 10–23 | 24–25 | 26 |
| 7 | 11–24 | 25–26 | 27 |
| 8 | 12–25 | 26–27 | 30 |
| 9 | 13–26 | 27–30 | 31 |

```text
Fold 0   TTTTTTTTTTVVE.........
Fold 1   .TTTTTTTTTTVVE........
Fold 2   ..TTTTTTTTTTVVE.......
Fold 9   .........TTTTTTTTTTVVE
```

T denotes estimation, V validation, E evaluation and dots unused sessions. The first 12 sessions provide the initial estimation and validation period. The ten test days are distinct. A previously tested date can enter a later training or validation period once observed. Partition membership follows the label minute. Earlier bars may supply input history across boundaries. No embargo is imposed. Overlapping histories and training windows induce dependence.

## 5. Implemented comparison models

| Worker | Feature extraction before the common neural head | Main comparison |
|---|---|---|
| `frequency` | Average training masks at each side and relative tick, pooled across assets. Repeat this fixed probability map for every observation. | How much does the typical location relative to the close explain? |
| `mlp` | Flatten 500 inputs, then 64 ReLU units | Does a simple nonlinear mapping suffice? |
| `cnn` | Convolutional block below, then 32 filters of width 3, stride 1, valid padding, ReLU and global average pooling | Local patterns in the bar sequence |
| `gru` | Average pooling over consecutive groups of four bars, then a 24-unit GRU returning the last state | Temporal recurrence |
| `cnn_gru` | Convolutional block then a 24-unit GRU returning the last state | Learned local features before recurrence |
| `attention` | Same convolutional block and GRU, retaining all 25 states for learned weighted averaging | Incremental contribution of temporal pooling by attention |

The shared convolutional block uses 16 one-dimensional filters of width 5, stride 2, same padding, ReLU and max pooling of width and stride 2. Sequence length falls from 100 to 50 to 25. All neural architectures then use a dense 64-unit ReLU layer followed by 514 linear logits with initial bias −3, reshaped to $2\times257$. The MLP therefore has two hidden layers of 64 units each. Independent sigmoid probabilities allow many simultaneous positives. No dropout or explicit weight penalty is configured.

For the attention model, hidden states $h_j$ receive a learned scalar score and a temporal softmax weight

$$
\alpha_j=\frac{\exp(w^\top h_j+b)}{\sum_{u=1}^{25}\exp(w^\top h_u+b)},
\qquad h^*=\sum_{j=1}^{25}\alpha_j h_j.
$$

The CNN-GRU versus attention comparison holds the convolution and recurrent dimensions fixed. Attention changes the summary of the sequence. The other comparisons also change representation or model capacity, so attribute their differences to the complete architectures.

## 6. Training, stopping and threshold selection

For a single observation let $D=514$, $p_i=\sigma(z_i)$ and $y_i$ be the corresponding binary label. The implemented loss averages the following quantity across observations

$$
\mathcal L=-\frac{1}{D}\sum_{i=1}^D[y_i\log p_i+(1-y_i)\log(1-p_i)]
+1-\frac{2\sum_i y_i p_i+1}{\sum_i y_i+\sum_i p_i+1}.
$$

Binary cross-entropy is evaluated from logits. Soft Dice rewards overlap under sparse positive labels. Both sides enter one Dice term per observation. The smoothing constant keeps the term finite for empty masks. The criterion does not explicitly penalize fragmentation, cross-side conflicts or boundary distance.

| Choice | Default |
|---|---|
| Optimizer and learning rate | Adam, 0.001 |
| Batch and training order | 512 examples, Keras array shuffle within training |
| Seed | 42 for each neural fit, one seed per architecture and fold |
| Epoch limit | 10 |
| Early stopping | Two consecutive complete epochs without strictly lower validation loss |
| Checkpoint | Restore the lowest finite complete-epoch validation loss |
| Time budget | Check elapsed worker time against 47 minutes at training batch and epoch boundaries. A partial epoch cannot replace the checkpoint. No completed checkpoint causes failure. |
| Probability threshold | One threshold per model and fold, shared across assets, sides and ticks |

For the restored network or training-frequency map, maximize pooled validation F1 over

`0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8`.

Use $p_i\ge\tau$ and choose the smallest maximizing threshold. Validation without positives stops the run. Freeze the threshold for the next test day. Architecture settings are fixed in advance. Only the checkpoint and threshold are selected on validation. There is no broad neural hyperparameter search. Record any changes after the pilot and rerun all folds consistently if the protocol changes.

## 7. Proposed machine-learning and technical benchmarks

Use the same asset-minutes, target masks and rolling folds as the neural models. Estimate model parameters on training data and tune on validation data. Include valid minutes with empty masks in scoring. Report any restricted sample separately.

### Logistic regression and support vector classification

Flatten each 100-bar OHLCV window into 500 features and estimate a binary classifier for each of the 514 side and tick combinations.

| Model | Proposed estimator | Decision rule |
|---|---|---|
| Logistic regression | Independent `LogisticRegression(max_iter=1000)` models through `MultiOutputClassifier` | Select a shared probability threshold using the validation grid in Section 6. |
| Polynomial support vector classifier | `OneVsRestClassifier` with `SVC(kernel="poly", probability=False)` | Predict membership when the decision margin is at least zero. |

For a training coordinate with only one class, return that constant. Record the number of such coordinates. Log library versions and resolved estimator parameters including regularization, kernel degree, gamma and convergence limits. Kernel SVC may exceed the one-hour cap at panel scale. Time one fold before scheduling all outputs. If necessary, report a prespecified common subsample for all compared methods or label a linear approximation separately.

### Rolling pivot points

The proposed benchmark uses a rolling mean of closes as the central pivot. For window $w\in\{1,3,5,10,15,30\}$ observed bars, let $P$ be the mean close, $H$ the maximum high and $L$ the minimum low. The six derived levels are

$$
\begin{aligned}
R_1&=2P-L & S_1&=2P-H\\
R_2&=P+(H-L) & S_2&=P-(H-L)\\
R_3&=H+2(P-L) & S_3&=L-2(H-P).
\end{aligned}
$$

Compute levels on the same available raw bars. Map support to bid and resistance to ask as a modeling assumption. Use $P$ only to construct the six levels because the pivot has no intrinsic side. Round levels to tick coordinates, expand each by a symmetric half-width $b\in\{0,1,2,3,5\}$ ticks, clip to the grid and union by side. Select $(w,b)$ by validation F1 over 30 combinations, breaking ties by smaller width then shorter window.

## 8. Test metrics and interpretation

Within each test day, pool counts across eligible asset-minutes, sides and ticks. With $TP$, $FP$ and $FN$ defined on the binary masks, compute

$$
\mathrm{Precision}=\frac{TP}{TP+FP},\qquad
\mathrm{Recall}=\frac{TP}{TP+FN},\qquad
F_1=\frac{2TP}{2TP+FP+FN},\qquad
\mathrm{IoU}=\frac{TP}{TP+FP+FN}.
$$

Zero denominators yield zero. The primary ranking is the arithmetic mean of the ten daily F1 values. Report their sample standard deviation and the equal-day means of precision, recall and intersection over union (IoU). F1 and IoU use the same underlying counts. Their daily rankings are equivalent. Within a day, assets with more positive or predicted ticks can have greater influence.

For each minute $m$, count connected runs separately by side and sum them to obtain $K_m$. Report

$$
\mathrm{MAE}_{K}=\frac{1}{N}\sum_{m=1}^N|\widehat K_m-K_m|.
$$

Count error helps identify fragmented predictions but cannot establish location accuracy. Report it alongside F1. Also inspect per-asset scores for concentration of performance. A high F1 establishes agreement with the chosen reference definition. It does not establish that a zone persists, predicts returns or improves execution.

### Suggested statistical analysis, pending implementation

Prespecify CNN-GRU with attention versus CNN-GRU as the primary paired comparison. For each shared test day report the F1 difference, its mean and median, wins, ties and losses. Show all ten paired differences. Treat the date as the comparison unit to retain common market shocks. Do not treat adjacent ticks or minutes as independent trials. Ten dates and overlapping estimation windows limit inference. An exact paired sign test excluding ties is exploratory and assumes independent signs across days. If reporting several planned tests, apply Holm correction across the declared family. The current runner provides descriptive statistics only.

## 9. Reproduction and reporting checklist

1. Archive the Git revision, Python 3.10.4 environment and package versions, hardware, source books, asset metadata, clock convention and selected clustering configuration. The seed alone does not guarantee bitwise reproducibility.
2. From the repository root run the following commands after assigning the actual setting and candle convention. The pilot fits fold zero across all six models. Continue only after `pilot.csv` exists and the protocol is unchanged.

```bash
bash slurm/ANN_zones.bash pilot 120875 gmm_k10_diag_guarded end
bash slurm/ANN_zones.bash continue "$CACHE_ARRAY_ID"
```

3. [ANN_zones.bash](slurm/ANN_zones.bash) schedules 39 cache workers, then six workers per fold. The default cap is six simultaneous tasks per array, each with four CPUs, 12 GiB and a 59-minute scheduler limit. Training has a soft cutoff. Validation, prediction and export can still time out. Caches use vectorized windows and packed masks, and workers reuse the same labels.
4. Under `results/ann_zones/<cache_array_id>/` require 60 unique model–fold rows in `folds.csv` and six rows in `ranking.csv`. Check all ten test dates and matching sample sizes across models. A pilot also writes a ranking, so verify the fold count. Do not average failed or missing folds silently.
5. Review each model/fold's `run.json` for settings and asset coverage, `scores.csv` for thresholds and stopping, and `assets.csv` for heterogeneity. Neural fits add `history.csv` and `best.weights.h5`. The reported seconds exclude final file export. Use scheduler elapsed time for compute accounting.
6. `zones.csv.gz` contains predicted euro bounds. `predictions.npz` preserves minutes with no predicted zones, asset IDs, tick centers and packed reference and predicted masks. Unpack with `np.unpackbits(array, axis=-1, count=257)`. Axis order is sample, side (bid then ask), tick offset.
7. For the paper report the final label setting, realized asset and minute counts, excluded observations, clipped intervals, threshold distribution, best epochs, budget stops and runtime alongside the following comparison. Include proposed benchmarks only after evaluating them on the same folds.

| Model | Test days | Mean F1 ± SD | IoU | Precision | Recall | Zone-count MAE | Time per fold |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frequency | — | — | — | — | — | — | — |
| MLP | — | — | — | — | — | — | — |
| CNN | — | — | — | — | — | — | — |
| GRU | — | — | — | — | — | — | — |
| CNN-GRU | — | — | — | — | — | — | — |
| CNN-GRU with attention | — | — | — | — | — | — | — |

Dashes indicate missing results. Populate from the complete server report. Use the same columns for additional benchmarks once available.
