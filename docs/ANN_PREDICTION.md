# Estimating liquidity zones from one-minute OHLCV observations

## Research question and scope

How accurately can an observer with access to one-minute open, high, low, close and traded volume (OHLCV) data reconstruct the location and extent of displayed bid and ask liquidity zones? Does temporal attention improve reconstruction over simpler architectures on the same observations?

**The prediction horizon is zero.** The input ends with the completed candle for the minute represented by the order book. The last book update may precede the last trade within that minute. The experiment therefore measures retrospective reconstruction. Claims about forecasting future liquidity, execution performance or trading profitability require separate tests.

The order book supplies the reference labels. Each fitted model receives only normalized OHLCV windows, with asset metadata used to construct coordinates. No future book, cluster identifier, order size, asset identifier or previous true zone mask enters the neural network. The task estimates membership, without estimating the full distribution of standing volume.

## 1. Panel, timing and label provenance

The intended panel covers 39 assets and 22 trading sessions from 2 to 31 October 2023. The observational unit is an eligible asset-minute. The worker pools available observations across assets. Consequently a more frequently observed asset contributes more training examples. Report realized coverage by asset and day, including absences. This design evaluates later sessions for the same universe. It does not test transfer to unseen assets.

1. Choose a single exact clustering setting for all architectures. Archive the setting name, preprocessing and filtering rules, tick convention, selection criterion and selection dates with the run. See [clustering methodology](CLUSTERING.md). The upstream ECL and overlap measures evaluate label construction. ANN scores measure agreement with those labels.
2. Export 120875 contains guarded GMM K10 diagonal zones for all 39 assets on all 22 dates. Seven assets use empirical price-dependent grids. Validate these conventions before prospective claims.
3. [zone_dataset.py](../src/models/zone_dataset.py) reads minutes.parquet and zones.parquet for each security. It verifies per-minute counts and unique timestamps. Exclude invalid fits and unmatched windows. Keep valid minutes with no detections as background examples. Report matched windows and clipped intervals from the current cache. The four-security trade audit supports end-labelled bars. See results/reach/alignment.csv.
4. For book minute $t$ rounded down, match the OHLCV timestamp $t$ for `start` or $t+1$ minute for `end`. Confirm the vendor convention, local clock and session boundaries before analysis. The runner takes exact matches and uses the available OHLCV rows without an additional intraday filter.

**Selection risk.** If the clustering setting or asset radii were chosen using all October data, describe the results as conditional on that definition. For a prospective claim, freeze both using earlier data and evaluate on untouched later sessions. Choosing the winning architecture from the ten test days also calls for independent confirmation of its performance.

## 2. Input representation

For each eligible asset $a$ and minute $t$, require 150 observed bars ending at the matched candle for every method. Each candidate receives the last 30, 60, 100 or 150 bars. Histories may cross sessions or gaps. This keeps the evaluation minutes identical across lookbacks. Forward-fill close within the asset, fill missing open, high and low from that row's close, and replace missing volume with zero. Nonfinite retained windows stop cache creation.

Let $C_{a,t}$ denote the closing price of the matched bar and $r_a$ the asset's configured `1min` radius in [assets.csv](../data/assets.csv). For each OHLC component $P$ and each row $j$ in the window, use

$$
x^P_{a,j}=\frac{P_{a,j}-C_{a,t}}{r_a},
\qquad
x^V_{a,j}=\frac{V_{a,j}-\min_W V_a}{\max(\max_W V_a-\min_W V_a,10^{-8})}.
$$

Here $W$ is the candidate window. Constant volume maps to zero. Prices can exceed the unit interval. No panel-wide standardization is fitted. Archive the source and estimation period of each radius.

## 3. From intervals to a variable number of zones

Let $g_a(p)$ map a price to its integer tick coordinate. For a fixed tick $\delta_a$, use nearest-integer rounding of $p/\delta_a$. For the recovered books, use cumulative tick indices across the price bands. Set $c=g_a(C_{a,t})$. Enumerate $k=-128,\ldots,128$ separately for bid and ask. For saved intervals $[L_z,U_z]$ assigned to side $s$, define

$$
y_{a,t,s,k}=\mathbf{1}\{\exists z\text{ on side }s\text{ with }g_a(L_z)\le c+k\le g_a(U_z)\}.
$$

Each observation has 514 binary labels. All ticks inside an interval are positive, including gaps between constituent orders. Every positive tick receives equal weight regardless of volume. The target records the union of intervals on each side. Overlapping, nested and directly adjacent intervals on one side become one connected run. The original cluster count can therefore differ from the reference run count.

| Tick offset | Ã¢Ë†â€™3 | Ã¢Ë†â€™2 | Ã¢Ë†â€™1 | 0 | +1 | +2 | +3 |
|---|---|---|---|---|---|---|---|
| Example bid | 1 | 1 | 0 | 1 | 0 | 0 | 0 |
| Example ask | 0 | 0 | 0 | 0 | 1 | 1 | 1 |

The example has two bid zones and one ask zone. Decode predictions by finding consecutive positive ticks on each side and converting their inclusive endpoints back to euros. Zero runs are allowed. There is no preset number of output intervals. The finite grid limits the representable range. An interval beyond the grid may be truncated or entirely lost. Report `clipped / intervals` from the cache metadata, counting each asset once. Independent outputs permit conflicting bid and ask predictions at one tick. Audit this before economic interpretation.

## 4. Rolling walk-forward evaluation

Use the sorted union of OHLCV session dates in the study period. Each worker initializes a new model, fits ten sessions, validates on the next two and tests on the following session. Shift all three windows by one session. All assets share the date boundaries. The runner expects exactly 22 sessions. The table gives inclusive trading dates in October 2023 and zero-based worker IDs.

| Fold | Training | Validation | Test |
|---:|---|---|---:|
| 0 | 2Ã¢â‚¬â€œ13 | 16Ã¢â‚¬â€œ17 | 18 |
| 1 | 3Ã¢â‚¬â€œ16 | 17Ã¢â‚¬â€œ18 | 19 |
| 2 | 4Ã¢â‚¬â€œ17 | 18Ã¢â‚¬â€œ19 | 20 |
| 3 | 5Ã¢â‚¬â€œ18 | 19Ã¢â‚¬â€œ20 | 23 |
| 4 | 6Ã¢â‚¬â€œ19 | 20Ã¢â‚¬â€œ23 | 24 |
| 5 | 9Ã¢â‚¬â€œ20 | 23Ã¢â‚¬â€œ24 | 25 |
| 6 | 10Ã¢â‚¬â€œ23 | 24Ã¢â‚¬â€œ25 | 26 |
| 7 | 11Ã¢â‚¬â€œ24 | 25Ã¢â‚¬â€œ26 | 27 |
| 8 | 12Ã¢â‚¬â€œ25 | 26Ã¢â‚¬â€œ27 | 30 |
| 9 | 13Ã¢â‚¬â€œ26 | 27Ã¢â‚¬â€œ30 | 31 |

```text
Fold 0   TTTTTTTTTTVVE.........
Fold 1   .TTTTTTTTTTVVE........
Fold 2   ..TTTTTTTTTTVVE.......
Fold 9   .........TTTTTTTTTTVVE
```

T denotes estimation, V validation, E evaluation and dots unused sessions. The first 12 sessions provide the initial estimation and validation period. The ten test days are distinct. A previously tested date can enter a later training or validation period once observed. Partition membership follows the label minute. Earlier bars may supply input history across boundaries. No embargo is imposed. Overlapping histories and training windows induce dependence.

## 5. Nine comparison methods

The [study runner](../src/models/ann_study.py) uses one shared guarded GMM K10 diagonal target. Each method selects its own settings within each fold. Comparable lookback choices do not imply identical selected lengths.

| Method | Estimator |
|---|---|
| Frequency | Training prevalence for each side and relative tick, constant across minutes. No lookback. |
| Rolling pivots | For the window mean close P, maximum high H and minimum low L, bid levels are 2P-H, P-H+L and L-2(H-P). Ask levels are 2P-L, P+H-L and H+2(P-L). Round to ticks and test symmetric half-widths of 0, 1, 2, 3 or 5 ticks at all four lookbacks. |
| Logistic regression | Flattened window, independent linear logits and binary cross-entropy. |
| Linear SVM | Flattened window, independent linear margins and squared hinge loss. |
| MLP | Flattened window and a ReLU hidden layer. |
| CNN | Stride-two ReLU convolution, max pooling by two, second ReLU convolution with 32 filters of width three and global average pooling. |
| GRU | Average pooling by four followed by recurrent layers. |
| CNN-GRU | First convolution and pooling as in CNN followed by recurrent layers. |
| CNN-GRU with attention | CNN-GRU with a learned scalar score per time step and a softmax-weighted average of the last recurrent sequence. |

All five neural architectures end with a ReLU dense layer, dropout and 514 logits initialized with output bias -3. The MLP uses the same width for both hidden layers. Minimize mean binary cross-entropy plus one minus soft Dice per minute. For probabilities p and labels y, Dice equals (2 sum(py) + 1)/(sum(p) + sum(y) + 1) over both sides and all ticks.

## 6. Validation and tuning

Each of the seven fitted methods has a separate Optuna TPE study per fold with 30 completed or pruned trials, including eight startup trials. This samples the search space adaptively. It does not enumerate all combinations. The frequency and pivot rules use direct validation searches.

| Parameter | Candidates |
|---|---|
| Lookback | 30, 60, 100, 150 observed bars |
| Learning rate | Log-uniform from 0.0001 to 0.01 |
| Batch size | 128, 256, 512 |
| Logistic and linear SVM | Adam with L2 coefficient log-uniform from 1e-9 to 1e-5 |
| Neural optimizer | Adam or AdamW |
| Dense width and dropout | 32, 64, 128 and 0, 0.1, 0.2, 0.3 respectively |
| First convolution | 16, 32, 64 filters and kernel width 3, 5, 7 |
| Recurrent layers | 1 or 2 layers of 16, 32 or 64 units |

Train for up to 100 epochs. Halve the learning rate after four plateau epochs down to 1e-6. Early stopping uses validation loss with patience ten and minimum improvement 0.0001. Median pruning uses negative validation loss after eight completed trials and eight warmup epochs. Restore the minimum validation loss checkpoint. The training seed is 42. TPE starts at seed 42 and adds the number of existing trials on restart, so interrupted searches can follow different paths.

## 7. Operating point

Maximize pooled validation F1 over probability thresholds 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7 and 0.8. For the SVM use margins -2, -1.5, -1.25, -1.1, -1, -0.95, -0.9, -0.8, -0.6, -0.4, -0.2, 0, 0.2, 0.4 and 0.6. Predict positive at or above the threshold. Ties retain the first threshold. Select the trial or pivot configuration with highest validation F1. Apply the selected rule to the held-out day without refitting.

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

## 9. Server reproduction

From the repository root with Python 3.10.4, TensorFlow with AdamW and Optuna 4 or later, run the following for end-labelled candles. Substitute start for start-labelled candles. The pilot runs fold zero with the full trial budget. Retain its fold unchanged for the final comparison.

~~~bash
bash slurm/ANN_zones.bash pilot 120875 gmm_k10_diag_guarded end
# Set CACHE_ID to the numeric output directory printed at submission.
bash slurm/ANN_zones.bash continue "$CACHE_ID"
~~~

Alternatively use full in place of pilot to submit all ten folds immediately. Each array allows six concurrent tasks by default. Set CAP to adjust this. Each task requests four CPUs, 12 GiB and 24 hours. Training stops accepting trials after 23 hours and interrupts unfinished training at batch boundaries. Once the previous array has stopped, resume with the same cache ID and 1 for pilot or 10 for full.

~~~bash
bash slurm/ANN_zones.bash resume "$CACHE_ID" 10
~~~

Completed workers skip automatically. Interrupted trials restart from scratch. Never run simultaneous writers for a model and fold. Inspect ANN_zones_*.out and .err. Archive results/ann_study/<cache_id>/ranking.csv and folds.csv together with the commit, environment, cache metadata, per-fold assets.csv, scores.csv, predictions.npz, zones.csv.gz and tuning logs. Worker seconds cover only the final invocation. The report requires successful completion of all requested workers.

## 10. Monitor training every 30 seconds

Run this Bash block from the repository root on the login node. Replace `120931` with the **training array ID** printed at submission. Press Ctrl+C to stop monitoring. The jobs continue running.

~~~bash
JOB=120931
models=(Frequency Pivot Logistic SVM MLP CNN GRU CNN-GRU Attention)

while true; do
    clear
    date
    printf '\n%-6s %-14s %-6s %-10s %-10s %-14s\n' \
        "TASK" "MODEL" "FOLD" "TRIALS" "PROGRESS" "EPOCH"
    echo "----------------------------------------------------------------"

    for i in {0..89}; do
        f="ANN_zones_${JOB}_${i}.err"
        out="ANN_zones_${JOB}_${i}.out"
        [ -f "$f" ] || continue

        model=${models[$((i%9))]}
        fold=$((i/9+1))
        trials=$(grep -Ec 'Trial [0-9]+ (finished|pruned)' "$f" || true)
        epoch=$(grep -oE 'Epoch [0-9]+/[0-9]+' "$out" 2>/dev/null | tail -1 || true)
        count="$trials/30"
        if (( i%9 < 2 )); then count="-"; fi

        if grep -qE 'Traceback|OUT_OF_MEMORY|CANCELLED' "$f"; then
            progress="ERROR"
        elif grep -q "'model':" "$out" 2>/dev/null; then
            progress="100%"
        elif (( i%9 < 2 )); then
            progress="Running"
        else
            progress="$((trials*100/30))%"
        fi

        printf "%-6s %-14s %-6s %-10s %-10s %-14s\n" \
            "$i" "$model" "$fold" "$count" "$progress" "$epoch"
    done
    sleep 30
done
~~~

The display numbers folds 1–10, corresponding to folders 0–9. Only tasks with an error log appear. Progress counts completed and pruned trials in this array's logs, so a resumed array excludes trials from earlier submissions. An active first trial can show 0%. Frequency and pivot points have no Optuna trials. Check final job states with `sacct -X -j "$JOB" --format=JobID,State,Elapsed,ExitCode` because log messages alone cannot confirm success.

[Run 120931 results and learning curves](ANN_RESULTS.md)

## Price-only experiment

[Training diagnosis](ANN_RESULTS.md) motivates a separate rolling study. The target remains same-minute reconstruction of the guarded zones from completed OHLC candles. The experiment excludes volume inputs. The earlier OHLCV run used different checkpoint selection, so comparisons with that run cannot isolate the effect of volume.

| Worker | Training input and output |
|---|---|
| asset_frequency | Empirical side-by-tick frequency estimated separately for each security using training examples only. Select one pooled validation threshold. |
| price_cnn | Four OHLC channels with the cached security-specific price scaling and a dense output layer. |
| tick_cnn | Replace the input scaling with signed price offsets in local tick coordinates divided by 128. Use the empirical grid for banded securities. |
| tick_decoder | Project to four features at each of 257 prices. Apply shared convolutions of width five and three along price to produce two side logits. |
| tick_focal | Retain the decoder and weight the cross-entropy term by squared probability error. Retain the Dice term. |

Use the same rolling splits and 30 Optuna trials per CNN per fold. At every epoch select the pooled validation tick F1 maximum over the existing 15 thresholds. Save the first checkpoint attaining the highest score. Patience is ten epochs with minimum improvement 0.0001. Pruning uses validation F1. Learning-rate reduction still monitors validation loss. Trial CSVs include loss, val_loss, val_f1 and val_cut. Threshold search and checkpoint selection use validation data only. Compare exact tick F1 first. Secondary interval precision, recall and F1 match overlapping predicted and observed runs one to one within each minute and side in increasing price order. Even one overlapping tick counts, so broad intervals can look better on this metric.

Run from the repository root on the cluster with the original cache in place. Use the pilot first to verify resources and data. Wait for all pilot tasks and its report to finish before submitting full. Full skips completed workers. Resubmit the same command after a time limit once the prior array has stopped.

```bash
bash slurm/ANN_price.bash pilot 120930
# After the pilot report
column -s, -t results/ann_study/120930/price_v1/ranking.csv
bash slurm/ANN_price.bash full 120930
```

The full study has 50 tasks with five concurrent by default. The per-job limit is 24 hours. Results stay under price_v1. The pilot and full report use the same ranking and fold filenames. The full report supersedes the pilot. Inspect individual trial files with, for example, `tail results/ann_study/120930/price_v1/tick_cnn/0/0.csv`. This is a proposed run and has no measured improvement yet.
