# ANN reconstruction results

Training array 120931 used cache 120930. All nine methods returned ten test folds with the same 39 securities in each fold and 186,882 pooled test windows per method. The input includes the completed candle of the labeled minute. This measures contemporaneous reconstruction. Future prediction and tradability remain untested.

[Daily results](../results/ann/folds.csv) | [Ranking](../results/ann/ranking.csv) | [Asset scores](../results/ann/assets.csv) | [Best checkpoints](../results/ann/checkpoints.csv) | [All 2,100 trial logs](../results/ann/training.csv)

## Mean performance over ten test dates

| Method | F1 | Precision | Recall | Mean worker hours |
|---|---:|---:|---:|---:|
| CNN-GRU | .4315 | .3741 | .5105 | 6.23 |
| Attention | .4305 | .3772 | .5021 | 5.58 |
| CNN | .4304 | .3766 | .5040 | 1.51 |
| GRU | .4284 | .3767 | .4983 | 6.11 |
| MLP | .4277 | .3778 | .4940 | .98 |
| Linear SVM | .4253 | .3675 | .5050 | 1.03 |
| Logistic | .4250 | .3714 | .4972 | 1.54 |
| Frequency | .4245 | .3814 | .4787 | <.01 |
| Pivot | .1886 | .1211 | .4262 | <.01 |

F1 measures overlap of labeled side and tick positions. It is not the percentage of zones correctly located. CNN-GRU beat the pooled training frequency profile on all ten dates and on 23 of 39 securities by mean daily asset F1. Its asset averages ranged from .320 to .494. Precision fell versus frequency while recall rose. CNN-GRU beat CNN on eight dates but gained only .0010 mean F1 at about four times the reported worker time. Runtime includes tuning in the final invocation.

## Did training converge?

![Selected trial losses for all fitted methods and folds](../results/ann/curves.png)

Blue shows training loss and orange validation loss. The vertical line marks minimum validation loss. Each chart uses its own scale. The epoch CSV uses one-based epochs and zero-based fold and trial IDs. Filter selected to True for the winning trial. Curves show loss, not per-epoch F1. The original archive contains no per-epoch predictions or gradients.

| Method | Median epochs run | Median best epoch | Median initial validation loss | Median minimum | Median final |
|---|---:|---:|---:|---:|---:|
| CNN-GRU |27|18.5|.71460|.70821|.70991|
| Attention |38.5|33|.71478|.70869|.70891|
| CNN |40.5|30.5|.71595|.70888|.70907|
| GRU |24|14.5|.71560|.71108|.71255|
| MLP |30.5|22.5|.71548|.71175|.71180|

All 70 fitted model-fold selections match the logged minimum validation loss. No selected deep network exhausted 100 epochs. The curves support keeping early stopping. Loss plateaus do not establish an optimal solution. Validation F1 for CNN-GRU had median .43055, close to its test mean. The small improvement over frequency is the main concern.

## Next experiment

1. Keep CNN as the inexpensive reference. Compare against training-only per-security frequency profiles to measure how much comes from security-specific tick patterns. Keep the same rolling splits.
2. Align price inputs with the output grid. Current OHLC offsets are divided by an asset radius while labels are in ticks. Test signed tick offsets from the last close using the same tick mapping as labels. Verify candle alignment and quantify clipped labels from the server cache before changing targets.
3. Tune checkpoint selection against validation F1 using a fixed threshold grid, alongside validation loss. The current checkpoint minimizes loss and only then chooses the cutoff. Compare changes one at a time. Use later untouched dates for confirmation.
4. If a structural change is needed, test a CNN with a price-axis decoder that shares weights across neighboring ticks. Keep exact tick F1 primary. Add interval-level overlap and distance errors to diagnose near misses. A model using volume needs disclosure if H3 requires price alone. The current input includes volume.

The CSV archive cannot establish label clipping, alignment or the spatial pattern of mistakes. Retain the cache metadata and predictions.npz on the server. No model has been retrained in this audit.

## Reproduce the audit

From the repository root run `python src/models/ann_audit.py data/ann/ANN_results_120931.tar.gz`. The local archive is excluded from Git.

## Does training loss keep falling?

Eight of ten selected CNN-GRU trials decreased training loss at every epoch. In all ten, final training loss was below the value at the best validation checkpoint while final validation loss was higher. This is consistent with some overfitting after the validation minimum. It gives little reason to increase the epoch cap. The [price-only experiment](ANN_PREDICTION.md#price-only-experiment) monitors validation F1 directly.
