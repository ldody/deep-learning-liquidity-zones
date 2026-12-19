# Liquidity zones in the October 2023 order book

The completed analysis covers 39 securities and 22 trading sessions. It compares liquidity-zone definitions and tests whether future price ranges reach identified zones more often than matched intervals.

| Question | Methods | Results |
|---|---|---|
| H1 - Liquidity concentration | [Clustering and validation](docs/CLUSTERING.md) | [Selection, characterization and persistence](results/CLUSTERING_RESULTS.md) |
| H2 - Price convergence | [Matched intervals](results/PRICE_CONVERGENCE.md) | [Reach rates and conditional logistic estimates](results/PRICE_CONVERGENCE_RESULTS.md) |

[Conditional attraction](results/CLUSTERING_PAPER_APPENDIX.md#a12-conditional-attraction) compares matched contact across sizes, distances, densities, market conditions and persistence windows. [Figure 4](results/reach/conditional.pdf) shows the 15-minute results.

[Manuscript methods](docs/CLUSTERING_METHODS_PAPER.md) | [Manuscript results](docs/CLUSTERING_RESULTS_PAPER.md) | [First passage](results/reach/FIRST_PASSAGE.md) | [ANN design](docs/ANN_PREDICTION.md) | [ANN results and learning curves](docs/ANN_RESULTS.md)

## Reproduce the tables and figures

Use Python 3.10.4 from the repository root. Activate an isolated environment and run the following commands.

```bash
python -m pip install -r requirements-results.txt
python reproduce.py
```

The command reconstructs the published analysis from the verified guarded export and one-minute OHLCV. It runs the walk-forward comparison, structural checks, matched-control analysis and reporting. It replaces the corresponding final outputs in `results/`. Temporary extracted books, matches and intermediate files are discarded on exit. Allow several GB of temporary space.

### Required inputs

Market data and the server export are excluded from Git. Obtain the following files from the study data provider or author before running. [Input hashes](inputs.sha256) identify the exact files used for the local replication. Use `sha256sum -c inputs.sha256` in Bash to verify them.

| Location | Contents |
|---|---|
| `data/assets.csv` | ISIN, RIC, tick size and study radii |
| `data/raw/OHLCV/<RIC>_OHLCV.csv` | 39 files with Local Time, Open, High, Low, Close and Volume |
| `data/guarded.tar.gz` | Export 120875, with report/daily.csv, report/metrics.csv and one minutes.parquet and zones.parquet per ISIN |

To use the original filename run `python reproduce.py --archive /path/to/guarded_120875.tar.gz`. The archive is a derived input. This command does not reconstruct order books or fit clustering models. The study's clustering implementation and compute-cluster jobs remain under `src/models/` and `slurm/`. Those jobs require the original order books and site-specific paths. No SLURM account is needed for the report reproduction.

## Output map

- [Combined ranking](results/report/ranking_comparison.pdf) compares Filter and Guarded across 32 settings.
- [Walk-forward scores](results/adjusted_wf/folds.csv) record the selection decision and subsequent test score per fold.
- [Robustness checks](results/review/REVIEW.md) include coverage, concentration, benchmark comparisons and statistical uncertainty.
- [Price convergence](results/reach/reach.pdf) uses end-labelled candles. The [five-minute comparison](results/reach/size_distance.csv) stratifies matched pairs by distance and relative volume.

The written interpretation is specific to export 120875. The two walk-forward designs share the same test dates. The ANN and execution work is separate from these completed results and is never started by the reproduction command.
