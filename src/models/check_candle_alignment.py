"""Optional candle alignment audit using local minute-binned filled orders."""
from pathlib import Path
import pandas as pd

assets = pd.read_csv('data/assets.csv').set_index('ISIN')
rows = []
for path in sorted(Path('data/processed/FOB').rglob('*_FO.parquet.gzip')):
    ric = assets.loc[path.name[:12], 'RIC']
    trades = pd.read_parquet(path).groupby(level=0).trade_price.agg(['min','max'])
    candles = pd.read_csv(f'data/raw/OHLCV/{ric}_OHLCV.csv',index_col=0,parse_dates=True)
    start, end = [candles.reindex(trades.index + pd.Timedelta(minutes=k)).reset_index(drop=True)
                  for k in (0,1)]
    both = start.High.notna() & start.Low.notna() & end.High.notna() & end.Low.notna()
    def matches(frame):
        return int((both & frame.High.eq(trades['max'].to_numpy()) &
                    frame.Low.eq(trades['min'].to_numpy())).sum())
    rows.append(dict(ric=ric,source=str(path.as_posix()),common=both.sum(),
                     start=matches(start),end=matches(end)))
if not rows:
    raise SystemExit('No local filled-order archives found')
audit = pd.DataFrame(rows)
print(audit.to_string(index=False))
print(audit[['common','start','end']].sum())
audit.to_csv('results/reach/alignment.csv',index=False)
