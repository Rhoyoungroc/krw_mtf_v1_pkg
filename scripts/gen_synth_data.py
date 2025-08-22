#!/usr/bin/env python3
import numpy as np, pandas as pd
from pathlib import Path
def make_series(base_price, periods, drift=1e-5, vol=0.0025, seed=1):
    rng=np.random.default_rng(seed); eps=rng.normal(drift,vol,size=periods); prices=[base_price]
    for e in eps: prices.append(prices[-1]*(1+e))
    return np.array(prices[1:])
def ohlcv(close, idx):
    close=pd.Series(close, index=idx); open_=close.shift(1).fillna(close.iloc[0])
    ret=close.pct_change().fillna(0).rolling(20).std().fillna(0.002)
    high=pd.concat([open_,close],axis=1).max(axis=1)*(1+ret*0.6)
    low =pd.concat([open_,close],axis=1).min(axis=1)*(1-ret*0.6)
    vol =(ret*1e8).abs().astype(int)+1
    return pd.DataFrame({"time":idx,"open":open_,"high":high,"low":low,"close":close,"volume":vol})
def main(out_dir: Path, days=30):
    out_dir.mkdir(parents=True, exist_ok=True); periods=days*96
    idx=pd.date_range("2025-05-01", periods=periods, freq="15min")
    assets={"KRW-BTC":100_000_000,"KRW-ETH":6_000_000,"KRW-SOL":180_000}; seed=42
    for name,base in assets.items():
        prices=make_series(base, periods, seed=seed); df=ohlcv(prices, idx)
        df.to_csv(out_dir/f"{name}.csv", index=False); seed+=1
    print("Synthetic CSVs saved to", out_dir)
if __name__=="__main__":
    import argparse; ap=argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=Path, required=True); ap.add_argument("--days", type=int, default=30)
    args=ap.parse_args(); main(args.out_dir, args.days)
