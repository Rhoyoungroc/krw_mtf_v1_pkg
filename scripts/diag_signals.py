#!/usr/bin/env python3
import pandas as pd
from pathlib import Path
from mtf15.utils import StrategyParams
from mtf15.backtester import Backtester

def load_csv_dir(data_dir: Path):
    data = {}
    for p in sorted(data_dir.glob("*.csv")):
        df = pd.read_csv(p)
        df["time"] = pd.to_datetime(df["time"])
        data[p.stem] = df.set_index("time").sort_index()
    return data

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=Path, required=True)
    args = ap.parse_args()
    params = StrategyParams()
    data = load_csv_dir(args.data_dir)
    bt = Backtester(data, params)
    import mtf15.signals as S
    for asset, df in bt.data.items():
        cnt_trend_mode = (df["ADX"] >= params.adx_min).sum()
        cnt_trend_break = sum(S.trend_breakout_long(df, i) for i in range(len(df)))
        cnt_range = sum(S.range_reversion_long(df, i, params.rsi_under) for i in range(len(df)))
        atr_ok = ((df["ATR"]/df["close"] >= params.min_atr_pct) & (df["ATR"]/df["close"] <= params.max_atr_pct)).sum()
        print(f"[{asset}] trend_mode={cnt_trend_mode}, trend_break={cnt_trend_break}, range_entry={cnt_range}, atr_ok={atr_ok}, bars={len(df)}")
