#!/usr/bin/env python3
import argparse, json, sys
import pandas as pd
from pathlib import Path
from mtf15.utils import StrategyParams
from mtf15.backtester import Backtester
def load_csv_dir(data_dir: Path):
    data={}
    for p in sorted(data_dir.glob("*.csv")):
        df=pd.read_csv(p)
        if not {"time","open","high","low","close","volume"}<=set(df.columns):
            print(f"Skip {p.name}: missing columns", file=sys.stderr); continue
        df["time"]=pd.to_datetime(df["time"]); df=df.set_index("time").sort_index()
        data[p.stem]=df
    if not data: raise SystemExit("No valid CSVs found in data_dir")
    return data
def main():
    ap=argparse.ArgumentParser(description="KRW-MTF V1.0 Backtest (CSV-based)")
    ap.add_argument("--data_dir", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--out_prefix", type=Path, default=Path("out/mtf15"))
    args=ap.parse_args()
    params=StrategyParams()
    if args.config and args.config.exists():
        overrides=json.loads(Path(args.config).read_text())
        for k,v in overrides.items():
            if hasattr(params,k): setattr(params,k,v)
    data=load_csv_dir(args.data_dir); bt=Backtester(data, params)
    trades,equity=bt.run()
    args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    trades.to_csv(f"{args.out_prefix}_trades.csv", index=False)
    equity.to_csv(f"{args.out_prefix}_equity.csv")
    print("Saved:", f"{args.out_prefix}_trades.csv", f"{args.out_prefix}_equity.csv")
if __name__=="__main__": main()
