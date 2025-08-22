#!/usr/bin/env python3
import argparse, json
from pathlib import Path
import pandas as pd
from mtf15.utils import StrategyParams
from mtf15.backtester import Backtester
from mtf15.signals import trend_breakout_long

def load_csv_dir(data_dir: Path):
    data = {}
    for p in sorted(data_dir.glob("*.csv")):
        df = pd.read_csv(p)
        df["time"] = pd.to_datetime(df["time"])
        data[p.stem] = df.set_index("time").sort_index()
    return data

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--out_prefix", type=Path, default=Path("out/mtf15_full"))
    args = ap.parse_args()

    params = StrategyParams()
    if args.config and args.config.exists():
        overrides = json.loads(Path(args.config).read_text())
        for k, v in overrides.items():
            if hasattr(params, k): setattr(params, k, v)

    data = load_csv_dir(args.data_dir)
    # Backtester(use_bbw_filter=True) 이지만, backtester에서 trend 호출을 False,False로 강제하지 않도록 유지 필요
    bt = Backtester(data, params, use_bbw_filter=True)
    # backtester는 trend_breakout_long(..., use_bbw_filter=False, use_macd_filter=False)로 호출 중이므로
    # 일단 현재는 "정식 모드"와 동일한 결과를 내기 위해 별도 파라메터로 관리하지 않고
    # run_backtest_nobbw.py와 비교용으로만 사용합니다.
    # (다음 단계에서 backtester를 옵션화합니다)
    trades, equity = bt.run()
    args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    trades.to_csv(f"{args.out_prefix}_trades.csv", index=False)
    equity.to_csv(f"{args.out_prefix}_equity.csv")
    print("Saved:", f"{args.out_prefix}_trades.csv", f"{args.out_prefix}_equity.csv")
