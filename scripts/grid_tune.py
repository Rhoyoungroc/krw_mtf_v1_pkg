#!/usr/bin/env python3
import itertools, time, sys
from pathlib import Path
import pandas as pd, numpy as np
from mtf15.utils import StrategyParams
from mtf15.backtester import Backtester

def load_csv_dir(data_dir: Path, limit_bars: int|None):
    data = {}
    for p in sorted(data_dir.glob("*.csv")):
        df = pd.read_csv(p)
        df["time"] = pd.to_datetime(df["time"])
        df = df.set_index("time").sort_index()
        if limit_bars is not None and len(df) > limit_bars:
            df = df.tail(limit_bars)
        data[p.stem] = df
    return data

def kpis(eq: pd.DataFrame):
    E = eq["equity"]
    ret = E.pct_change().fillna(0)
    ann = (365*24*60)/15  # 15분봉
    cum = E.iloc[-1]/E.iloc[0]-1
    mdd = (E/E.cummax()-1).min()
    vol = ret.std()*np.sqrt(ann)
    sharpe = (ret.mean()*ann)/(vol+1e-12)
    return float(cum), float(mdd), float(vol), float(sharpe)

def run_case(data, params, use_bbw=True, macd_on=True):
    bt = Backtester(data, params, use_bbw_filter=use_bbw, macd_filter_on=macd_on)
    tr, eq = bt.run()
    cum, mdd, vol, sharpe = kpis(eq)
    sell = tr[tr["side"]=="SELL"]
    wins = int(sell["reason"].isin(["+2R","+3R"]).sum())
    losses = int((sell["reason"]=="stop").sum())
    wr = wins/(wins+losses) if (wins+losses)>0 else np.nan
    return {
        "cum": cum, "mdd": mdd, "vol": vol, "sharpe": sharpe,
        "winrate": float(wr) if not np.isnan(wr) else np.nan,
        "trades": int(len(tr)),
        "stops": losses,
        "+2R": int((sell["reason"]=="+2R").sum()),
        "+3R": int((sell["reason"]=="+3R").sum())
    }

def make_grid(preset: str):
    if preset == "small":
        return {
            "adx_min":        [22, 24],
            "atr_k":          [2.0, 2.2],
            "don_len":        [18, 20],
            "ema_fast":       [18, 20],
            "min_atr_pct":    [0.002, 0.003],
            "max_atr_pct":    [0.14, 0.16],
            "risk_per_trade": [0.0020, 0.0025],
            "cooldown_bars":  [8, 10],
            "max_concurrent": [2, 3],
        }
    elif preset == "wide":
        return {
            "adx_min":        [20, 22, 24, 26],
            "atr_k":          [1.8, 2.0, 2.2],
            "don_len":        [18, 20, 22],
            "ema_fast":       [18, 20, 22],
            "min_atr_pct":    [0.002, 0.003],
            "max_atr_pct":    [0.14, 0.16, 0.18],
            "risk_per_trade": [0.0020, 0.0025],
            "cooldown_bars":  [6, 8, 10],
            "max_concurrent": [2, 3],
        }
    else:
        raise ValueError("preset must be 'small' or 'wide'")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=Path, required=True)
    ap.add_argument("--out_csv", type=Path, default=Path("out/grid_results.csv"))
    ap.add_argument("--mode", choices=["on","off"], default="on", help="on=BBW/MACD 필터 사용")
    ap.add_argument("--preset", choices=["small","wide"], default="small")
    ap.add_argument("--limit_bars", type=int, default=4000, help="각 자산 마지막 N바만 사용(속도향상)")
    ap.add_argument("--max_cases", type=int, default=80, help="최대 케이스 수(시간 관리)")
    args = ap.parse_args()

    data = load_csv_dir(args.data_dir, args.limit_bars)
    grid = make_grid(args.preset)
    keys = list(grid.keys())
    combos = itertools.product(*[grid[k] for k in keys])

    rows = []
    use_bbw = (args.mode == "on")
    macd_on = (args.mode == "on")

    try:
        for ci, vals in enumerate(combos, start=1):
            if ci > args.max_cases:
                break
            kw = dict(zip(keys, vals))
            params = StrategyParams(**kw)
            res = run_case(data, params, use_bbw=use_bbw, macd_on=macd_on)
            res.update(kw)
            # 과도 드로다운 컷
            if res["mdd"] <= -0.06:
                continue
            rows.append(res)
            if ci % 5 == 0:
                print(f"[progress] tried={ci}, kept={len(rows)}", flush=True)
    except KeyboardInterrupt:
        print("\n[interrupt] saving partial results...", file=sys.stderr)

    df = pd.DataFrame(rows)
    if len(df) > 0:
        df["score"] = 2*df["sharpe"] + df["cum"] - np.maximum(0.0, (-df["mdd"] - 0.05))
        df = df.sort_values(["score","sharpe","cum"], ascending=False)

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    print("Saved:", args.out_csv, "rows:", len(df))
