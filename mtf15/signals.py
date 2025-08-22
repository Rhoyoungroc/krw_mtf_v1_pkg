from __future__ import annotations
import pandas as pd
from .indicators import atr, adx, ema, macd, rsi, bollinger, donchian, cci
from .utils import StrategyParams

def compute_indicators(df: pd.DataFrame, params: StrategyParams = StrategyParams()) -> pd.DataFrame:
    df = df.copy()
    df["ATR"] = atr(df["high"], df["low"], df["close"], params.atr_n)
    df["+DI"], df["-DI"], df["ADX"] = adx(df["high"], df["low"], df["close"], params.atr_n)
    df["EMA20"] = ema(df["close"], params.ema_fast)
    df["MACD"], df["MACDsig"], df["MACDhist"] = macd(df["close"])
    df["RSI"] = rsi(df["close"], 14)
    df["BBmid"], df["BBup"], df["BBlow"], df["BBBW"] = bollinger(df["close"], 20, 2.0)
    df["DON_up"], df["DON_low"] = donchian(df["high"], df["low"], params.don_len)
    df["CCI20"] = cci(df, 20)
    df["ATR_pct"] = df["ATR"] / df["close"]
    df["BBW_p10"] = df["BBBW"].rolling(200).quantile(0.10)
    return df

def is_trend_mode(row, adx_min: int) -> bool:
    return (row["ADX"] >= adx_min) and (row["+DI"] > row["-DI"])

def trend_breakout_long(df: pd.DataFrame, i: int, use_bbw_filter: bool = True, use_macd_filter: bool = True) -> bool:
    if i <= 2:
        return False
    row   = df.iloc[i]
    prev  = df.iloc[i-1]
    prev2 = df.iloc[i-2]
    don_prev = prev["DON_up"]
    if pd.isna(don_prev):
        return False
    # 1) 돌파 버퍼 강화 (휩소 컷)
    atr_buf   = 0.12 * row["ATR"]
    cond_break = (row["close"] > don_prev + atr_buf) and (row["high"] > don_prev)
    # 2) EMA 위 & 우상향
    cond_ema  = (row["close"] >= row["EMA20"]) and (row["EMA20"] >= prev["EMA20"])
    # 3) DI/ADX 품질 (2-바 확인): +DI 상승, ADX 상승(또는 >=22), -DI는 하락/정체
    cond_di   = (row["+DI"] > prev["+DI"]) and (prev["+DI"] >= prev2["+DI"])
    cond_mdi  = (row["-DI"] <= prev["-DI"])
    cond_adx  = (row["ADX"] > prev["ADX"] > prev2["ADX"]) or (row["ADX"] >= 22)
    # 4) 옵션 필터
    cond_macd = (row["MACD"] > row["MACDsig"]) if use_macd_filter else True
    cond_bw   = True if not use_bbw_filter else not (row["BBBW"] < row["BBW_p10"])
    return bool(cond_break and cond_ema and cond_di and cond_mdi and cond_adx and cond_macd and cond_bw)

def range_reversion_long(df: pd.DataFrame, i: int, rsi_under: int) -> bool:
    if i <= 0:
        return False
    row = df.iloc[i]
    prev_cci = df["CCI20"].iloc[i-1]
    cond_rsi = row["RSI"] <= rsi_under
    cond_bb  = (row["low"] <= row["BBlow"]) and (row["close"] >= row["BBlow"])
    cond_cci = (prev_cci <= -100) and (row["CCI20"] > -100)
    return bool(cond_rsi and cond_bb and cond_cci)
