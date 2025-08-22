from dataclasses import dataclass
import pandas as pd
import numpy as np
@dataclass
class StrategyParams:
    adx_min: int = 18
    rsi_under: int = 30
    don_len: int = 20
    ema_fast: int = 20
    atr_n: int = 14
    atr_k: float = 1.5
    fee: float = 0.0005
    slip: float = 0.0002
    cooldown_bars: int = 3
    time_cutoff_bars: int = 96
    risk_per_trade: float = 0.005
    max_concurrent: int = 4
    max_exposure_per_asset: float = 0.25
    min_atr_pct: float = 0.01
    max_atr_pct: float = 0.12
def safe_pct_change(s: pd.Series) -> pd.Series:
    return s.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0)
