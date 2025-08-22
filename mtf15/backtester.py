from __future__ import annotations
import pandas as pd, numpy as np
from typing import Dict, List, Tuple
from .utils import StrategyParams
from .signals import compute_indicators, is_trend_mode, trend_breakout_long, range_reversion_long
from .risk import Position

class Backtester:
    def __init__(self, data: Dict[str, pd.DataFrame], params: StrategyParams,
                 use_bbw_filter: bool = True, macd_filter_on: bool = True):
        self.params = params
        self.use_bbw_filter = use_bbw_filter
        self.macd_filter_on = macd_filter_on
        self.data = {a: compute_indicators(df.copy(), params) for a, df in data.items()}
        self.assets = list(self.data.keys())
        self.positions: Dict[str, Position] = {a: Position() for a in self.assets}
        self.cash = 10_000_000.0
        self.equity_series: List[float] = []
        # 공통 타임인덱스 가정(동일 길이)
        self.index = self.data[self.assets[0]].index
        self._i = 0

    def exposure_of(self, a: str, price: float) -> float:
        nav = self.nav_at_price()
        pos_val = self.positions[a].qty * price
        return (pos_val / nav) if nav > 0 else 0.0

    def open_count(self) -> int:
        return sum(1 for p in self.positions.values() if p.qty > 0)

    def nav_at_price(self) -> float:
        pos_val = 0.0
        for a, df in self.data.items():
            if self.positions[a].qty > 0:
                price = df["close"].iloc[self._i]
                pos_val += self.positions[a].qty * price
        return self.cash + pos_val

    def run(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        trades: List[tuple] = []

        for i in range(len(self.index)):
            self._i = i
            t = self.index[i]
            nav = self.nav_at_price()
            self.equity_series.append(nav)

            # --- Manage existing positions ---
            for a, df in self.data.items():
                p = self.positions[a]
                if p.qty <= 0:
                    continue
                row = df.iloc[i]
                price = row["close"]
                R = p.risk_R
                p.highest = max(p.highest, price)

                # BE 승격: +1R 도달 시
                if (not p.be_done) and price >= p.avg_price + R:
                    p.stop = max(p.stop, p.avg_price)
                    p.be_done = True

                # +2R 부분청산
                if (not p.tp2_done) and price >= p.avg_price + 2*R:
                    qty = p.qty * 0.30
                    if qty > 0:
                        exec_px = price * (1 - self.params.slip)
                        self.cash += qty * exec_px * (1 - self.params.fee)
                        p.qty -= qty
                        trades.append((t, a, "SELL", qty, exec_px, "+2R"))
                        p.tp2_done = True
                        p.stop = max(p.stop, price - 0.8*R)

                # +3R 부분청산
                if (not p.tp3_done) and price >= p.avg_price + 3*R:
                    qty = p.qty * (4/7)
                    exec_px = price * (1 - self.params.slip)
                    self.cash += qty * exec_px * (1 - self.params.fee)
                    p.qty -= qty
                    trades.append((t, a, "SELL", qty, exec_px, "+3R"))
                    p.tp3_done = True
                    p.stop = max(p.stop, price - 0.8*R)

                # 트레일링( +2R 이후 )
                if p.tp2_done:
                    p.stop = max(p.stop, p.highest - 0.8*R)

                # 시간절단
                if (p.entry_idx is not None) and (i - p.entry_idx >= self.params.time_cutoff_bars):
                    exec_px = price * (1 - self.params.slip)
                    self.cash += p.qty * exec_px * (1 - self.params.fee)
                    trades.append((t, a, "SELL", p.qty, exec_px, "time_cutoff"))
                    self.positions[a] = Position(cooldown_until=i + self.params.cooldown_bars)
                    continue

                # 손절
                if (not np.isnan(p.stop)) and price <= p.stop:
                    exec_px = p.stop * (1 - self.params.slip)
                    self.cash += p.qty * exec_px * (1 - self.params.fee)
                    trades.append((t, a, "SELL", p.qty, exec_px, "stop"))
                    self.positions[a] = Position(cooldown_until=i + self.params.cooldown_bars)
                    continue

                # --- Momentum add: avg+1R 종가 돌파 & ADX 개선 시 잔여 1/2 추가 ---
                if p.qty > 0 and p.pending_add_deadline and i <= p.pending_add_deadline:
                    if (row["close"] >= p.avg_price + p.risk_R) and (row["ADX"] >= 26) and (p.pending_add_qty > 0):
                        qty = p.pending_add_qty
                        exec_px = row["close"] * (1 + self.params.slip)
                        cost = qty * exec_px * (1 + self.params.fee)
                        if cost <= self.cash:
                            old_val = p.qty * p.avg_price
                            new_qty = p.qty + qty
                            new_avg = (old_val + qty * exec_px) / new_qty
                            self.cash -= cost
                            p.qty = new_qty; p.avg_price = new_avg
                            trades.append((t, a, "BUY", qty, exec_px, "momentum_add"))
                        p.pending_add_deadline = None
                        p.pending_add_qty = 0.0

            # --- Entry logic ---
            for a, df in self.data.items():
                row = df.iloc[i]
                p = self.positions[a]

                # 쿨다운/포지션 캡/ATR 밴드
                if p.cooldown_until > i:
                    continue
                if p.qty > 0 and self.exposure_of(a, row["close"]) >= self.params.max_exposure_per_asset:
                    continue
                if self.open_count() >= self.params.max_concurrent and p.qty == 0:
                    continue
                if not (self.params.min_atr_pct <= row["ATR"]/row["close"] <= self.params.max_atr_pct):
                    continue

                mode_trend = is_trend_mode(row, self.params.adx_min)

                # Trend breakout (초기 1/2, 모멘텀 add는 위에서 관리)
                if mode_trend and p.qty == 0:
                    if i > 0 and trend_breakout_long(
                        df, i,
                        use_bbw_filter=self.use_bbw_filter,
                        use_macd_filter=self.macd_filter_on
                    ):
                        R = max(row["ATR"] * self.params.atr_k, 1e-9)
                        risk_cash = self.nav_at_price() * self.params.risk_per_trade
                        qty_full = risk_cash / R
                        qty = qty_full * 0.5
                        if qty > 0:
                            exec_px = row["close"] * (1 + self.params.slip)
                            cost = qty * exec_px * (1 + self.params.fee)
                            if cost <= self.cash:
                                self.cash -= cost
                                p.qty = qty; p.avg_price = exec_px; p.risk_R = R
                                p.stop = exec_px - R; p.highest = exec_px; p.entry_idx = i
                                p.pending_add_deadline = i + 10
                                p.pending_add_qty = qty_full * 0.5
                                trades.append((t, a, "BUY", qty, exec_px, "trend50"))

                # Range reversion
                if (not mode_trend) and p.qty == 0:
                    if i > 0 and range_reversion_long(df, i, self.params.rsi_under):
                        R = max(row["ATR"] * self.params.atr_k, 1e-9)
                        risk_cash = self.nav_at_price() * self.params.risk_per_trade
                        qty = risk_cash / R
                        if qty > 0:
                            exec_px = row["close"] * (1 + self.params.slip)
                            cost = qty * exec_px * (1 + self.params.fee)
                            if cost <= self.cash:
                                self.cash -= cost
                                p.qty = qty; p.avg_price = exec_px; p.risk_R = R
                                p.stop = exec_px - R; p.highest = exec_px; p.entry_idx = i
                                trades.append((t, a, "BUY", qty, exec_px, "range"))

        # --- 마지막 강제 청산 ---
        for a, df in self.data.items():
            p = self.positions[a]
            if p.qty > 0:
                price = df["close"].iloc[-1]
                exec_px = price * (1 - self.params.slip)
                self.cash += p.qty * exec_px * (1 - self.params.fee)
                trades.append((self.index[-1], a, "SELL", p.qty, exec_px, "eod_close"))
                p.qty = 0.0

        tr = pd.DataFrame(trades, columns=["time","asset","side","qty","price","reason"])
        tr["time"] = pd.to_datetime(tr["time"])
        equity = pd.DataFrame({"equity": self.equity_series}, index=self.index[:len(self.equity_series)])
        return tr, equity
