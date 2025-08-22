from dataclasses import dataclass
@dataclass
class Position:
    qty: float = 0.0
    avg_price: float = 0.0
    stop: float = float("nan")
    risk_R: float = 0.0
    highest: float = float("-inf")
    entry_idx: int | None = None
    be_done: bool = False
    tp2_done: bool = False
    tp3_done: bool = False
    pending_add_deadline: int | None = None
    pending_add_qty: float = 0.0
    cooldown_until: int = -10**9
