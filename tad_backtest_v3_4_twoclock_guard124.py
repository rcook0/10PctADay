#!/usr/bin/env python3
"""
tad_backtest_v3_4_twoclock_guard124.py

Two-clock TAD backtester with:
- Guard 1: Band slope gate (exec) [optional]
- Guard 2: Volatility expansion gate (exec) [optional]
- Guard 4: Time-in-basket stop (signal bars) [optional]

Guard 4 logic (default action: halt layering):
- When a basket has been open for more than T signal bars, we stop adding new layers.
- Optional action "force_exit": close at current price when time limit reached.
  (This is harsher and usually more realistic for "human gives up" cases.)

All guards affect NEW entries only (G1/G2) or open basket management (G4).
"""
from __future__ import annotations
import argparse
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional
import numpy as np
import pandas as pd

def load_mt_tsv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\\t", engine="python")
    df.columns = [c.strip().strip("<>").lower() for c in df.columns]
    dt = pd.to_datetime(df["date"].astype(str) + " " + df["time"].astype(str), errors="coerce")
    df.insert(0, "datetime", dt)
    df = df.set_index("datetime").sort_index()
    for c in ("open","high","low","close"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df[["open","high","low","close"]].dropna()

def rma(x: np.ndarray, length: int) -> np.ndarray:
    alpha = 1.0 / float(length)
    out = np.empty_like(x, dtype=float)
    out[:] = np.nan
    prev = np.nan
    for i, v in enumerate(x):
        if np.isnan(v):
            out[i] = np.nan
            continue
        if np.isnan(prev):
            prev = v
        else:
            prev = prev + alpha * (v - prev)
        out[i] = prev
    return out

def rsi_wilder(src: np.ndarray, length: int) -> np.ndarray:
    chg = np.diff(src, prepend=np.nan)
    up = np.where(chg > 0, chg, 0.0)
    dn = np.where(chg < 0, -chg, 0.0)
    au = rma(up, length)
    ad = rma(dn, length)
    rs = au / (ad + 1e-12)
    return 100.0 - (100.0 / (1.0 + rs))

def sma(x: np.ndarray, n: int) -> np.ndarray:
    return pd.Series(x).rolling(n).mean().to_numpy()

def ema(x: np.ndarray, n: int) -> np.ndarray:
    alpha = 2.0 / (n + 1.0)
    out = np.empty_like(x, dtype=float)
    out[:] = np.nan
    prev = np.nan
    for i, v in enumerate(x):
        if np.isnan(v):
            out[i] = np.nan
            continue
        if np.isnan(prev):
            prev = v
        else:
            prev = prev + alpha * (v - prev)
        out[i] = prev
    return out

def stdev(x: np.ndarray, n: int) -> np.ndarray:
    return pd.Series(x).rolling(n).std(ddof=0).to_numpy()

def resample_ohlc(df: pd.DataFrame, tf: str) -> pd.DataFrame:
    rule = {"M15":"15min","H1":"60min"}[tf]
    o = df["open"].resample(rule).first()
    h = df["high"].resample(rule).max()
    l = df["low"].resample(rule).min()
    c = df["close"].resample(rule).last()
    out = pd.concat([o,h,l,c], axis=1)
    out.columns = ["open","high","low","close"]
    return out.dropna()

@dataclass
class Params:
    signal_tf: str = "M15"
    rsi_len: int = 14
    rsi_ma_len: int = 9
    rsi_ma_type: str = "sma"
    rsi_src: str = "close"

    band_len_native: int = 20
    bb_mult: float = 2.0
    touch_mode: str = "wick_touch"

    # Guard 1
    guard1_enabled: bool = False
    guard1_lookback_exec: int = 60
    guard1_slope_thresh: float = 0.20

    # Guard 2
    guard2_enabled: bool = False
    guard2_vol_short: int = 20
    guard2_vol_long: int = 100
    guard2_ratio_thresh: float = 2.0

    # Guard 4
    guard4_enabled: bool = False
    guard4_max_signal_bars: int = 8  # e.g., 8 x M15 = 2 hours
    guard4_action: str = "halt_layers"  # halt_layers|force_exit

    layer_steps_points: List[float] = field(default_factory=lambda: [1.0, 1.5, 1.5, 1.5, 2.0, 2.5])
    layer_lots: List[float] = field(default_factory=lambda: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    max_layers: int = 6

def minutes(tf: str) -> int:
    return {"M15": 15, "H1": 60}[tf]

def compute_exec_bbands(df_exec: pd.DataFrame, p: Params):
    N = int(p.band_len_native * minutes(p.signal_tf))
    c = df_exec["close"].to_numpy(float)
    mid = sma(c, N)
    sd = stdev(c, N)
    upper = mid + p.bb_mult * sd
    lower = mid - p.bb_mult * sd
    return mid, upper, lower

def compute_signal_events(df_sig: pd.DataFrame, p: Params) -> pd.Series:
    o = df_sig["open"].to_numpy(float)
    h = df_sig["high"].to_numpy(float)
    l = df_sig["low"].to_numpy(float)
    c = df_sig["close"].to_numpy(float)
    src = c if p.rsi_src == "close" else (o+h+l+c)/4.0
    r = rsi_wilder(src, p.rsi_len)
    ma = ema(r, p.rsi_ma_len) if p.rsi_ma_type == "ema" else sma(r, p.rsi_ma_len)
    state = np.where(r > ma, 1, np.where(r < ma, -1, 0))
    prev = np.roll(state, 1); prev[0] = 0
    cross_up = (prev == -1) & (state == 1)
    cross_dn = (prev == 1) & (state == -1)
    ev = np.zeros(len(df_sig), dtype=int)
    ev[cross_up] = 1
    ev[cross_dn] = -1
    return pd.Series(ev, index=df_sig.index, name="signal_event")

def simulate(df_exec: pd.DataFrame, p: Params, symbol: str) -> Dict[str, float]:
    df_sig = resample_ohlc(df_exec, p.signal_tf)
    ev_sig = compute_signal_events(df_sig, p)
    # Map each exec bar to its signal-bar ordinal index (0..)
    sig_ord = pd.Series(np.arange(len(df_sig), dtype=int), index=df_sig.index)
    sig_ord_exec = sig_ord.reindex(df_exec.index, method="ffill").to_numpy(dtype=float)  # float for nan

    mid, upper, lower = compute_exec_bbands(df_exec, p)

    idx = df_exec.index
    h = df_exec["high"].to_numpy(float)
    l = df_exec["low"].to_numpy(float)
    c = df_exec["close"].to_numpy(float)

    ev_ff = ev_sig.reindex(idx, method="ffill").fillna(0).to_numpy(int)

    # Guard 1 slope
    K = int(max(2, p.guard1_lookback_exec))
    R0 = upper - mid
    slope = np.full(len(c), np.nan)
    if len(c) > K:
        dm = mid - np.roll(mid, K)
        slope = np.abs(dm) / (K * (np.abs(R0) + 1e-12))
        slope[:K] = np.nan

    # Guard 2 vol ratio
    vs = int(max(2, p.guard2_vol_short))
    vl = int(max(vs + 1, p.guard2_vol_long))
    vol_ratio = stdev(c, vs) / (stdev(c, vl) + 1e-12)

    max_layers = min(p.max_layers, len(p.layer_lots))
    lot = np.zeros(max_layers)
    ent = np.zeros(max_layers)
    msk = np.zeros(max_layers, dtype=bool)

    armed = 0
    direction = 0
    layers = 0
    last_layer_px = np.nan

    basket_open_sig_ord: Optional[int] = None
    layering_halted = False

    closed_pnl = 0.0
    eq = np.zeros(len(c))
    peak = 0.0
    max_dd = 0.0

    total_signals = 0
    blocked_g1 = blocked_g2 = 0
    g4_halted_baskets = 0
    g4_forced_exits = 0
    trades = 0

    def open_pnl(px):
        if not msk.any(): return 0.0
        return float((((px - ent[msk]) * direction) * lot[msk]).sum())

    def exit_check(i):
        if np.isnan(upper[i]) or np.isnan(lower[i]): return False, "", np.nan
        hi, lo = (c[i], c[i]) if p.touch_mode=="close_cross" else (h[i], l[i])
        if direction==1:
            if hi>=upper[i]: return True,"tp_bb",float(upper[i])
            if lo<=lower[i]: return True,"sl_bb",float(lower[i])
        else:
            if lo<=lower[i]: return True,"tp_bb",float(lower[i])
            if hi>=upper[i]: return True,"sl_bb",float(upper[i])
        return False,"",np.nan

    for i in range(1,len(c)):
        # New signal event arms entry attempt
        if ev_ff[i]!=0 and ev_ff[i]!=ev_ff[i-1]:
            armed = ev_ff[i]; total_signals += 1

        # Attempt open (only if flat)
        if direction==0 and armed!=0:
            g1=g2=False
            if p.guard1_enabled and (not np.isnan(slope[i])) and slope[i] > p.guard1_slope_thresh: g1=True
            if p.guard2_enabled and (not np.isnan(vol_ratio[i])) and vol_ratio[i] > p.guard2_ratio_thresh: g2=True
            if g1 or g2:
                if g1: blocked_g1 += 1
                if g2: blocked_g2 += 1
                armed = 0
            else:
                direction = armed
                armed = 0
                layers = 1
                msk[:] = False
                msk[0] = True
                lot[0] = p.layer_lots[0]
                ent[0] = c[i]
                last_layer_px = c[i]
                layering_halted = False
                # record signal ordinal at open for Guard 4
                so = sig_ord_exec[i]
                basket_open_sig_ord = int(so) if so == so else None

        # Manage open basket
        if direction != 0:
            # Guard 4 check (time in signal bars)
            if p.guard4_enabled and basket_open_sig_ord is not None:
                so = sig_ord_exec[i]
                if so == so:
                    age = int(so) - int(basket_open_sig_ord)
                    if age >= p.guard4_max_signal_bars:
                        if p.guard4_action == "halt_layers":
                            if not layering_halted:
                                layering_halted = True
                                g4_halted_baskets += 1
                        elif p.guard4_action == "force_exit":
                            pnl = open_pnl(c[i])
                            closed_pnl += pnl
                            trades += 1
                            g4_forced_exits += 1
                            # reset basket
                            direction = 0
                            layers = 0
                            msk[:] = False
                            basket_open_sig_ord = None
                            layering_halted = False
                            # equity update
                            eq[i] = closed_pnl
                            peak = max(peak, eq[i])
                            max_dd = max(max_dd, peak - eq[i])
                            continue

            # Layering (unless halted)
            if (not layering_halted) and layers < max_layers:
                step = p.layer_steps_points[min(layers-1, len(p.layer_steps_points)-1)]
                adverse = (((l[i]-last_layer_px) if direction==1 else (h[i]-last_layer_px)) * direction)
                if adverse < -step:
                    j = layers
                    msk[j] = True
                    lot[j] = p.layer_lots[j]
                    ent[j] = c[i]
                    last_layer_px = c[i]
                    layers += 1

            # Normal exits
            ex,reason,px = exit_check(i)
            if ex:
                pnl = open_pnl(px)
                closed_pnl += pnl
                trades += 1
                direction = 0
                layers = 0
                msk[:] = False
                basket_open_sig_ord = None
                layering_halted = False

        eq[i] = closed_pnl + open_pnl(c[i])
        peak = max(peak, eq[i])
        max_dd = max(max_dd, peak - eq[i])

    stats = {
        "symbol": symbol,
        "signals": float(total_signals),
        "blocked_g1": float(blocked_g1),
        "blocked_g2": float(blocked_g2),
        "trades": float(trades),
        "closed_pnl_points": float(closed_pnl),
        "max_dd_points": float(max_dd),
        "g4_halted_baskets": float(g4_halted_baskets),
        "g4_forced_exits": float(g4_forced_exits),
    }
    return stats

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--symbol", default="SYMBOL")
    ap.add_argument("--signal_tf", default="M15", choices=["M15","H1"])
    ap.add_argument("--bb_mult", type=float, default=2.0)
    ap.add_argument("--touch_mode", default="wick_touch", choices=["wick_touch","close_cross"])

    ap.add_argument("--guard1", action="store_true")
    ap.add_argument("--guard1_thresh", type=float, default=0.20)

    ap.add_argument("--guard2", action="store_true")
    ap.add_argument("--guard2_thresh", type=float, default=2.0)
    ap.add_argument("--guard2_short", type=int, default=20)
    ap.add_argument("--guard2_long", type=int, default=100)

    ap.add_argument("--guard4", action="store_true")
    ap.add_argument("--guard4_bars", type=int, default=8)
    ap.add_argument("--guard4_action", type=str, default="halt_layers", choices=["halt_layers","force_exit"])

    args = ap.parse_args()

    df_exec = load_mt_tsv(args.csv)
    p = Params(
        signal_tf=args.signal_tf,
        bb_mult=args.bb_mult,
        touch_mode=args.touch_mode,
        guard1_enabled=bool(args.guard1),
        guard1_slope_thresh=float(args.guard1_thresh),
        guard2_enabled=bool(args.guard2),
        guard2_ratio_thresh=float(args.guard2_thresh),
        guard2_vol_short=int(args.guard2_short),
        guard2_vol_long=int(args.guard2_long),
        guard4_enabled=bool(args.guard4),
        guard4_max_signal_bars=int(args.guard4_bars),
        guard4_action=str(args.guard4_action),
    )
    s = simulate(df_exec, p, args.symbol)
    print(pd.DataFrame([s]).to_string(index=False))

if __name__ == "__main__":
    main()
