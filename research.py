"""
BTC/USDT 15min Trading Strategy Research Pipeline
Author: Quant Research
Date: 2026-03-13
Strategies: S1 SMC, S2 ICT, S3 Harmonic, S4 Wyckoff, S5 Combined, S6 Free Research
"""

import matplotlib
matplotlib.use('Agg')

import os
import sys
import time
import warnings
import json
import itertools
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_PATH  = os.path.join(BASE_DIR, 'btc_15min.csv')
CHARTS_DIR = os.path.join(BASE_DIR, 'charts')
os.makedirs(CHARTS_DIR, exist_ok=True)

TRAIN_START = '2018-01-01'
TRAIN_END   = '2020-12-31'
VAL_START   = '2021-01-01'
VAL_END     = '2022-12-31'
TEST_START  = '2023-01-01'
TEST_END    = '2024-12-31'
BLIND_START = '2025-01-01'

BULL_START  = '2020-10-01'; BULL_END  = '2021-11-30'
BEAR_START  = '2022-01-01'; BEAR_END  = '2022-12-31'
RANGE_START = '2019-01-01'; RANGE_END = '2019-12-31'

FEE_RATE        = 0.001
INITIAL_CAPITAL = 100_000
MAX_HOLD_BARS   = 192
RISK_PCT        = 0.02
BARS_PER_YEAR   = 35040

TRAIN_MIN_TRADES = 300
VAL_MIN_TRADES   = 200
TEST_MIN_TRADES  = 200
MONTHLY_MIN      = 8
MONTHLY_MAX      = 200

TARGET_SHARPE   = 1.0
TARGET_ANN_RET  = 0.30
TARGET_MAX_DD   = -0.25
TARGET_WIN_RATE = 0.45


# ============================================================
# DATA DOWNLOAD & LOAD
# ============================================================

def download_btc_15min(save_path=DATA_PATH):
    if os.path.exists(save_path):
        df = pd.read_csv(save_path, index_col=0, parse_dates=True)
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        df.index = pd.to_datetime(df.index)
        print(f"[DATA] Loaded {len(df):,} bars from cache: {df.index[0]} to {df.index[-1]}")
        return df

    print("[DATA] Downloading BTC/USDT 15min from Binance via ccxt...")
    import ccxt
    exchange = ccxt.binance({'enableRateLimit': True})
    since = exchange.parse8601('2018-01-01T00:00:00Z')
    end   = exchange.parse8601('2026-01-01T00:00:00Z')

    all_ohlcv = []
    retries = 0
    while since < end:
        try:
            ohlcv = exchange.fetch_ohlcv('BTC/USDT', '15m', since=since, limit=1000)
            if not ohlcv:
                break
            all_ohlcv.extend(ohlcv)
            since = ohlcv[-1][0] + 1
            if len(all_ohlcv) % 50000 == 0:
                print(f"  Downloaded {len(all_ohlcv):,} bars...")
            time.sleep(0.05)
            retries = 0
        except Exception as e:
            retries += 1
            wait = min(60, 5 * retries)
            print(f"  Error: {e}. Retry {retries} in {wait}s...")
            time.sleep(wait)
            if retries > 10:
                break

    df = pd.DataFrame(all_ohlcv, columns=['timestamp','open','high','low','close','volume'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    df.set_index('timestamp', inplace=True)
    df.sort_index(inplace=True)
    df.drop_duplicates(inplace=True)
    df.to_csv(save_path)
    print(f"[DATA] Saved {len(df):,} bars to {save_path}")
    return df


# ============================================================
# INDICATORS
# ============================================================

def compute_atr(df, period=14):
    h, l, c = df['high'], df['low'], df['close']
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    return tr.ewm(span=period, adjust=False).mean()


def compute_adx(df, period=14):
    h, l, c = df['high'], df['low'], df['close']
    up   = h.diff()
    down = -l.diff()
    plus_dm  = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    atr14    = tr.ewm(span=period, adjust=False).mean()
    plus_di  = 100 * pd.Series(plus_dm,  index=df.index).ewm(span=period, adjust=False).mean() / (atr14 + 1e-9)
    minus_di = 100 * pd.Series(minus_dm, index=df.index).ewm(span=period, adjust=False).mean() / (atr14 + 1e-9)
    dx  = (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-9) * 100
    adx = dx.ewm(span=period, adjust=False).mean()
    return adx, plus_di, minus_di


def compute_rsi(series, period=14):
    delta = series.diff()
    gain  = delta.clip(lower=0).ewm(span=period, adjust=False).mean()
    loss  = (-delta.clip(upper=0)).ewm(span=period, adjust=False).mean()
    rs    = gain / (loss + 1e-9)
    return 100 - 100 / (1 + rs)


def compute_market_state(df, adx_period=14, atr_period=14, atr_ma_period=100):
    adx, plus_di, minus_di = compute_adx(df, adx_period)
    atr    = compute_atr(df, atr_period)
    atr_ma = atr.rolling(atr_ma_period).mean()

    state = pd.Series('ranging', index=df.index)
    state[adx > 25] = 'trending_up'
    state[(adx > 25) & (minus_di > plus_di)] = 'trending_down'
    state[(atr > 1.5 * atr_ma)] = 'high_vol'
    return state, adx, atr


def find_swing_highs_lows(df, lookback=10):
    highs = df['high'].values
    lows  = df['low'].values
    n     = len(df)
    swing_high = np.full(n, np.nan)
    swing_low  = np.full(n, np.nan)
    for i in range(lookback, n - lookback):
        window_h = highs[max(0, i-lookback):i+lookback+1]
        window_l = lows[max(0, i-lookback):i+lookback+1]
        if highs[i] == window_h.max():
            swing_high[i] = highs[i]
        if lows[i] == window_l.min():
            swing_low[i] = lows[i]
    return swing_high, swing_low


# ============================================================
# BACKTEST ENGINE
# ============================================================

def backtest_signals(df, signal_func, params, market_state,
                     initial_capital=INITIAL_CAPITAL, fee_rate=FEE_RATE,
                     max_hold_bars=MAX_HOLD_BARS, risk_pct=RISK_PCT):
    """Vectorized backtest engine with SL/TP/timeout handling."""
    try:
        signals = signal_func(df, params)
    except Exception as e:
        return _empty_metrics()

    sig_by_bar = {}
    for s in signals:
        b = s['bar']
        if 0 <= b < len(df) and b not in sig_by_bar:
            sig_by_bar[b] = s

    capital    = initial_capital
    position   = 0
    entry_price= 0.0
    stop_loss  = 0.0
    take_profit= 0.0
    entry_bar  = 0
    shares     = 0.0
    entry_date = None
    ms_at_entry= 'unknown'

    trades = []
    equity = [capital]

    close_arr = df['close'].values
    high_arr  = df['high'].values
    low_arr   = df['low'].values
    dates     = df.index
    ms_arr    = market_state.values if hasattr(market_state, 'values') else np.array(market_state)
    open_arr  = df['open'].values

    for i in range(1, len(df)):
        # ---- Force close on max hold ----
        if position != 0 and (i - entry_bar) >= max_hold_bars:
            exit_price = close_arr[i]
            if position == 1:
                pnl = shares * (exit_price - entry_price) - fee_rate * shares * (entry_price + exit_price)
            else:
                pnl = shares * (entry_price - exit_price) - fee_rate * shares * (entry_price + exit_price)
            capital += shares * entry_price + pnl
            pnl_base = shares * entry_price
            trades.append({
                'entry_date': entry_date, 'exit_date': dates[i],
                'direction': position, 'entry_price': entry_price,
                'exit_price': exit_price,
                'pnl': pnl,
                'pnl_pct': pnl / (pnl_base + 1e-9),
                'hold_bars': i - entry_bar, 'exit_reason': 'timeout',
                'market_state': ms_at_entry
            })
            position = 0; shares = 0.0

        # ---- Check SL / TP ----
        elif position == 1:
            hit_sl = low_arr[i] <= stop_loss
            hit_tp = high_arr[i] >= take_profit
            if hit_sl or hit_tp:
                exit_price = stop_loss if hit_sl else take_profit
                pnl = shares * (exit_price - entry_price) - fee_rate * shares * (entry_price + exit_price)
                capital += shares * entry_price + pnl
                trades.append({
                    'entry_date': entry_date, 'exit_date': dates[i],
                    'direction': 1, 'entry_price': entry_price,
                    'exit_price': exit_price,
                    'pnl': pnl,
                    'pnl_pct': (exit_price - entry_price) / (entry_price + 1e-9),
                    'hold_bars': i - entry_bar,
                    'exit_reason': 'sl' if hit_sl else 'tp',
                    'market_state': ms_at_entry
                })
                position = 0; shares = 0.0

        elif position == -1:
            hit_sl = high_arr[i] >= stop_loss
            hit_tp = low_arr[i] <= take_profit
            if hit_sl or hit_tp:
                exit_price = stop_loss if hit_sl else take_profit
                pnl = shares * (entry_price - exit_price) - fee_rate * shares * (entry_price + exit_price)
                capital += shares * entry_price + pnl
                trades.append({
                    'entry_date': entry_date, 'exit_date': dates[i],
                    'direction': -1, 'entry_price': entry_price,
                    'exit_price': exit_price,
                    'pnl': pnl,
                    'pnl_pct': (entry_price - exit_price) / (entry_price + 1e-9),
                    'hold_bars': i - entry_bar,
                    'exit_reason': 'sl' if hit_sl else 'tp',
                    'market_state': ms_at_entry
                })
                position = 0; shares = 0.0

        # ---- New entry ----
        if position == 0 and i in sig_by_bar:
            sig = sig_by_bar[i]
            ep  = sig['entry']
            sl  = sig['stop']
            tp  = sig['tp']
            direction = sig['direction']

            stop_dist = abs(ep - sl) / (ep + 1e-9)
            if stop_dist < 0.001 or stop_dist > 0.5:
                equity.append(capital)
                continue

            pos_pct = risk_pct / stop_dist
            pos_pct = min(pos_pct, 0.95)
            cost    = capital * pos_pct
            if cost < 10 or ep <= 0:
                equity.append(capital)
                continue

            shares      = cost / ep
            capital    -= cost
            position    = direction
            entry_price = ep
            stop_loss   = sl
            take_profit = tp
            entry_bar   = i
            entry_date  = dates[i]
            ms_at_entry = ms_arr[i] if i < len(ms_arr) else 'unknown'

        # ---- Equity mark ----
        if position == 1:
            cur_eq = capital + shares * close_arr[i]
        elif position == -1:
            cur_eq = capital + shares * (2 * entry_price - close_arr[i])
        else:
            cur_eq = capital
        equity.append(cur_eq)

    # Force close remaining position
    if position != 0 and len(df) > 0:
        i = len(df) - 1
        exit_price = close_arr[i]
        if position == 1:
            pnl = shares * (exit_price - entry_price) - fee_rate * shares * (entry_price + exit_price)
        else:
            pnl = shares * (entry_price - exit_price) - fee_rate * shares * (entry_price + exit_price)
        capital += shares * entry_price + pnl
        trades.append({
            'entry_date': entry_date, 'exit_date': dates[i],
            'direction': position, 'entry_price': entry_price,
            'exit_price': exit_price,
            'pnl': pnl,
            'pnl_pct': pnl / (shares * entry_price + 1e-9),
            'hold_bars': i - entry_bar, 'exit_reason': 'end',
            'market_state': ms_at_entry
        })

    trades_df = pd.DataFrame(trades) if trades else pd.DataFrame()
    return compute_metrics(trades_df, equity, df.index)


def _empty_metrics():
    return {
        'sharpe': 0, 'ann_return': 0, 'max_drawdown': -1,
        'calmar': 0, 'total_return': 0, 'final_equity': INITIAL_CAPITAL,
        'n_trades': 0, 'win_rate': 0, 'profit_factor': 0,
        'avg_rr': 0, 'avg_hold_hours': 0, 'max_consec_loss': 0,
        'monthly_min': 0, 'monthly_max': 0, 'monthly_avg': 0,
        'equity': [INITIAL_CAPITAL]
    }


def compute_metrics(trades_df, equity, index):
    eq = pd.Series(equity)
    if len(eq) == 0:
        return _empty_metrics()

    returns = eq.pct_change().dropna()
    std = returns.std()
    sharpe = (returns.mean() / (std + 1e-12)) * np.sqrt(BARS_PER_YEAR) if std > 0 else 0

    total_ret = (eq.iloc[-1] - eq.iloc[0]) / (eq.iloc[0] + 1e-9)
    n_years   = len(eq) / BARS_PER_YEAR
    ann_ret   = (1 + total_ret) ** (1 / max(n_years, 0.01)) - 1

    rolling_max = eq.cummax()
    dd = (eq - rolling_max) / (rolling_max + 1e-9)
    max_dd = float(dd.min())

    calmar = ann_ret / (abs(max_dd) + 1e-9)

    result = {
        'sharpe': round(float(sharpe), 4),
        'ann_return': round(float(ann_ret), 4),
        'max_drawdown': round(float(max_dd), 4),
        'calmar': round(float(calmar), 4),
        'total_return': round(float(total_ret), 4),
        'final_equity': round(float(eq.iloc[-1]), 2),
        'n_trades': 0, 'win_rate': 0, 'profit_factor': 0,
        'avg_rr': 0, 'avg_hold_hours': 0, 'max_consec_loss': 0,
        'monthly_min': 0, 'monthly_max': 0, 'monthly_avg': 0,
        'equity': eq.tolist()
    }

    if trades_df is not None and len(trades_df) > 0:
        trades_df = trades_df.copy()
        trades_df['exit_date'] = pd.to_datetime(trades_df['exit_date'])
        wins   = trades_df[trades_df['pnl'] > 0]
        losses = trades_df[trades_df['pnl'] <= 0]
        n = len(trades_df)

        result['n_trades']    = n
        result['win_rate']    = round(len(wins) / n, 4)
        pf_num = float(wins['pnl'].sum())
        pf_den = abs(float(losses['pnl'].sum())) + 1e-9
        result['profit_factor'] = round(pf_num / pf_den, 4)

        avg_win  = wins['pnl_pct'].mean()  if len(wins)   > 0 else 0
        avg_loss = losses['pnl_pct'].mean() if len(losses) > 0 else -1e-9
        result['avg_rr'] = round(avg_win / (abs(avg_loss) + 1e-9), 4)
        result['avg_hold_hours'] = round(float(trades_df['hold_bars'].mean()) * 0.25, 2)

        pnl_pos = (trades_df['pnl'] > 0).astype(int).tolist()
        max_cl = 0; cur_cl = 0
        for p in pnl_pos:
            if p == 0:
                cur_cl += 1; max_cl = max(max_cl, cur_cl)
            else:
                cur_cl = 0
        result['max_consec_loss'] = max_cl

        trades_df['month'] = trades_df['exit_date'].dt.to_period('M')
        monthly = trades_df.groupby('month').size()
        result['monthly_min'] = int(monthly.min()) if len(monthly) > 0 else 0
        result['monthly_max'] = int(monthly.max()) if len(monthly) > 0 else 0
        result['monthly_avg'] = round(float(monthly.mean()), 1) if len(monthly) > 0 else 0
        result['trades_df']   = trades_df

    return result


def check_hard_thresholds(metrics, split):
    n = metrics.get('n_trades', 0)
    if split == 'train' and n < TRAIN_MIN_TRADES:
        return False, f"trades {n} < {TRAIN_MIN_TRADES}"
    if split == 'val' and n < VAL_MIN_TRADES:
        return False, f"trades {n} < {VAL_MIN_TRADES}"
    if split == 'test' and n < TEST_MIN_TRADES:
        return False, f"trades {n} < {TEST_MIN_TRADES}"
    if n > 0 and metrics.get('monthly_min', 0) < MONTHLY_MIN:
        return False, f"monthly_min {metrics['monthly_min']} < {MONTHLY_MIN}"
    if metrics.get('monthly_max', 0) > MONTHLY_MAX:
        return False, f"monthly_max {metrics['monthly_max']} > {MONTHLY_MAX}"
    return True, "OK"


# ============================================================
# STRATEGY 1: SMC Structure Trading
# ============================================================

def smc_signals(df, params):
    lookback    = params.get('lookback', 15)
    ob_hold     = params.get('ob_hold', 30)
    atr_mult_sl = params.get('atr_mult_sl', 1.5)
    rr_ratio    = params.get('rr_ratio', 2.0)

    close    = df['close'].values
    high     = df['high'].values
    low      = df['low'].values
    open_arr = df['open'].values
    n        = len(df)
    atr      = compute_atr(df).values

    swing_h, swing_l = find_swing_highs_lows(df, lookback)

    signals  = []
    bull_obs = []  # (ob_bar, ob_hi, ob_lo, bos_bar)
    bear_obs = []

    last_sh = np.nan
    last_sl = np.nan

    for i in range(lookback * 2, n - 1):
        # Update swing tracking and detect BOS
        if not np.isnan(swing_h[i]):
            if not np.isnan(last_sh) and high[i] > last_sh:
                # Bullish BOS: find last bearish candle before i as OB
                for j in range(i - 1, max(0, i - lookback), -1):
                    if close[j] < open_arr[j]:
                        bull_obs.append((j, high[j], low[j], i))
                        break
            last_sh = swing_h[i]

        if not np.isnan(swing_l[i]):
            if not np.isnan(last_sl) and low[i] < last_sl:
                # Bearish BOS
                for j in range(i - 1, max(0, i - lookback), -1):
                    if close[j] > open_arr[j]:
                        bear_obs.append((j, high[j], low[j], i))
                        break
            last_sl = swing_l[i]

        cur = close[i]

        # Long at bullish OB
        expired_bull = []
        for ob in bull_obs:
            ob_bar, ob_hi, ob_lo, bos_bar = ob
            if i - ob_bar > ob_hold:
                expired_bull.append(ob)
                continue
            if ob_lo <= cur <= ob_hi:
                sl   = ob_lo - atr_mult_sl * atr[i]
                risk = cur - sl
                if risk > 0:
                    tp = cur + rr_ratio * risk
                    signals.append({'bar': i+1, 'direction': 1,
                                    'entry': cur, 'stop': sl, 'tp': tp})
                expired_bull.append(ob)
        for ob in expired_bull:
            if ob in bull_obs:
                bull_obs.remove(ob)

        # Short at bearish OB
        expired_bear = []
        for ob in bear_obs:
            ob_bar, ob_hi, ob_lo, bos_bar = ob
            if i - ob_bar > ob_hold:
                expired_bear.append(ob)
                continue
            if ob_lo <= cur <= ob_hi:
                sl   = ob_hi + atr_mult_sl * atr[i]
                risk = sl - cur
                if risk > 0:
                    tp = cur - rr_ratio * risk
                    signals.append({'bar': i+1, 'direction': -1,
                                    'entry': cur, 'stop': sl, 'tp': tp})
                expired_bear.append(ob)
        for ob in expired_bear:
            if ob in bear_obs:
                bear_obs.remove(ob)

    signals.sort(key=lambda x: x['bar'])
    seen = set(); deduped = []
    for s in signals:
        if s['bar'] not in seen:
            deduped.append(s); seen.add(s['bar'])
    return deduped


# ============================================================
# STRATEGY 2: ICT Concepts
# ============================================================

def ict_signals(df, params):
    fvg_lookback = params.get('fvg_lookback', 50)
    liq_lookback = params.get('liq_lookback', 20)
    atr_mult_sl  = params.get('atr_mult_sl', 1.0)
    rr_ratio     = params.get('rr_ratio', 2.0)
    use_killzone = params.get('use_killzone', True)

    close = df['close'].values
    high  = df['high'].values
    low   = df['low'].values
    n     = len(df)
    atr   = compute_atr(df).values

    hours_utc  = df.index.hour
    in_killzone = ((hours_utc >= 7) & (hours_utc < 9)) | ((hours_utc >= 13) & (hours_utc < 15))

    signals = []

    # --- FVG entries ---
    # Collect all FVGs first
    bull_fvgs = []
    bear_fvgs = []
    for i in range(2, n):
        if high[i-2] < low[i]:
            bull_fvgs.append((i, high[i-2], low[i]))
        if low[i-2] > high[i]:
            bear_fvgs.append((i, high[i], low[i-2]))

    for fvg_bar, gap_lo, gap_hi in bull_fvgs:
        for i in range(fvg_bar + 1, min(fvg_bar + fvg_lookback + 1, n - 1)):
            if use_killzone and not in_killzone[i]:
                continue
            if low[i] <= gap_hi and close[i] >= gap_lo:
                sl   = gap_lo - atr_mult_sl * atr[i]
                risk = close[i] - sl
                if risk > 0:
                    signals.append({'bar': i+1, 'direction': 1,
                                    'entry': close[i], 'stop': sl,
                                    'tp': close[i] + rr_ratio * risk})
                break

    for fvg_bar, gap_lo, gap_hi in bear_fvgs:
        for i in range(fvg_bar + 1, min(fvg_bar + fvg_lookback + 1, n - 1)):
            if use_killzone and not in_killzone[i]:
                continue
            if high[i] >= gap_lo and close[i] <= gap_hi:
                sl   = gap_hi + atr_mult_sl * atr[i]
                risk = sl - close[i]
                if risk > 0:
                    signals.append({'bar': i+1, 'direction': -1,
                                    'entry': close[i], 'stop': sl,
                                    'tp': close[i] - rr_ratio * risk})
                break

    # --- Liquidity sweep entries ---
    swing_h, swing_l = find_swing_highs_lows(df, liq_lookback)
    recent_highs = []
    recent_lows  = []

    for i in range(liq_lookback, n - 1):
        if not np.isnan(swing_h[i]):
            recent_highs.append((i, swing_h[i]))
            if len(recent_highs) > 5:
                recent_highs.pop(0)
        if not np.isnan(swing_l[i]):
            recent_lows.append((i, swing_l[i]))
            if len(recent_lows) > 5:
                recent_lows.pop(0)

        if use_killzone and not in_killzone[i]:
            continue

        for sh_bar, sh_val in recent_highs:
            if i - sh_bar < 3:
                continue
            if high[i] > sh_val and close[i] < sh_val:
                sl   = high[i] + atr_mult_sl * atr[i]
                risk = sl - close[i]
                if risk > 0:
                    signals.append({'bar': i+1, 'direction': -1,
                                    'entry': close[i], 'stop': sl,
                                    'tp': close[i] - rr_ratio * risk})
                break

        for sl_bar, sl_val in recent_lows:
            if i - sl_bar < 3:
                continue
            if low[i] < sl_val and close[i] > sl_val:
                sl_price = low[i] - atr_mult_sl * atr[i]
                risk     = close[i] - sl_price
                if risk > 0:
                    signals.append({'bar': i+1, 'direction': 1,
                                    'entry': close[i], 'stop': sl_price,
                                    'tp': close[i] + rr_ratio * risk})
                break

    signals.sort(key=lambda x: x['bar'])
    seen = set(); deduped = []
    for s in signals:
        if s['bar'] not in seen:
            deduped.append(s); seen.add(s['bar'])
    return deduped


# ============================================================
# STRATEGY 3: Harmonic Patterns
# ============================================================

def _check_ratio(val, target, tol=0.08):
    return abs(val - target) / (target + 1e-9) <= tol


def _check_harmonic(XA, AB, BC, CD, pattern):
    if abs(XA) < 1e-9 or abs(AB) < 1e-9 or abs(BC) < 1e-9:
        return False
    ab_xa = abs(AB) / abs(XA)
    bc_ab = abs(BC) / abs(AB)
    cd_bc = abs(CD) / abs(BC)
    xd    = abs(AB + BC + CD)
    xd_xa = xd / abs(XA)

    if pattern == 'gartley':
        return (_check_ratio(ab_xa, 0.618) and
                0.30 <= bc_ab <= 0.97 and
                1.19 <= cd_bc <= 1.70 and
                _check_ratio(xd_xa, 0.786))
    elif pattern == 'bat':
        return (0.30 <= ab_xa <= 0.58 and
                0.30 <= bc_ab <= 0.97 and
                1.54 <= cd_bc <= 2.70 and
                _check_ratio(xd_xa, 0.886))
    elif pattern == 'butterfly':
        return (_check_ratio(ab_xa, 0.786) and
                0.30 <= bc_ab <= 0.97 and
                1.54 <= cd_bc <= 2.70 and
                _check_ratio(xd_xa, 1.27))
    elif pattern == 'crab':
        return (0.30 <= ab_xa <= 0.70 and
                0.30 <= bc_ab <= 0.97 and
                2.54 <= cd_bc <= 3.70 and
                _check_ratio(xd_xa, 1.618))
    return False


def harmonic_signals(df, params):
    swing_lookback = params.get('swing_lookback', 10)
    atr_mult_sl    = params.get('atr_mult_sl', 1.0)
    rr_ratio       = params.get('rr_ratio', 2.0)
    scan_window    = params.get('scan_window', 200)

    close = df['close'].values
    high  = df['high'].values
    low   = df['low'].values
    n     = len(df)
    atr   = compute_atr(df).values

    swing_h, swing_l = find_swing_highs_lows(df, swing_lookback)

    swings = []
    for i in range(n):
        if not np.isnan(swing_h[i]):
            swings.append((i, swing_h[i], 'H'))
        if not np.isnan(swing_l[i]):
            swings.append((i, swing_l[i], 'L'))
    swings.sort(key=lambda x: x[0])

    signals  = []
    patterns = ['gartley', 'bat', 'butterfly', 'crab']

    for idx in range(4, len(swings)):
        X, A, B, C, D = swings[idx-4], swings[idx-3], swings[idx-2], swings[idx-1], swings[idx]

        types = [s[2] for s in [X, A, B, C, D]]
        # Must alternate H/L
        alternates = all(types[j] != types[j+1] for j in range(4))
        if not alternates:
            continue

        if D[0] - X[0] > scan_window:
            continue

        xp, ap, bp, cp, dp = X[1], A[1], B[1], C[1], D[1]
        XA = ap - xp
        AB = bp - ap
        BC = cp - bp
        CD = dp - cp

        d_bar = D[0]
        if d_bar >= n - 1:
            continue

        entry = close[d_bar]

        for pat in patterns:
            if _check_harmonic(XA, AB, BC, CD, pat):
                if XA < 0:  # bearish move from X→A means bullish reversal at D
                    direction = 1
                    sl   = dp - atr_mult_sl * atr[d_bar]
                    risk = entry - sl
                else:
                    direction = -1
                    sl   = dp + atr_mult_sl * atr[d_bar]
                    risk = sl - entry

                if risk > 0:
                    tp = entry + direction * rr_ratio * risk
                    signals.append({'bar': d_bar + 1, 'direction': direction,
                                    'entry': entry, 'stop': sl, 'tp': tp,
                                    'pattern': pat})
                break

    signals.sort(key=lambda x: x['bar'])
    seen = set(); deduped = []
    for s in signals:
        if s['bar'] not in seen:
            deduped.append(s); seen.add(s['bar'])
    return deduped


# ============================================================
# STRATEGY 4: Wyckoff Method
# ============================================================

def wyckoff_signals(df, params):
    range_period  = params.get('range_period', 60)
    adx_threshold = params.get('adx_threshold', 20)
    vol_mult      = params.get('vol_mult', 1.5)
    atr_mult_sl   = params.get('atr_mult_sl', 1.0)
    rr_ratio      = params.get('rr_ratio', 2.0)

    close  = df['close'].values
    high   = df['high'].values
    low    = df['low'].values
    volume = df['volume'].values
    n      = len(df)

    adx, plus_di, minus_di = compute_adx(df)
    adx_arr = adx.values
    atr     = compute_atr(df).values
    vol_ma  = pd.Series(volume).rolling(20).mean().values

    signals = []

    for i in range(range_period + 20, n - 1):
        if adx_arr[i] > adx_threshold:
            continue

        rng_hi = float(np.max(high[i - range_period:i]))
        rng_lo = float(np.min(low[i - range_period:i]))
        vol_ok = (vol_ma[i] > 0) and (volume[i] > vol_mult * vol_ma[i])

        # Spring: dip below range_low then recover
        if low[i-1] < rng_lo and close[i] > rng_lo and vol_ok:
            sl   = low[i-1] - atr_mult_sl * atr[i]
            risk = close[i] - sl
            if risk > 0:
                signals.append({'bar': i+1, 'direction': 1,
                                 'entry': close[i], 'stop': sl,
                                 'tp': close[i] + rr_ratio * risk})

        # Upthrust: spike above range_high then fail
        elif high[i-1] > rng_hi and close[i] < rng_hi and vol_ok:
            sl   = high[i-1] + atr_mult_sl * atr[i]
            risk = sl - close[i]
            if risk > 0:
                signals.append({'bar': i+1, 'direction': -1,
                                 'entry': close[i], 'stop': sl,
                                 'tp': close[i] - rr_ratio * risk})

    seen = set(); deduped = []
    for s in signals:
        if s['bar'] not in seen:
            deduped.append(s); seen.add(s['bar'])
    return deduped


# ============================================================
# STRATEGY 5: Combined SMC + ICT FVG + RSI
# ============================================================

def combined_signals(df, params):
    lookback    = params.get('lookback', 15)
    fvg_window  = params.get('fvg_window', 30)
    rsi_period  = params.get('rsi_period', 14)
    rsi_ob      = params.get('rsi_ob', 70)
    rsi_os      = params.get('rsi_os', 30)
    atr_mult_sl = params.get('atr_mult_sl', 1.5)
    rr_ratio    = params.get('rr_ratio', 2.0)

    close = df['close'].values
    high  = df['high'].values
    low   = df['low'].values
    n     = len(df)

    atr = compute_atr(df).values
    rsi = compute_rsi(df['close'], rsi_period).values

    swing_h, swing_l = find_swing_highs_lows(df, lookback)
    last_sh = np.nan; last_sl_val = np.nan
    bos_bull = np.zeros(n, dtype=bool)
    bos_bear = np.zeros(n, dtype=bool)

    for i in range(lookback, n):
        if not np.isnan(swing_h[i]):
            last_sh = swing_h[i]
        if not np.isnan(swing_l[i]):
            last_sl_val = swing_l[i]
        if not np.isnan(last_sh) and close[i] > last_sh:
            bos_bull[i] = True
        if not np.isnan(last_sl_val) and close[i] < last_sl_val:
            bos_bear[i] = True

    # FVG active windows
    bull_fvg_active = np.zeros(n, dtype=bool)
    bear_fvg_active = np.zeros(n, dtype=bool)
    for i in range(2, n):
        if high[i-2] < low[i]:
            end = min(i + fvg_window, n)
            bull_fvg_active[i:end] = True
        if low[i-2] > high[i]:
            end = min(i + fvg_window, n)
            bear_fvg_active[i:end] = True

    signals = []
    for i in range(lookback + 3, n - 1):
        if bos_bull[i] and bull_fvg_active[i] and rsi[i] < rsi_ob:
            sl   = close[i] - atr_mult_sl * atr[i]
            risk = close[i] - sl
            if risk > 0:
                signals.append({'bar': i+1, 'direction': 1,
                                 'entry': close[i], 'stop': sl,
                                 'tp': close[i] + rr_ratio * risk})
        elif bos_bear[i] and bear_fvg_active[i] and rsi[i] > rsi_os:
            sl   = close[i] + atr_mult_sl * atr[i]
            risk = sl - close[i]
            if risk > 0:
                signals.append({'bar': i+1, 'direction': -1,
                                 'entry': close[i], 'stop': sl,
                                 'tp': close[i] - rr_ratio * risk})

    seen = set(); deduped = []
    for s in signals:
        if s['bar'] not in seen:
            deduped.append(s); seen.add(s['bar'])
    return deduped


# ============================================================
# STRATEGY 6: EMA Trend + BB + RSI (Free Research)
# ============================================================

def free_research_signals(df, params):
    """
    Market logic: Use EMA trend direction + ADX for trend/ranging regime.
    In trending market: enter pullbacks to BB midline (trend continuation).
    In ranging market: enter at BB extremes with RSI extreme confirmation.
    Both long and short. Convertible to Pine Script v5.
    """
    ema_fast    = params.get('ema_fast', 20)
    ema_slow    = params.get('ema_slow', 50)
    bb_period   = params.get('bb_period', 20)
    bb_std      = params.get('bb_std', 2.0)
    rsi_period  = params.get('rsi_period', 14)
    rsi_ob      = params.get('rsi_ob', 65)
    rsi_os      = params.get('rsi_os', 35)
    atr_mult_sl = params.get('atr_mult_sl', 1.5)
    rr_ratio    = params.get('rr_ratio', 2.0)

    close = df['close'].values
    n     = len(df)

    ema_f      = df['close'].ewm(span=ema_fast, adjust=False).mean().values
    ema_s      = df['close'].ewm(span=ema_slow, adjust=False).mean().values
    bb_mid     = df['close'].rolling(bb_period).mean().values
    bb_std_arr = df['close'].rolling(bb_period).std().values
    bb_upper   = bb_mid + bb_std * bb_std_arr
    bb_lower   = bb_mid - bb_std * bb_std_arr
    rsi        = compute_rsi(df['close'], rsi_period).values
    atr        = compute_atr(df).values
    adx, _, _  = compute_adx(df)
    adx_arr    = adx.values

    warmup = max(ema_slow, bb_period, rsi_period) + 2
    signals = []

    for i in range(warmup, n - 1):
        if np.isnan(bb_mid[i]) or np.isnan(ema_f[i]) or np.isnan(rsi[i]):
            continue

        in_uptrend   = ema_f[i] > ema_s[i]
        in_downtrend = ema_f[i] < ema_s[i]
        is_trending  = adx_arr[i] > 22

        if in_uptrend and is_trending:
            # Pullback to BB midline in uptrend
            if close[i] <= bb_mid[i] and 40 < rsi[i] < rsi_ob:
                sl   = close[i] - atr_mult_sl * atr[i]
                risk = close[i] - sl
                if risk > 0:
                    signals.append({'bar': i+1, 'direction': 1,
                                    'entry': close[i], 'stop': sl,
                                    'tp': close[i] + rr_ratio * risk})

        elif in_downtrend and is_trending:
            if close[i] >= bb_mid[i] and rsi_os < rsi[i] < 60:
                sl   = close[i] + atr_mult_sl * atr[i]
                risk = sl - close[i]
                if risk > 0:
                    signals.append({'bar': i+1, 'direction': -1,
                                    'entry': close[i], 'stop': sl,
                                    'tp': close[i] - rr_ratio * risk})

        elif not is_trending:
            # Ranging: mean reversion at BB extremes
            if close[i] <= bb_lower[i] and rsi[i] < rsi_os:
                sl   = close[i] - atr_mult_sl * atr[i]
                risk = close[i] - sl
                if risk > 0:
                    signals.append({'bar': i+1, 'direction': 1,
                                    'entry': close[i], 'stop': sl,
                                    'tp': close[i] + rr_ratio * risk})

            elif close[i] >= bb_upper[i] and rsi[i] > rsi_ob:
                sl   = close[i] + atr_mult_sl * atr[i]
                risk = sl - close[i]
                if risk > 0:
                    signals.append({'bar': i+1, 'direction': -1,
                                    'entry': close[i], 'stop': sl,
                                    'tp': close[i] - rr_ratio * risk})

    seen = set(); deduped = []
    for s in signals:
        if s['bar'] not in seen:
            deduped.append(s); seen.add(s['bar'])
    return deduped


# ============================================================
# PARAMETER GRIDS
# ============================================================

STRATEGY_PARAMS = {
    'S1_SMC': {
        'func': smc_signals,
        'grid': {
            'lookback':    [10, 15, 20],
            'ob_hold':     [20, 30, 40],
            'atr_mult_sl': [1.0, 1.5, 2.0],
            'rr_ratio':    [1.5, 2.0, 2.5],
        }
    },
    'S2_ICT': {
        'func': ict_signals,
        'grid': {
            'fvg_lookback': [30, 50, 80],
            'liq_lookback': [15, 20, 30],
            'atr_mult_sl':  [0.8, 1.0, 1.5],
            'rr_ratio':     [1.5, 2.0, 2.5],
            'use_killzone': [True, False],
        }
    },
    'S3_Harmonic': {
        'func': harmonic_signals,
        'grid': {
            'swing_lookback': [8, 10, 15],
            'atr_mult_sl':    [0.8, 1.0, 1.5],
            'rr_ratio':       [1.5, 2.0, 2.5],
            'scan_window':    [150, 200, 300],
        }
    },
    'S4_Wyckoff': {
        'func': wyckoff_signals,
        'grid': {
            'range_period':  [40, 60, 80],
            'adx_threshold': [18, 20, 25],
            'vol_mult':      [1.2, 1.5, 2.0],
            'atr_mult_sl':   [0.8, 1.0, 1.5],
            'rr_ratio':      [1.5, 2.0, 2.5],
        }
    },
    'S5_Combined': {
        'func': combined_signals,
        'grid': {
            'lookback':    [10, 15, 20],
            'fvg_window':  [20, 30, 50],
            'rsi_period':  [10, 14],
            'rsi_ob':      [65, 70],
            'rsi_os':      [30, 35],
            'atr_mult_sl': [1.0, 1.5, 2.0],
            'rr_ratio':    [1.5, 2.0, 2.5],
        }
    },
    'S6_Free': {
        'func': free_research_signals,
        'grid': {
            'ema_fast':    [15, 20, 25],
            'ema_slow':    [40, 50, 60],
            'bb_period':   [15, 20, 25],
            'bb_std':      [1.8, 2.0, 2.2],
            'rsi_period':  [10, 14],
            'rsi_ob':      [60, 65, 70],
            'rsi_os':      [30, 35, 40],
            'atr_mult_sl': [1.0, 1.5, 2.0],
            'rr_ratio':    [1.5, 2.0, 2.5],
        }
    }
}


def run_parameter_scan(strategy_name, df_train, df_val, ms_train, ms_val, n_combos=120):
    config = STRATEGY_PARAMS[strategy_name]
    func   = config['func']
    grid   = config['grid']

    keys   = list(grid.keys())
    values = list(grid.values())
    all_combos = list(itertools.product(*values))

    if len(all_combos) > n_combos:
        np.random.seed(42)
        idxs   = np.random.choice(len(all_combos), n_combos, replace=False)
        combos = [all_combos[i] for i in sorted(idxs)]
    else:
        combos = all_combos

    print(f"\n[{strategy_name}] Scanning {len(combos)} combos (of {len(all_combos)} possible)...")

    results = []
    for ci, combo in enumerate(combos):
        params = dict(zip(keys, combo))
        try:
            m_tr = backtest_signals(df_train, func, params, ms_train)
            m_vl = backtest_signals(df_val,   func, params, ms_val)
        except Exception:
            continue

        ok_t, msg_t = check_hard_thresholds(m_tr, 'train')
        ok_v, msg_v = check_hard_thresholds(m_vl, 'val')
        cs = m_vl['sharpe'] * 0.6 + m_tr['sharpe'] * 0.4

        results.append({
            'params': params, 'train': m_tr, 'val': m_vl,
            'combined_score': cs,
            'passes_thresholds': ok_t and ok_v,
            'fail_reason': msg_t if not ok_t else (msg_v if not ok_v else 'OK')
        })
        if (ci + 1) % 30 == 0:
            passing = sum(1 for r in results if r['passes_thresholds'])
            print(f"  {ci+1}/{len(combos)} done | Passing: {passing}")

    passing    = sorted([r for r in results if r['passes_thresholds']],
                        key=lambda x: x['combined_score'], reverse=True)
    all_sorted = sorted(results, key=lambda x: x['combined_score'], reverse=True)

    print(f"  Passing: {len(passing)}/{len(results)}")
    if passing:
        b = passing[0]
        print(f"  Best score={b['combined_score']:.4f} | "
              f"Train: Sh={b['train']['sharpe']:.3f} n={b['train']['n_trades']} | "
              f"Val:   Sh={b['val']['sharpe']:.3f} n={b['val']['n_trades']}")
    return passing, all_sorted


# ============================================================
# CHARTS
# ============================================================

def plot_equity_curve(train_eq, val_eq, test_eq, strategy_name):
    fig, ax = plt.subplots(figsize=(14, 6))
    offset = 0
    if train_eq:
        ax.plot(range(len(train_eq)), train_eq, color='steelblue', lw=1, label='Train 2018-2020')
        offset = len(train_eq)
    if val_eq:
        ax.plot(range(offset, offset + len(val_eq)), val_eq, color='seagreen', lw=1, label='Val 2021-2022')
        offset += len(val_eq)
    if test_eq:
        ax.plot(range(offset, offset + len(test_eq)), test_eq, color='firebrick', lw=1, label='Test 2023-2024')

    ax.set_title(f'{strategy_name} — Equity Curve', fontsize=13, fontweight='bold')
    ax.set_xlabel('Bar')
    ax.set_ylabel('Portfolio Value ($)')
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'${x:,.0f}'))
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    p = os.path.join(CHARTS_DIR, 'equity_curve.png')
    plt.savefig(p, dpi=150, bbox_inches='tight'); plt.close()
    print(f"[CHART] {p}")


def plot_monthly_trades(t_trades, v_trades, te_trades, strategy_name):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, td, title, col in zip(
        axes,
        [t_trades, v_trades, te_trades],
        ['Train 2018-2020', 'Val 2021-2022', 'Test 2023-2024'],
        ['steelblue', 'seagreen', 'firebrick']
    ):
        if td is not None and len(td) > 0:
            td = td.copy()
            td['exit_date'] = pd.to_datetime(td['exit_date'])
            td['month'] = td['exit_date'].dt.to_period('M')
            monthly = td.groupby('month').size()
            ax.bar(range(len(monthly)), monthly.values, color=col, alpha=0.7)
            ax.axhline(MONTHLY_MIN, color='red',    ls='--', alpha=0.6, label=f'Min={MONTHLY_MIN}')
            ax.axhline(MONTHLY_MAX, color='orange', ls='--', alpha=0.6, label=f'Max={MONTHLY_MAX}')
            ax.legend(fontsize=8)
        else:
            ax.text(0.5, 0.5, 'No trades', ha='center', va='center', transform=ax.transAxes)
        ax.set_title(title, fontweight='bold')
        ax.set_xlabel('Month Index'); ax.set_ylabel('Trades')

    fig.suptitle(f'{strategy_name} — Monthly Trade Distribution', fontsize=13, fontweight='bold')
    plt.tight_layout()
    p = os.path.join(CHARTS_DIR, 'monthly_trades.png')
    plt.savefig(p, dpi=150, bbox_inches='tight'); plt.close()
    print(f"[CHART] {p}")


def plot_market_regime(trades_df, strategy_name):
    if trades_df is None or len(trades_df) == 0:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    state_counts = trades_df['market_state'].value_counts()
    axes[0].bar(state_counts.index, state_counts.values, alpha=0.8)
    axes[0].set_title('Trade Count by Market State'); axes[0].set_ylabel('Count')
    wr = trades_df.groupby('market_state').apply(lambda x: (x['pnl'] > 0).mean())
    colors = ['seagreen' if v >= 0.5 else 'firebrick' for v in wr.values]
    axes[1].bar(wr.index, wr.values, color=colors, alpha=0.8)
    axes[1].axhline(0.5, color='black', ls='--', alpha=0.5)
    axes[1].set_title('Win Rate by Market State'); axes[1].set_ylabel('Win Rate')
    fig.suptitle(f'{strategy_name} — Market Regime Performance', fontsize=13, fontweight='bold')
    plt.tight_layout()
    p = os.path.join(CHARTS_DIR, 'market_regime_performance.png')
    plt.savefig(p, dpi=150, bbox_inches='tight'); plt.close()
    print(f"[CHART] {p}")


def plot_strategy_comparison(comp):
    strategies = list(comp.keys())
    colors = ['#1f77b4','#ff7f0e','#2ca02c','#d62728','#9467bd','#8c564b']
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, split in zip(axes, ['train', 'val', 'test']):
        vals = [comp[s].get(f'{split}_sharpe', 0) for s in strategies]
        bars = ax.bar(range(len(strategies)), vals,
                      color=colors[:len(strategies)], alpha=0.8, edgecolor='black')
        ax.axhline(TARGET_SHARPE, color='red', ls='--', lw=2, label=f'Target={TARGET_SHARPE}')
        ax.axhline(0, color='black', lw=0.5)
        ax.set_title(f'{split.capitalize()} Sharpe', fontweight='bold')
        ax.set_xticks(range(len(strategies)))
        ax.set_xticklabels(strategies, rotation=30, ha='right', fontsize=9)
        ax.set_ylabel('Sharpe'); ax.legend(); ax.grid(True, alpha=0.3, axis='y')
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                    f'{v:.2f}', ha='center', va='bottom', fontsize=8)

    fig.suptitle('Strategy Sharpe Comparison', fontsize=13, fontweight='bold')
    plt.tight_layout()
    p = os.path.join(CHARTS_DIR, 'strategy_comparison.png')
    plt.savefig(p, dpi=150, bbox_inches='tight'); plt.close()
    print(f"[CHART] {p}")


# ============================================================
# GENERALIZATION STRESS TESTS
# ============================================================

def run_stress_tests(df, func, params, ms_full):
    periods = {
        'bull':    (BULL_START,  BULL_END),
        'bear':    (BEAR_START,  BEAR_END),
        'ranging': (RANGE_START, RANGE_END),
    }
    results = {}
    for name, (start, end) in periods.items():
        mask  = (df.index >= start) & (df.index <= end)
        df_p  = df[mask].copy()
        ms_p  = ms_full[mask]
        if len(df_p) < 200:
            results[name] = {'sharpe': 0, 'n_trades': 0}
            continue
        try:
            m = backtest_signals(df_p, func, params, ms_p)
            results[name] = m
            print(f"  [{name}] Sharpe={m['sharpe']:.3f} Trades={m['n_trades']} Ann={m['ann_return']:.1%}")
        except Exception as e:
            print(f"  [{name}] error: {e}")
            results[name] = {'sharpe': 0, 'n_trades': 0}
    return results


# ============================================================
# PINE SCRIPT
# ============================================================

def generate_pine_script(winner_name, params, pine_metrics):
    if 'S6' in winner_name or 'Free' in winner_name:
        return _pine_s6(params, pine_metrics)
    elif 'S5' in winner_name or 'Combined' in winner_name:
        return _pine_s5(params, pine_metrics)
    elif 'S1' in winner_name or 'SMC' in winner_name:
        return _pine_s1(params, pine_metrics)
    elif 'S2' in winner_name or 'ICT' in winner_name:
        return _pine_s2(params, pine_metrics)
    elif 'S4' in winner_name or 'Wyckoff' in winner_name:
        return _pine_s4(params, pine_metrics)
    else:
        return _pine_s6(params, pine_metrics)


def _pine_s6(p, m):
    return f"""//@version=5
// Strategy: BTC EMA+BB+RSI (S6 Free Research)
// Test Sharpe: {m.get('test_sharpe', 'N/A')} | Ann Return: {m.get('ann_return', 'N/A')} | Max DD: {m.get('max_drawdown', 'N/A')} | Win Rate: {m.get('win_rate', 'N/A')}
strategy("BTC EMA+BB+RSI Strategy", overlay=true,
         default_qty_type=strategy.percent_of_equity, default_qty_value=100,
         commission_type=strategy.commission.percent, commission_value=0.1, pyramiding=0)

// === PARAMETERS ===
ema_fast_len  = input.int({p.get('ema_fast', 20)},    "EMA Fast",         minval=5,   maxval=100)
ema_slow_len  = input.int({p.get('ema_slow', 50)},    "EMA Slow",         minval=20,  maxval=300)
bb_len        = input.int({p.get('bb_period', 20)},   "BB Period",        minval=10,  maxval=100)
bb_mult       = input.float({p.get('bb_std', 2.0)},   "BB StdDev",        minval=1.0, maxval=4.0, step=0.1)
rsi_len       = input.int({p.get('rsi_period', 14)},  "RSI Period",       minval=5,   maxval=50)
rsi_ob        = input.int({p.get('rsi_ob', 65)},      "RSI Overbought",   minval=50,  maxval=90)
rsi_os        = input.int({p.get('rsi_os', 35)},      "RSI Oversold",     minval=10,  maxval=50)
atr_len       = input.int(14,                          "ATR Length",       minval=5,   maxval=50)
atr_sl_mult   = input.float({p.get('atr_mult_sl', 1.5)}, "ATR SL Mult",  minval=0.5, maxval=5.0, step=0.1)
rr_ratio      = input.float({p.get('rr_ratio', 2.0)}, "RR Ratio",        minval=1.0, maxval=5.0, step=0.1)
adx_trend_thr = input.int(22,                          "ADX Trend Threshold")
max_hold_bars = input.int(192,                         "Max Hold Bars (192=48h)")
risk_pct      = input.float(2.0,                       "Risk per Trade %") / 100

// === INDICATORS ===
ema_f   = ta.ema(close, ema_fast_len)
ema_s   = ta.ema(close, ema_slow_len)
[bb_mid, bb_upper, bb_lower] = ta.bb(close, bb_len, bb_mult)
rsi_val = ta.rsi(close, rsi_len)
atr_val = ta.atr(atr_len)
[di_p, di_m, adx_val] = ta.dmi(adx_trend_thr, adx_trend_thr)

// === MARKET STATE ===
is_trending  = adx_val > adx_trend_thr
in_uptrend   = ema_f > ema_s
in_downtrend = ema_f < ema_s

// === ENTRY SIGNALS ===
// Long: uptrend pullback to BB mid OR ranging BB lower bounce
long_trend   = in_uptrend and is_trending and close <= bb_mid and rsi_val > 40 and rsi_val < rsi_ob
long_ranging = not is_trending and close <= bb_lower and rsi_val < rsi_os
long_sig     = long_trend or long_ranging

// Short: downtrend rally to BB mid OR ranging BB upper rejection
short_trend   = in_downtrend and is_trending and close >= bb_mid and rsi_val < 60 and rsi_val > rsi_os
short_ranging = not is_trending and close >= bb_upper and rsi_val > rsi_ob
short_sig     = short_trend or short_ranging

// === POSITION SIZING ===
long_sl_price  = close - atr_sl_mult * atr_val
short_sl_price = close + atr_sl_mult * atr_val
long_tp_price  = close + rr_ratio * atr_sl_mult * atr_val
short_tp_price = close - rr_ratio * atr_sl_mult * atr_val

// === EXECUTION ===
if long_sig and strategy.position_size == 0
    strategy.entry("Long", strategy.long)
    strategy.exit("Long Exit", "Long", stop=long_sl_price, limit=long_tp_price)

if short_sig and strategy.position_size == 0
    strategy.entry("Short", strategy.short)
    strategy.exit("Short Exit", "Short", stop=short_sl_price, limit=short_tp_price)

// Max hold time
if strategy.position_size != 0 and bar_index - strategy.opentrades.entry_bar_index(0) >= max_hold_bars
    strategy.close_all("Timeout")

// === PLOTS ===
plot(ema_f,    "EMA Fast",  color=color.blue,  linewidth=1)
plot(ema_s,    "EMA Slow",  color=color.red,   linewidth=1)
plot(bb_upper, "BB Upper",  color=color.gray,  linewidth=1)
plot(bb_lower, "BB Lower",  color=color.gray,  linewidth=1)
plot(bb_mid,   "BB Mid",    color=color.silver, linewidth=1, style=plot.style_stepline)
bgcolor(long_sig  ? color.new(color.green, 92) : short_sig ? color.new(color.red, 92) : na)
plotshape(long_sig,  style=shape.triangleup,   location=location.belowbar, color=color.green, size=size.small)
plotshape(short_sig, style=shape.triangledown, location=location.abovebar, color=color.red,   size=size.small)
""".strip()


def _pine_s5(p, m):
    return f"""//@version=5
// Strategy: BTC SMC+FVG+RSI Combined (S5)
// Test Sharpe: {m.get('test_sharpe', 'N/A')}
strategy("BTC SMC+FVG+RSI Strategy", overlay=true,
         default_qty_type=strategy.percent_of_equity, default_qty_value=100,
         commission_type=strategy.commission.percent, commission_value=0.1, pyramiding=0)

swing_lb     = input.int({p.get('lookback', 15)},      "Swing Lookback")
fvg_exp      = input.int({p.get('fvg_window', 30)},    "FVG Expiry Bars")
rsi_len      = input.int({p.get('rsi_period', 14)},    "RSI Period")
rsi_ob       = input.int({p.get('rsi_ob', 70)},        "RSI OB")
rsi_os       = input.int({p.get('rsi_os', 30)},        "RSI OS")
atr_sl_mult  = input.float({p.get('atr_mult_sl', 1.5)}, "ATR SL Mult", step=0.1)
rr_ratio     = input.float({p.get('rr_ratio', 2.0)},   "RR Ratio", step=0.1)
max_hold     = input.int(192, "Max Hold Bars")

rsi_val  = ta.rsi(close, rsi_len)
atr_val  = ta.atr(14)
ph       = ta.pivothigh(high, swing_lb, swing_lb)
pl       = ta.pivotlow(low,  swing_lb, swing_lb)
var float last_ph = na
var float last_pl = na
if not na(ph) then last_ph := ph
if not na(pl) then last_pl := pl

bos_bull = not na(last_ph) and close > last_ph
bos_bear = not na(last_pl) and close < last_pl

bull_fvg_now = high[2] < low[0]
bear_fvg_now = low[2]  > high[0]
var bool bfa = false
var bool bfb = false
var int  bfa_age = 0
var int  bfb_age = 0
if bull_fvg_now then bfa := true;  bfa_age := 0
if bear_fvg_now then bfb := true;  bfb_age := 0
bfa_age := bfa_age + 1
bfb_age := bfb_age + 1
if bfa_age > fvg_exp then bfa := false
if bfb_age > fvg_exp then bfb := false

long_sig  = bos_bull and bfa and rsi_val < rsi_ob
short_sig = bos_bear and bfb and rsi_val > rsi_os
long_sl   = close - atr_sl_mult * atr_val
short_sl  = close + atr_sl_mult * atr_val

if long_sig  and strategy.position_size == 0
    strategy.entry("Long",  strategy.long)
    strategy.exit("LX", "Long",  stop=long_sl,  limit=close + rr_ratio * atr_sl_mult * atr_val)
if short_sig and strategy.position_size == 0
    strategy.entry("Short", strategy.short)
    strategy.exit("SX", "Short", stop=short_sl, limit=close - rr_ratio * atr_sl_mult * atr_val)
if strategy.position_size != 0 and bar_index - strategy.opentrades.entry_bar_index(0) >= max_hold
    strategy.close_all("Timeout")

plotshape(long_sig,  style=shape.triangleup,   location=location.belowbar, color=color.green)
plotshape(short_sig, style=shape.triangledown, location=location.abovebar, color=color.red)
""".strip()


def _pine_s1(p, m):
    return f"""//@version=5
// Strategy: BTC SMC Structure (S1)
// Test Sharpe: {m.get('test_sharpe', 'N/A')}
strategy("BTC SMC Structure Strategy", overlay=true,
         default_qty_type=strategy.percent_of_equity, default_qty_value=100,
         commission_type=strategy.commission.percent, commission_value=0.1, pyramiding=0)

swing_lb    = input.int({p.get('lookback', 15)},      "Swing Lookback")
ob_expiry   = input.int({p.get('ob_hold', 30)},       "OB Expiry Bars")
atr_sl_mult = input.float({p.get('atr_mult_sl', 1.5)}, "ATR SL Mult", step=0.1)
rr_ratio    = input.float({p.get('rr_ratio', 2.0)},   "RR Ratio", step=0.1)
max_hold    = input.int(192, "Max Hold Bars")

atr_val = ta.atr(14)
ph = ta.pivothigh(high, swing_lb, swing_lb)
pl = ta.pivotlow(low,  swing_lb, swing_lb)
var float last_ph = na
var float last_pl = na
if not na(ph) then last_ph := ph
if not na(pl) then last_pl := pl

bos_bull = not na(last_ph) and close > last_ph
bos_bear = not na(last_pl) and close < last_pl

var float bull_ob_lo = na
var float bull_ob_hi = na
var int   bull_ob_age = 0
var float bear_ob_lo = na
var float bear_ob_hi = na
var int   bear_ob_age = 0

if bos_bull
    bull_ob_lo := low[1]; bull_ob_hi := high[1]; bull_ob_age := 0
if bos_bear
    bear_ob_lo := low[1]; bear_ob_hi := high[1]; bear_ob_age := 0

bull_ob_age := bull_ob_age + 1
bear_ob_age := bear_ob_age + 1

bull_entry = not na(bull_ob_lo) and close >= bull_ob_lo and close <= bull_ob_hi and bull_ob_age < ob_expiry
bear_entry = not na(bear_ob_lo) and close >= bear_ob_lo and close <= bear_ob_hi and bear_ob_age < ob_expiry

if bull_entry and strategy.position_size == 0
    sl_p = bull_ob_lo - atr_sl_mult * atr_val
    strategy.entry("Long",  strategy.long)
    strategy.exit("LX", "Long",  stop=sl_p, limit=close + rr_ratio * (close - sl_p))
if bear_entry and strategy.position_size == 0
    sl_p = bear_ob_hi + atr_sl_mult * atr_val
    strategy.entry("Short", strategy.short)
    strategy.exit("SX", "Short", stop=sl_p, limit=close - rr_ratio * (sl_p - close))
if strategy.position_size != 0 and bar_index - strategy.opentrades.entry_bar_index(0) >= max_hold
    strategy.close_all("Timeout")
""".strip()


def _pine_s2(p, m):
    return f"""//@version=5
// Strategy: BTC ICT FVG + Liquidity Sweep (S2)
// Test Sharpe: {m.get('test_sharpe', 'N/A')}
strategy("BTC ICT Strategy", overlay=true,
         default_qty_type=strategy.percent_of_equity, default_qty_value=100,
         commission_type=strategy.commission.percent, commission_value=0.1, pyramiding=0)

fvg_exp     = input.int({p.get('fvg_lookback', 50)},    "FVG Expiry Bars")
liq_lb      = input.int({p.get('liq_lookback', 20)},    "Liq Sweep Lookback")
atr_sl_mult = input.float({p.get('atr_mult_sl', 1.0)},  "ATR SL Mult", step=0.1)
rr_ratio    = input.float({p.get('rr_ratio', 2.0)},     "RR Ratio", step=0.1)
use_kz      = input.bool({'true' if p.get('use_killzone', True) else 'false'}, "Use Kill Zone")
max_hold    = input.int(192, "Max Hold Bars")

// Kill Zones (UTC): London 07-09, NY 13-15
london = hour >= 7 and hour < 9
ny_kz  = hour >= 13 and hour < 15
in_kz  = london or ny_kz
kz_ok  = use_kz ? in_kz : true

atr_val = ta.atr(14)

// FVG
bull_gap = high[2] < low[0]
bear_gap = low[2]  > high[0]
var bool bfa = false; var int bfa_age = 0
var bool bfb = false; var int bfb_age = 0
if bull_gap then bfa := true; bfa_age := 0
if bear_gap then bfb := true; bfb_age := 0
bfa_age := bfa_age + 1; bfb_age := bfb_age + 1
if bfa_age > fvg_exp then bfa := false
if bfb_age > fvg_exp then bfb := false

// Liquidity sweep
ph = ta.pivothigh(high, liq_lb, liq_lb)
pl = ta.pivotlow(low,   liq_lb, liq_lb)
var float last_ph = na; var float last_pl = na
if not na(ph) then last_ph := ph
if not na(pl) then last_pl := pl

liq_bull = not na(last_pl) and low < last_pl and close > last_pl
liq_bear = not na(last_ph) and high > last_ph and close < last_ph

long_sig  = (bfa or liq_bull) and kz_ok
short_sig = (bfb or liq_bear) and kz_ok

if long_sig  and strategy.position_size == 0
    sl_p = close - atr_sl_mult * atr_val
    strategy.entry("Long",  strategy.long)
    strategy.exit("LX", "Long",  stop=sl_p, limit=close + rr_ratio * atr_sl_mult * atr_val)
if short_sig and strategy.position_size == 0
    sl_p = close + atr_sl_mult * atr_val
    strategy.entry("Short", strategy.short)
    strategy.exit("SX", "Short", stop=sl_p, limit=close - rr_ratio * atr_sl_mult * atr_val)
if strategy.position_size != 0 and bar_index - strategy.opentrades.entry_bar_index(0) >= max_hold
    strategy.close_all("Timeout")

plotshape(long_sig,  style=shape.triangleup,   location=location.belowbar, color=color.green)
plotshape(short_sig, style=shape.triangledown, location=location.abovebar, color=color.red)
""".strip()


def _pine_s4(p, m):
    return f"""//@version=5
// Strategy: BTC Wyckoff Spring/Upthrust (S4)
// Test Sharpe: {m.get('test_sharpe', 'N/A')}
strategy("BTC Wyckoff Strategy", overlay=true,
         default_qty_type=strategy.percent_of_equity, default_qty_value=100,
         commission_type=strategy.commission.percent, commission_value=0.1, pyramiding=0)

range_per   = input.int({p.get('range_period', 60)},    "Range Period")
adx_thr     = input.int({p.get('adx_threshold', 20)},   "ADX Threshold (ranging)")
vol_mult    = input.float({p.get('vol_mult', 1.5)},      "Volume Mult", step=0.1)
atr_sl_mult = input.float({p.get('atr_mult_sl', 1.0)},  "ATR SL Mult", step=0.1)
rr_ratio    = input.float({p.get('rr_ratio', 2.0)},     "RR Ratio", step=0.1)
max_hold    = input.int(192, "Max Hold Bars")

[_, _, adx_val] = ta.dmi(14, 14)
atr_val = ta.atr(14)
vol_ma  = ta.sma(volume, 20)

range_hi = ta.highest(high,  range_per)
range_lo = ta.lowest(low,    range_per)
is_ranging = adx_val < adx_thr
vol_ok     = volume > vol_mult * vol_ma

spring  = is_ranging and low[1] < range_lo[1] and close > range_lo and vol_ok
upthrust= is_ranging and high[1] > range_hi[1] and close < range_hi and vol_ok

if spring and strategy.position_size == 0
    sl_p = low[1] - atr_sl_mult * atr_val
    strategy.entry("Long",  strategy.long)
    strategy.exit("LX", "Long",  stop=sl_p, limit=close + rr_ratio * (close - sl_p))
if upthrust and strategy.position_size == 0
    sl_p = high[1] + atr_sl_mult * atr_val
    strategy.entry("Short", strategy.short)
    strategy.exit("SX", "Short", stop=sl_p, limit=close - rr_ratio * (sl_p - close))
if strategy.position_size != 0 and bar_index - strategy.opentrades.entry_bar_index(0) >= max_hold
    strategy.close_all("Timeout")

plotshape(spring,   style=shape.triangleup,   location=location.belowbar, color=color.green)
plotshape(upthrust, style=shape.triangledown, location=location.abovebar, color=color.red)
""".strip()


# ============================================================
# REPORTS
# ============================================================

def generate_report(winner_name, winner_params, all_results, stress,
                    test_m, val_m, train_m):
    def fv(m, k, pct=False):
        v = m.get(k, 'N/A')
        if isinstance(v, float):
            return f"{v:.1%}" if pct else f"{v:.4f}"
        return str(v)

    lines = [
        "# BTC/USDT Strategy Research Report",
        f"\nGenerated: 2026-03-13",
        f"\n## Winner: {winner_name}",
        f"\n**Parameters:** `{winner_params}`",
        "\n## Performance Table\n",
        "| Metric | Train | Val | Test |",
        "|--------|-------|-----|------|",
    ]
    rows = [
        ('Sharpe',          'sharpe',          False),
        ('Ann Return',      'ann_return',       True),
        ('Max Drawdown',    'max_drawdown',     True),
        ('Win Rate',        'win_rate',         True),
        ('# Trades',        'n_trades',         False),
        ('Profit Factor',   'profit_factor',    False),
        ('Avg RR',          'avg_rr',           False),
        ('Avg Hold (h)',    'avg_hold_hours',   False),
        ('Max Consec Loss', 'max_consec_loss',  False),
        ('Monthly Min',     'monthly_min',      False),
        ('Monthly Max',     'monthly_max',      False),
        ('Monthly Avg',     'monthly_avg',      False),
    ]
    for label, key, pct in rows:
        lines.append(f"| {label} | {fv(train_m, key, pct)} | {fv(val_m, key, pct)} | {fv(test_m, key, pct)} |")

    vs = val_m.get('sharpe', 0)
    ts = test_m.get('sharpe', 0)
    overfit_flag = ts < 0.6 * vs

    lines += [
        "\n## Overfitting Check\n",
        f"- Val Sharpe: {vs:.4f}",
        f"- Test Sharpe: {ts:.4f}",
        f"- 0.6 × Val: {0.6*vs:.4f}",
        f"- Result: **{'OVERFITTING' if overfit_flag else 'OK - NO OVERFITTING'}**",
        "\n## Threshold Checks\n",
    ]

    checks = [
        ('Train Trades >= 300', train_m.get('n_trades',0) >= TRAIN_MIN_TRADES),
        ('Val Trades >= 200',   val_m.get('n_trades',0)   >= VAL_MIN_TRADES),
        ('Test Trades >= 200',  test_m.get('n_trades',0)  >= TEST_MIN_TRADES),
        ('Sharpe > 1.0',        test_m.get('sharpe',0)    > 1.0),
        ('Ann Return > 30%',    test_m.get('ann_return',0) > 0.30),
        ('Max DD < 25%',        test_m.get('max_drawdown',-1) > -0.25),
        ('Win Rate > 45%',      test_m.get('win_rate',0)  > 0.45),
        ('Monthly Min >= 8',    test_m.get('monthly_min',0) >= 8),
        ('Monthly Max <= 200',  test_m.get('monthly_max',999) <= 200),
    ]
    for name, ok in checks:
        lines.append(f"- [{'PASS' if ok else 'FAIL'}] {name}")

    lines += ["\n## Generalization Stress Tests\n",
              "| Period | Sharpe | Trades | Pass (>0.5) |",
              "|--------|--------|--------|------------|"]
    for period, r in stress.items():
        sh = r.get('sharpe', 0)
        nt = r.get('n_trades', 0)
        ok = sh > 0.5
        lines.append(f"| {period} | {sh:.3f} | {nt} | {'YES' if ok else 'NO'} |")

    lines += ["\n## All Strategy Results\n",
              "| Strategy | Train Sh | Val Sh | Combined | Status |",
              "|----------|---------|--------|----------|--------|"]
    for s, d in all_results.items():
        lines.append(f"| {s} | {d.get('train_sharpe',0):.3f} | {d.get('val_sharpe',0):.3f} | "
                     f"{d.get('combined_score',0):.3f} | {d.get('status','-')} |")

    lines += ["\n## Files\n",
              "- `research.py` — Main pipeline",
              "- `report.md` — This file",
              "- `README.md` — Progress summary",
              "- `strategy.pine` — Pine Script v5",
              "- `charts/equity_curve.png`",
              "- `charts/monthly_trades.png`",
              "- `charts/market_regime_performance.png`",
              "- `charts/strategy_comparison.png`"]

    path = os.path.join(BASE_DIR, 'report.md')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print(f"[REPORT] {path}")


def generate_readme(phase_results):
    lines = [
        "# BTC/USDT 15min Strategy Research",
        "\n**Date**: 2026-03-13 | **Data**: Binance BTC/USDT 15min 2018-2024",
        "\n## Splits",
        "- Train: 2018-01-01 – 2020-12-31",
        "- Validation: 2021-01-01 – 2022-12-31",
        "- Test: 2023-01-01 – 2024-12-31",
        "- Blind (NEVER USED): 2025-01-01+",
        "\n## Strategy Results\n",
    ]
    for name, info in phase_results.items():
        status = info.get('status', 'unknown')
        lines.append(f"### {name}: {status.upper()}")
        for k, v in info.items():
            if k != 'status' and not isinstance(v, (dict, list)):
                lines.append(f"- {k}: {v}")
        lines.append("")

    path = os.path.join(BASE_DIR, 'README.md')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print(f"[README] {path}")


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 70)
    print("  BTC/USDT 15min Strategy Research Pipeline")
    print("=" * 70)

    # 1. Load data
    df = download_btc_15min()
    df.index = pd.to_datetime(df.index)
    if hasattr(df.index, 'tz') and df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df = df[(df.index >= TRAIN_START) & (df.index < BLIND_START)].copy()
    df.sort_index(inplace=True)
    df.dropna(inplace=True)
    print(f"[DATA] {len(df):,} bars | {df.index[0]} → {df.index[-1]}")

    # 2. Market state
    print("\n[MARKET STATE] Computing ADX/ATR...")
    ms_full, adx_full, atr_full = compute_market_state(df)

    # 3. Splits
    def split(s, e):
        mask = (df.index >= s) & (df.index <= e)
        return df[mask].copy(), ms_full[mask]

    df_tr, ms_tr = split(TRAIN_START, TRAIN_END)
    df_vl, ms_vl = split(VAL_START,   VAL_END)
    df_te, ms_te = split(TEST_START,  TEST_END)
    print(f"[SPLITS] Train={len(df_tr):,} Val={len(df_vl):,} Test={len(df_te):,}")

    # 4. Run strategies
    strategy_order = ['S1_SMC', 'S2_ICT', 'S3_Harmonic', 'S4_Wyckoff', 'S5_Combined', 'S6_Free']
    all_results   = {}
    phase_results = {}
    best_overall  = None
    best_score    = -999

    for s_name in strategy_order:
        print(f"\n{'='*60}")
        print(f"  {s_name}")
        print(f"{'='*60}")

        passing, all_sorted = run_parameter_scan(s_name, df_tr, df_vl, ms_tr, ms_vl, n_combos=120)

        best_nonpass = all_sorted[0] if all_sorted else None

        if not passing:
            reason = best_nonpass['fail_reason'] if best_nonpass else 'no combos ran'
            all_results[s_name] = {
                'train_sharpe':   best_nonpass['train']['sharpe'] if best_nonpass else 0,
                'val_sharpe':     best_nonpass['val']['sharpe']   if best_nonpass else 0,
                'combined_score': best_nonpass['combined_score']  if best_nonpass else 0,
                'test_sharpe':    0,
                'status':         'eliminated'
            }
            phase_results[s_name] = {'status': 'eliminated', 'reason': reason}
            print(f"  ELIMINATED: {reason}")
            continue

        best = passing[0]
        cs   = best['combined_score']

        all_results[s_name] = {
            'train_sharpe':   best['train']['sharpe'],
            'val_sharpe':     best['val']['sharpe'],
            'combined_score': cs,
            'test_sharpe':    0,  # filled later for winner
            'status':         'qualified'
        }
        phase_results[s_name] = {
            'status':         'qualified',
            'combined_score': round(cs, 4),
            'train_sharpe':   best['train']['sharpe'],
            'val_sharpe':     best['val']['sharpe'],
            'train_trades':   best['train']['n_trades'],
            'val_trades':     best['val']['n_trades'],
            'params':         str(best['params']),
        }

        if cs > best_score:
            best_score    = cs
            best_overall  = (s_name, best)

    # 5. Fallback if none qualified
    if best_overall is None:
        print("\n[WARN] No strategy fully passed thresholds. Using best available...")
        for s_name in strategy_order:
            if all_results.get(s_name, {}).get('combined_score', -999) > best_score:
                best_score = all_results[s_name]['combined_score']
                # Re-run with default params to get trade data
                func = STRATEGY_PARAMS[s_name]['func']
                grid = STRATEGY_PARAMS[s_name]['grid']
                default_p = {k: v[len(v)//2] for k, v in grid.items()}
                try:
                    m_tr2 = backtest_signals(df_tr, func, default_p, ms_tr)
                    m_vl2 = backtest_signals(df_vl, func, default_p, ms_vl)
                    cs2 = m_vl2['sharpe'] * 0.6 + m_tr2['sharpe'] * 0.4
                    best_overall = (s_name, {'params': default_p, 'train': m_tr2, 'val': m_vl2,
                                             'combined_score': cs2})
                    all_results[s_name]['status'] = 'best_available'
                except Exception:
                    pass

    if best_overall is None:
        # Last resort: just use S6 with default params
        print("[WARN] Using S6 with defaults as last resort...")
        s_name = 'S6_Free'
        func   = STRATEGY_PARAMS[s_name]['func']
        grid   = STRATEGY_PARAMS[s_name]['grid']
        default_p = {k: v[len(v)//2] for k, v in grid.items()}
        m_tr2 = backtest_signals(df_tr, func, default_p, ms_tr)
        m_vl2 = backtest_signals(df_vl, func, default_p, ms_vl)
        cs2   = m_vl2['sharpe'] * 0.6 + m_tr2['sharpe'] * 0.4
        best_overall = (s_name, {'params': default_p, 'train': m_tr2, 'val': m_vl2,
                                  'combined_score': cs2})
        all_results[s_name] = {**all_results.get(s_name, {}),
                                'status': 'fallback', 'combined_score': cs2}

    winner_name, winner_data = best_overall
    winner_params = winner_data['params']
    winner_func   = STRATEGY_PARAMS[winner_name]['func']

    print(f"\n{'='*70}")
    print(f"  WINNER: {winner_name}")
    print(f"  Combined Score: {winner_data['combined_score']:.4f}")
    print(f"  Params: {winner_params}")
    print(f"{'='*70}")

    # 6. Test set
    print("\n[TEST] Running test set evaluation...")
    test_m = backtest_signals(df_te, winner_func, winner_params, ms_te)
    print(f"  Sharpe={test_m['sharpe']:.3f} | Trades={test_m['n_trades']} | "
          f"Ann={test_m['ann_return']:.1%} | DD={test_m['max_drawdown']:.1%} | "
          f"WR={test_m['win_rate']:.1%}")

    all_results[winner_name]['test_sharpe'] = test_m['sharpe']

    # 7. Overfitting check
    vs = winner_data['val']['sharpe']
    ts = test_m['sharpe']
    overfit = ts < 0.6 * vs
    print(f"\n[OVERFIT] Val={vs:.3f} Test={ts:.3f} Threshold={0.6*vs:.3f} → "
          f"{'OVERFITTING' if overfit else 'OK'}")

    # 8. Stress tests
    print("\n[STRESS] Generalization tests...")
    stress = run_stress_tests(df, winner_func, winner_params, ms_full)
    stress_pass = all(r.get('sharpe', 0) > 0.5 for r in stress.values())
    print(f"  All pass (Sharpe > 0.5): {stress_pass}")

    # 9. Charts
    print("\n[CHARTS] Generating...")
    t_eq  = winner_data['train']['equity']
    v_eq  = winner_data['val']['equity']
    te_eq = test_m['equity']
    plot_equity_curve(t_eq, v_eq, te_eq, winner_name)

    t_td  = winner_data['train'].get('trades_df')
    v_td  = winner_data['val'].get('trades_df')
    te_td = test_m.get('trades_df')
    plot_monthly_trades(t_td, v_td, te_td, winner_name)

    all_tds = [td for td in [t_td, v_td, te_td] if td is not None and len(td) > 0]
    if all_tds:
        plot_market_regime(pd.concat(all_tds, ignore_index=True), winner_name)

    plot_strategy_comparison(all_results)

    # 10. Pine Script
    print("\n[PINE] Generating Pine Script v5...")
    pine_m = {
        'test_sharpe': test_m['sharpe'],
        'ann_return':  f"{test_m['ann_return']:.1%}",
        'max_drawdown': f"{test_m['max_drawdown']:.1%}",
        'win_rate':    f"{test_m['win_rate']:.1%}",
    }
    pine = generate_pine_script(winner_name, winner_params, pine_m)
    pine_path = os.path.join(BASE_DIR, 'strategy.pine')
    with open(pine_path, 'w', encoding='utf-8') as f:
        f.write(pine)
    print(f"[PINE] {pine_path}")

    # 11. Reports
    generate_report(winner_name, winner_params, all_results, stress,
                    test_m, winner_data['val'], winner_data['train'])
    generate_readme(phase_results)

    # 12. Summary
    print("\n" + "="*70)
    print("  FINAL SUMMARY")
    print("="*70)
    print(f"  Winner    : {winner_name}")
    print(f"  Params    : {winner_params}")
    print()
    print(f"  TRAIN  Sharpe={winner_data['train']['sharpe']:.3f}  "
          f"Trades={winner_data['train']['n_trades']}  "
          f"Ann={winner_data['train']['ann_return']:.1%}  "
          f"DD={winner_data['train']['max_drawdown']:.1%}  "
          f"WR={winner_data['train']['win_rate']:.1%}")
    print(f"  VAL    Sharpe={winner_data['val']['sharpe']:.3f}  "
          f"Trades={winner_data['val']['n_trades']}  "
          f"Ann={winner_data['val']['ann_return']:.1%}  "
          f"DD={winner_data['val']['max_drawdown']:.1%}  "
          f"WR={winner_data['val']['win_rate']:.1%}")
    print(f"  TEST   Sharpe={test_m['sharpe']:.3f}  "
          f"Trades={test_m['n_trades']}  "
          f"Ann={test_m['ann_return']:.1%}  "
          f"DD={test_m['max_drawdown']:.1%}  "
          f"WR={test_m['win_rate']:.1%}")
    print(f"\n  Monthly (test): min={test_m['monthly_min']} max={test_m['monthly_max']} "
          f"avg={test_m['monthly_avg']}")
    print(f"  Avg Hold: {test_m['avg_hold_hours']:.1f}h | "
          f"Max Consec Loss: {test_m['max_consec_loss']}")
    print(f"  Profit Factor: {test_m['profit_factor']:.2f} | Avg RR: {test_m['avg_rr']:.2f}")
    print(f"\n  Overfitting: {'YES' if overfit else 'NO'}")
    print(f"\n  Stress Tests:")
    for period, r in stress.items():
        sh = r.get('sharpe', 0)
        print(f"    {period:8s}: Sharpe={sh:.3f}  {'PASS' if sh > 0.5 else 'FAIL'}")
    print(f"\n  Performance Targets:")
    targets = [
        ('Sharpe > 1.0',     test_m['sharpe']       > 1.0),
        ('Ann Ret > 30%',    test_m['ann_return']    > 0.30),
        ('Max DD < 25%',     test_m['max_drawdown']  > -0.25),
        ('Win Rate > 45%',   test_m['win_rate']      > 0.45),
        ('Test Trades>=200', test_m['n_trades']      >= 200),
    ]
    for t, ok in targets:
        print(f"    {'PASS' if ok else 'FAIL'}: {t}")
    print("\n  Files: research.py, report.md, README.md, strategy.pine,")
    print("         charts/{equity_curve,monthly_trades,market_regime_performance,strategy_comparison}.png")
    print("\nDone.")


if __name__ == '__main__':
    main()
