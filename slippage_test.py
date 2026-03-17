"""
Slippage Sensitivity + Multi-Asset Test
S5_Combined 最終策略
- 滑點測試: 0.05%, 0.1%, 0.2% (測試集 2023-2024)
- 多幣種: BTC, ETH, ADA (Binance 15min)
"""

import matplotlib
matplotlib.use('Agg')
import os, sys, warnings, time
warnings.filterwarnings('ignore')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from research import (
    compute_market_state, combined_signals, compute_metrics,
    _empty_metrics, download_btc_15min,
    INITIAL_CAPITAL, FEE_RATE, MAX_HOLD_BARS, RISK_PCT, BARS_PER_YEAR,
    TEST_START, TEST_END, TRAIN_START, TRAIN_END, VAL_START, VAL_END,
    BLIND_START, BASE_DIR, CHARTS_DIR
)

# ── Final winner params ──────────────────────────────────────────────────────
WINNER_PARAMS = {
    'lookback': 10, 'fvg_window': 20, 'rsi_period': 10,
    'rsi_ob': 65, 'rsi_os': 35, 'atr_mult_sl': 1.0, 'rr_ratio': 1.5
}
SLIPPAGES = [0.0, 0.0005, 0.001, 0.002]   # 0%, 0.05%, 0.1%, 0.2%
SLIP_LABELS = ['0% (baseline)', '0.05%', '0.10%', '0.20%']
ASSETS = ['BTC/USDT', 'ETH/USDT', 'ADA/USDT']
ASSET_SHORT = {'BTC/USDT': 'BTC', 'ETH/USDT': 'ETH', 'ADA/USDT': 'ADA'}


# ── Data download ────────────────────────────────────────────────────────────
def download_asset(symbol, save_path):
    """Download 15min OHLCV; load cache if exists."""
    if os.path.exists(save_path):
        df = pd.read_csv(save_path, index_col=0, parse_dates=True)
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        df.index = pd.to_datetime(df.index)
        print(f"[DATA] {symbol}: loaded {len(df):,} bars from cache "
              f"({df.index[0].date()} → {df.index[-1].date()})")
        return df

    print(f"[DATA] Downloading {symbol} 15min from Binance...")
    import ccxt
    exchange = ccxt.binance({'enableRateLimit': True})
    since = exchange.parse8601('2018-01-01T00:00:00Z')
    end   = exchange.parse8601('2026-01-01T00:00:00Z')

    all_ohlcv, retries = [], 0
    while since < end:
        try:
            ohlcv = exchange.fetch_ohlcv(symbol, '15m', since=since, limit=1000)
            if not ohlcv:
                break
            all_ohlcv.extend(ohlcv)
            since = ohlcv[-1][0] + 1
            if len(all_ohlcv) % 50000 == 0:
                print(f"  {len(all_ohlcv):,} bars...")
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
    print(f"[DATA] {symbol}: saved {len(df):,} bars")
    return df


# ── Slippage-aware backtest ──────────────────────────────────────────────────
def backtest_with_slippage(df, signal_func, params, market_state,
                           slip_rate=0.0,
                           initial_capital=INITIAL_CAPITAL,
                           fee_rate=FEE_RATE,
                           max_hold_bars=MAX_HOLD_BARS,
                           risk_pct=RISK_PCT):
    """
    Extends the base backtest with per-trade slippage.
    slip_rate applied to fill prices:
      long  entry: price × (1 + slip_rate)   [worse fill]
      short entry: price × (1 - slip_rate)
      long  exit : price × (1 - slip_rate)
      short exit : price × (1 + slip_rate)
    """
    try:
        signals = signal_func(df, params)
    except Exception:
        return _empty_metrics()

    sig_by_bar = {}
    for s in signals:
        b = s['bar']
        if 0 <= b < len(df) and b not in sig_by_bar:
            sig_by_bar[b] = s

    capital     = initial_capital
    position    = 0
    entry_price = 0.0
    stop_loss   = 0.0
    take_profit = 0.0
    entry_bar   = 0
    shares      = 0.0
    entry_date  = None
    ms_at_entry = 'unknown'

    trades, equity = [], [capital]
    close_arr = df['close'].values
    high_arr  = df['high'].values
    low_arr   = df['low'].values
    dates     = df.index
    ms_arr    = market_state.values if hasattr(market_state, 'values') else np.array(market_state)

    def apply_slip(price, direction, is_entry):
        """direction: +1=long, -1=short. Slippage always hurts."""
        if slip_rate == 0:
            return price
        if is_entry:
            return price * (1 + direction * slip_rate)   # long up, short down
        else:
            return price * (1 - direction * slip_rate)   # long down, short up

    for i in range(1, len(df)):
        # ── Force close on timeout ──
        if position != 0 and (i - entry_bar) >= max_hold_bars:
            raw_exit    = close_arr[i]
            exit_price  = apply_slip(raw_exit, position, is_entry=False)
            if position == 1:
                pnl = shares * (exit_price - entry_price) - fee_rate * shares * (entry_price + exit_price)
            else:
                pnl = shares * (entry_price - exit_price) - fee_rate * shares * (entry_price + exit_price)
            capital += shares * entry_price + pnl
            trades.append({
                'entry_date': entry_date, 'exit_date': dates[i],
                'direction': position, 'entry_price': entry_price,
                'exit_price': exit_price, 'pnl': pnl,
                'pnl_pct': pnl / (shares * entry_price + 1e-9),
                'hold_bars': i - entry_bar, 'exit_reason': 'timeout',
                'market_state': ms_at_entry
            })
            position = 0; shares = 0.0

        # ── SL / TP for long ──
        elif position == 1:
            hit_sl = low_arr[i]  <= stop_loss
            hit_tp = high_arr[i] >= take_profit
            if hit_sl or hit_tp:
                raw_exit   = stop_loss if hit_sl else take_profit
                exit_price = apply_slip(raw_exit, 1, is_entry=False)
                pnl = shares * (exit_price - entry_price) - fee_rate * shares * (entry_price + exit_price)
                capital += shares * entry_price + pnl
                trades.append({
                    'entry_date': entry_date, 'exit_date': dates[i],
                    'direction': 1, 'entry_price': entry_price,
                    'exit_price': exit_price, 'pnl': pnl,
                    'pnl_pct': (exit_price - entry_price) / (entry_price + 1e-9),
                    'hold_bars': i - entry_bar,
                    'exit_reason': 'sl' if hit_sl else 'tp',
                    'market_state': ms_at_entry
                })
                position = 0; shares = 0.0

        # ── SL / TP for short ──
        elif position == -1:
            hit_sl = high_arr[i] >= stop_loss
            hit_tp = low_arr[i]  <= take_profit
            if hit_sl or hit_tp:
                raw_exit   = stop_loss if hit_sl else take_profit
                exit_price = apply_slip(raw_exit, -1, is_entry=False)
                pnl = shares * (entry_price - exit_price) - fee_rate * shares * (entry_price + exit_price)
                capital += shares * entry_price + pnl
                trades.append({
                    'entry_date': entry_date, 'exit_date': dates[i],
                    'direction': -1, 'entry_price': entry_price,
                    'exit_price': exit_price, 'pnl': pnl,
                    'pnl_pct': (entry_price - exit_price) / (entry_price + 1e-9),
                    'hold_bars': i - entry_bar,
                    'exit_reason': 'sl' if hit_sl else 'tp',
                    'market_state': ms_at_entry
                })
                position = 0; shares = 0.0

        # ── New entry ──
        if position == 0 and i in sig_by_bar:
            sig       = sig_by_bar[i]
            raw_ep    = sig['entry']
            sl        = sig['stop']
            tp        = sig['tp']
            direction = sig['direction']

            ep = apply_slip(raw_ep, direction, is_entry=True)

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

        if position == 1:
            cur_eq = capital + shares * close_arr[i]
        elif position == -1:
            cur_eq = capital + shares * (2 * entry_price - close_arr[i])
        else:
            cur_eq = capital
        equity.append(cur_eq)

    if position != 0 and len(df) > 0:
        i          = len(df) - 1
        raw_exit   = close_arr[i]
        exit_price = apply_slip(raw_exit, position, is_entry=False)
        if position == 1:
            pnl = shares * (exit_price - entry_price) - fee_rate * shares * (entry_price + exit_price)
        else:
            pnl = shares * (entry_price - exit_price) - fee_rate * shares * (entry_price + exit_price)
        capital += shares * entry_price + pnl
        trades.append({
            'entry_date': entry_date, 'exit_date': dates[i],
            'direction': position, 'entry_price': entry_price,
            'exit_price': exit_price, 'pnl': pnl,
            'pnl_pct': pnl / (shares * entry_price + 1e-9),
            'hold_bars': i - entry_bar, 'exit_reason': 'end',
            'market_state': ms_at_entry
        })

    trades_df = pd.DataFrame(trades) if trades else pd.DataFrame()
    return compute_metrics(trades_df, equity, df.index)


# ── Helpers ──────────────────────────────────────────────────────────────────
def prep_df(raw_df, start, end):
    df = raw_df.copy()
    df.index = pd.to_datetime(df.index)
    if hasattr(df.index, 'tz') and df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    mask = (df.index >= start) & (df.index <= end)
    df = df[mask].copy()
    df.sort_index(inplace=True)
    df.dropna(inplace=True)
    return df


def fmt(v, pct=False, dec=3):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return 'N/A'
    if pct:
        return f"{v:.1%}"
    return f"{v:.{dec}f}"


# ── Charts ───────────────────────────────────────────────────────────────────
def plot_slippage_sensitivity(slip_results_btc):
    """Bar charts: Sharpe / Ann Return / Max DD vs slippage level."""
    labels  = SLIP_LABELS
    sharpes = [slip_results_btc[s]['sharpe']      for s in SLIPPAGES]
    annrets = [slip_results_btc[s]['ann_return']   for s in SLIPPAGES]
    maxdds  = [abs(slip_results_btc[s]['max_drawdown']) for s in SLIPPAGES]
    baseline_sh = sharpes[0]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    colors = ['steelblue', 'seagreen', 'darkorange', 'firebrick']

    # Sharpe
    bars = axes[0].bar(labels, sharpes, color=colors, alpha=0.85, edgecolor='black')
    axes[0].axhline(baseline_sh * 0.5, color='red', ls='--', lw=1.5, label='50% of baseline')
    axes[0].set_title('Sharpe Ratio vs Slippage', fontweight='bold')
    axes[0].set_ylabel('Sharpe')
    axes[0].legend(fontsize=8)
    for bar, v in zip(bars, sharpes):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                     f'{v:.3f}', ha='center', va='bottom', fontsize=9)

    # Ann Return
    bars = axes[1].bar(labels, [v*100 for v in annrets], color=colors, alpha=0.85, edgecolor='black')
    axes[1].set_title('Annualized Return vs Slippage', fontweight='bold')
    axes[1].set_ylabel('Ann Return (%)')
    for bar, v in zip(bars, annrets):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                     f'{v:.1%}', ha='center', va='bottom', fontsize=9)

    # Max DD
    bars = axes[2].bar(labels, [v*100 for v in maxdds], color=colors, alpha=0.85, edgecolor='black')
    axes[2].set_title('Max Drawdown vs Slippage', fontweight='bold')
    axes[2].set_ylabel('Max Drawdown (%)')
    for bar, v in zip(bars, maxdds):
        axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                     f'{v:.1%}', ha='center', va='bottom', fontsize=9)

    plt.suptitle('BTC S5_Combined — Slippage Sensitivity (Test 2023-2024)',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    p = os.path.join(CHARTS_DIR, 'slippage_sensitivity.png')
    plt.savefig(p, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[CHART] {p}")


def plot_multi_asset(asset_results):
    """Equity curves for BTC/ETH/ADA on test set (0.1% slippage)."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    colors_map = {'BTC': 'steelblue', 'ETH': 'seagreen', 'ADA': 'darkorange'}

    for ax, (sym, short) in zip(axes, [(s, ASSET_SHORT[s]) for s in ASSETS]):
        m = asset_results.get(sym, {}).get(0.001)
        if m and m.get('equity'):
            eq = m['equity']
            ax.plot(range(len(eq)), eq, color=colors_map[short], lw=1.2)
            ax.set_title(f'{short} (Sharpe={m["sharpe"]:.3f})', fontweight='bold')
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'${x:,.0f}'))
            ax.set_xlabel('Bar Index')
            ax.set_ylabel('Portfolio Value ($)')
            ax.grid(True, alpha=0.3)
            info = (f"Ann={m['ann_return']:.1%}\n"
                    f"DD={m['max_drawdown']:.1%}\n"
                    f"WR={m['win_rate']:.1%}\n"
                    f"N={m['n_trades']}")
            ax.text(0.02, 0.97, info, transform=ax.transAxes,
                    va='top', fontsize=8, family='monospace',
                    bbox=dict(boxstyle='round', fc='white', alpha=0.7))
        else:
            ax.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax.transAxes)
            ax.set_title(short, fontweight='bold')

    plt.suptitle('Multi-Asset Test 2023-2024 (Slippage 0.1%)',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    p = os.path.join(CHARTS_DIR, 'multi_asset_equity.png')
    plt.savefig(p, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[CHART] {p}")


def plot_multi_asset_slippage(asset_results):
    """Sharpe heatmap: assets × slippage levels."""
    assets_short = [ASSET_SHORT[s] for s in ASSETS]
    slip_pcts    = ['0%', '0.05%', '0.10%', '0.20%']
    matrix       = np.zeros((len(ASSETS), len(SLIPPAGES)))

    for i, sym in enumerate(ASSETS):
        for j, sl in enumerate(SLIPPAGES):
            m = asset_results.get(sym, {}).get(sl)
            matrix[i, j] = m['sharpe'] if m else 0.0

    fig, ax = plt.subplots(figsize=(9, 4))
    im = ax.imshow(matrix, cmap='RdYlGn', aspect='auto', vmin=0, vmax=max(matrix.max(), 1))
    plt.colorbar(im, ax=ax, label='Sharpe Ratio')
    ax.set_xticks(range(len(SLIPPAGES)))
    ax.set_xticklabels(slip_pcts)
    ax.set_yticks(range(len(ASSETS)))
    ax.set_yticklabels(assets_short)
    ax.set_xlabel('Slippage')
    ax.set_title('Sharpe Heatmap — Asset × Slippage (Test 2023-2024)',
                 fontweight='bold', fontsize=12)
    for i in range(len(ASSETS)):
        for j in range(len(SLIPPAGES)):
            ax.text(j, i, f'{matrix[i,j]:.2f}', ha='center', va='center',
                    fontsize=11, fontweight='bold',
                    color='black' if 0.3 < matrix[i,j] / (matrix.max() + 1e-9) < 0.85 else 'white')
    plt.tight_layout()
    p = os.path.join(CHARTS_DIR, 'multi_asset_slippage_heatmap.png')
    plt.savefig(p, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[CHART] {p}")


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    print("=" * 70)
    print("  S5_Combined — Slippage Sensitivity + Multi-Asset Test")
    print("=" * 70)

    # 1. Load / download all assets
    data_cache = {}
    for sym in ASSETS:
        short    = ASSET_SHORT[sym]
        cache_fn = os.path.join(BASE_DIR, f'{short.lower()}_15min.csv')
        if short == 'BTC':
            cache_fn = os.path.join(BASE_DIR, 'btc_15min.csv')
        data_cache[sym] = download_asset(sym, cache_fn)

    print()

    # 2. Run slippage × asset matrix
    asset_results = {}   # {symbol: {slip_rate: metrics}}

    for sym in ASSETS:
        short = ASSET_SHORT[sym]
        print(f"\n{'─'*60}")
        print(f"  Asset: {sym}")
        print(f"{'─'*60}")

        raw = data_cache[sym]
        raw_full = raw.copy()
        raw_full.index = pd.to_datetime(raw_full.index)
        if hasattr(raw_full.index, 'tz') and raw_full.index.tz is not None:
            raw_full.index = raw_full.index.tz_localize(None)

        df_full = raw_full[(raw_full.index >= TRAIN_START) &
                           (raw_full.index < BLIND_START)].copy()
        df_full.sort_index(inplace=True)
        df_full.dropna(inplace=True)

        ms_full, _, _ = compute_market_state(df_full)
        df_te = prep_df(raw_full, TEST_START, TEST_END)
        mask_te = (df_full.index >= TEST_START) & (df_full.index <= TEST_END)
        ms_te = ms_full[mask_te]

        print(f"  Test bars: {len(df_te):,} ({df_te.index[0].date()} → {df_te.index[-1].date()})")

        if len(df_te) < 1000:
            print(f"  [WARN] Not enough test bars for {sym}, skipping.")
            asset_results[sym] = {}
            continue

        asset_results[sym] = {}

        for slip in SLIPPAGES:
            m = backtest_with_slippage(df_te, combined_signals, WINNER_PARAMS,
                                       ms_te, slip_rate=slip)
            asset_results[sym][slip] = m
            pct_drop = ''
            if slip > 0:
                base_sh  = asset_results[sym][0.0]['sharpe']
                pct_drop_val = (base_sh - m['sharpe']) / (abs(base_sh) + 1e-9)
                pct_drop = f"  ({pct_drop_val:+.1%} vs baseline)"
            print(f"  Slip={slip*100:.2f}%: Sharpe={m['sharpe']:.4f}  "
                  f"Ann={m['ann_return']:.1%}  DD={m['max_drawdown']:.1%}  "
                  f"WR={m['win_rate']:.1%}  N={m['n_trades']}{pct_drop}")

    # 3. Slippage sensitivity verdict for BTC
    print(f"\n{'='*70}")
    print("  SLIPPAGE SENSITIVITY VERDICT (BTC)")
    print(f"{'='*70}")
    btc = asset_results['BTC/USDT']
    base_sh = btc[0.0]['sharpe']
    print(f"  Baseline (0% slip):  Sharpe = {base_sh:.4f}")
    for slip in SLIPPAGES[1:]:
        m       = btc[slip]
        drop    = (base_sh - m['sharpe']) / (abs(base_sh) + 1e-9)
        verdict = 'SENSITIVE ⚠' if drop > 0.5 else 'OK ✓'
        print(f"  Slip {slip*100:.2f}%:  Sharpe = {m['sharpe']:.4f}  "
              f"drop = {drop:.1%}  → {verdict}")

    # 4. Charts
    print("\n[CHARTS] Generating...")
    plot_slippage_sensitivity(btc)
    plot_multi_asset(asset_results)
    plot_multi_asset_slippage(asset_results)

    # 5. Full train+val+test for ETH and ADA (0.1% slip reference)
    print("\n[FULL PIPELINE] ETH & ADA — Train/Val/Test at 0.1% slip...")
    full_results = {}

    for sym in ['ETH/USDT', 'ADA/USDT']:
        short = ASSET_SHORT[sym]
        raw   = data_cache[sym]
        raw_full = raw.copy()
        raw_full.index = pd.to_datetime(raw_full.index)
        if hasattr(raw_full.index, 'tz') and raw_full.index.tz is not None:
            raw_full.index = raw_full.index.tz_localize(None)

        df_full = raw_full[(raw_full.index >= TRAIN_START) &
                           (raw_full.index < BLIND_START)].copy()
        df_full.sort_index(inplace=True)
        df_full.dropna(inplace=True)

        if len(df_full) < 5000:
            print(f"  [WARN] {sym}: insufficient data ({len(df_full)} bars), skip.")
            continue

        ms_full, _, _ = compute_market_state(df_full)

        def get_split(s, e):
            mask = (df_full.index >= s) & (df_full.index <= e)
            return df_full[mask].copy(), ms_full[mask]

        df_tr, ms_tr = get_split(TRAIN_START, TRAIN_END)
        df_vl, ms_vl = get_split(VAL_START,   VAL_END)
        df_te, ms_te = get_split(TEST_START,   TEST_END)

        m_tr = backtest_with_slippage(df_tr, combined_signals, WINNER_PARAMS, ms_tr, slip_rate=0.001)
        m_vl = backtest_with_slippage(df_vl, combined_signals, WINNER_PARAMS, ms_vl, slip_rate=0.001)
        m_te = backtest_with_slippage(df_te, combined_signals, WINNER_PARAMS, ms_te, slip_rate=0.001)

        full_results[sym] = {'train': m_tr, 'val': m_vl, 'test': m_te}
        print(f"\n  {short} (0.1% slip):")
        print(f"    Train Sharpe={m_tr['sharpe']:.3f} N={m_tr['n_trades']} Ann={m_tr['ann_return']:.1%}")
        print(f"    Val   Sharpe={m_vl['sharpe']:.3f} N={m_vl['n_trades']} Ann={m_vl['ann_return']:.1%}")
        print(f"    Test  Sharpe={m_te['sharpe']:.3f} N={m_te['n_trades']} Ann={m_te['ann_return']:.1%}")

    # 6. Generate report
    print("\n[REPORT] Writing slippage_report.md...")

    btc_0   = asset_results['BTC/USDT'][0.0]
    btc_005 = asset_results['BTC/USDT'][0.0005]
    btc_01  = asset_results['BTC/USDT'][0.001]
    btc_02  = asset_results['BTC/USDT'][0.002]

    drop_01  = (btc_0['sharpe'] - btc_01['sharpe'])  / (abs(btc_0['sharpe']) + 1e-9)
    drop_005 = (btc_0['sharpe'] - btc_005['sharpe']) / (abs(btc_0['sharpe']) + 1e-9)
    drop_02  = (btc_0['sharpe'] - btc_02['sharpe'])  / (abs(btc_0['sharpe']) + 1e-9)
    sensitive_01 = drop_01 > 0.5

    lines = [
        "# S5_Combined — Slippage Sensitivity & Multi-Asset Report",
        f"\nGenerated: 2026-03-13",
        f"\n**Strategy**: S5_Combined (SMC BOS + ICT FVG + RSI)",
        f"**Params**: `{WINNER_PARAMS}`",
        f"**Fees**: 0.1% round-trip (fixed) + slippage (variable)",
        "",
        "---",
        "\n## 1. BTC Slippage Sensitivity Test (Test Set 2023-2024)\n",
        "| Slippage | Sharpe | Ann Return | Max DD | Win Rate | Trades | Sharpe Drop |",
        "|----------|--------|-----------|--------|----------|--------|-------------|",
    ]

    for slip, label in zip(SLIPPAGES, SLIP_LABELS):
        m    = btc[slip]
        drop = (btc_0['sharpe'] - m['sharpe']) / (abs(btc_0['sharpe']) + 1e-9)
        drop_str = '—' if slip == 0 else f"{drop:.1%}"
        lines.append(f"| {label} | {m['sharpe']:.4f} | {m['ann_return']:.1%} | "
                     f"{m['max_drawdown']:.1%} | {m['win_rate']:.1%} | {m['n_trades']} | {drop_str} |")

    lines += [
        "",
        "### Sensitivity Verdict\n",
        f"- Baseline Sharpe (0% slip): **{btc_0['sharpe']:.4f}**",
        f"- At 0.05% slip: drop = {drop_005:.1%} → {'**SENSITIVE ⚠**' if drop_005>0.5 else '**OK ✓**'}",
        f"- At 0.10% slip: drop = {drop_01:.1%} → {'**SENSITIVE ⚠**' if sensitive_01 else '**OK ✓**'}",
        f"- At 0.20% slip: drop = {drop_02:.1%} → {'**SENSITIVE ⚠**' if drop_02>0.5 else '**OK ✓**'}",
        "",
    ]

    if sensitive_01:
        lines.append("> ⚠ **Strategy is over-sensitive to trading costs at 0.1% slippage** "
                     "(Sharpe drops >50%). Use with caution; recommend limit orders.\n")
    else:
        lines.append("> ✅ **Strategy is robust to realistic slippage** "
                     f"(Sharpe drop at 0.1% = {drop_01:.1%} < 50%). "
                     "Suitable for live trading with market orders.\n")

    lines += [
        "\n---",
        "\n## 2. Multi-Asset Results (Test Set 2023-2024, 0.1% Slippage)\n",
        "| Asset | Sharpe | Ann Return | Max DD | Win Rate | Trades | Profit Factor |",
        "|-------|--------|-----------|--------|----------|--------|---------------|",
    ]

    for sym in ASSETS:
        short = ASSET_SHORT[sym]
        m     = asset_results.get(sym, {}).get(0.001)
        if m:
            lines.append(f"| {short} | {m['sharpe']:.4f} | {m['ann_return']:.1%} | "
                         f"{m['max_drawdown']:.1%} | {m['win_rate']:.1%} | {m['n_trades']} | "
                         f"{m['profit_factor']:.3f} |")
        else:
            lines.append(f"| {short} | N/A | N/A | N/A | N/A | N/A | N/A |")

    lines += [
        "\n### Multi-Asset Slippage Sensitivity\n",
        "| Asset | 0% Slip | 0.05% | 0.10% | 0.20% | Drop @0.1% |",
        "|-------|---------|-------|-------|-------|------------|",
    ]
    for sym in ASSETS:
        short = ASSET_SHORT[sym]
        ar = asset_results.get(sym, {})
        if ar:
            s0   = ar.get(0.0, {}).get('sharpe', 0)
            s005 = ar.get(0.0005, {}).get('sharpe', 0)
            s01  = ar.get(0.001, {}).get('sharpe', 0)
            s02  = ar.get(0.002, {}).get('sharpe', 0)
            drop = (s0 - s01) / (abs(s0) + 1e-9) if s0 != 0 else 0
            lines.append(f"| {short} | {s0:.3f} | {s005:.3f} | {s01:.3f} | {s02:.3f} | {drop:.1%} |")

    if full_results:
        lines += [
            "\n---",
            "\n## 3. ETH & ADA Full Train/Val/Test (0.1% Slippage)\n",
            "| Asset | Phase | Sharpe | Ann Return | Max DD | Win Rate | Trades |",
            "|-------|-------|--------|-----------|--------|----------|--------|",
        ]
        for sym, phases in full_results.items():
            short = ASSET_SHORT[sym]
            for phase, m in phases.items():
                lines.append(f"| {short} | {phase} | {m['sharpe']:.4f} | "
                             f"{m['ann_return']:.1%} | {m['max_drawdown']:.1%} | "
                             f"{m['win_rate']:.1%} | {m['n_trades']} |")

    lines += [
        "\n---",
        "\n## 4. Charts\n",
        "- `charts/slippage_sensitivity.png` — BTC Sharpe/Return/DD vs slippage",
        "- `charts/multi_asset_equity.png` — BTC/ETH/ADA equity curves (0.1% slip)",
        "- `charts/multi_asset_slippage_heatmap.png` — Sharpe heatmap by asset × slippage",
        "\n---",
        "\n## 5. Conclusions\n",
    ]

    conclusions = []
    if not sensitive_01:
        conclusions.append(
            f"- **BTC strategy is cost-robust**: Sharpe remains {btc_01['sharpe']:.3f} "
            f"at 0.1% slippage (drop {drop_01:.1%}).")
    else:
        conclusions.append(
            f"- **BTC strategy is cost-sensitive**: Sharpe drops {drop_01:.1%} at 0.1% slippage.")

    for sym in ['ETH/USDT', 'ADA/USDT']:
        short = ASSET_SHORT[sym]
        m     = asset_results.get(sym, {}).get(0.001)
        if m and m.get('sharpe', 0) > 1.0:
            conclusions.append(
                f"- **{short} generalizes well**: Sharpe {m['sharpe']:.3f}, "
                f"Ann {m['ann_return']:.1%} on test set.")
        elif m:
            conclusions.append(
                f"- **{short} underperforms on test set**: Sharpe {m['sharpe']:.3f}. "
                "Strategy may need re-tuning for this asset.")

    conclusions.append(
        "- Fee sensitivity order: higher slippage → lower Sharpe, as expected. "
        "The strategy trades ~1-2×/day avg, limiting fee drag.")
    lines += conclusions

    report_path = os.path.join(BASE_DIR, 'slippage_report.md')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print(f"[REPORT] {report_path}")

    # 7. Final console summary
    print("\n" + "="*70)
    print("  FINAL SUMMARY")
    print("="*70)
    print(f"\n  BTC Slippage Test (Test 2023-2024):")
    print(f"  {'Slippage':<12} {'Sharpe':>8} {'Ann Ret':>10} {'Max DD':>10} {'Drop':>8}")
    print(f"  {'-'*52}")
    for slip, label in zip(SLIPPAGES, SLIP_LABELS):
        m    = btc[slip]
        drop = (btc_0['sharpe'] - m['sharpe']) / (abs(btc_0['sharpe']) + 1e-9) if slip > 0 else 0
        flag = ' ⚠ SENSITIVE' if slip > 0 and drop > 0.5 else ''
        print(f"  {label:<12} {m['sharpe']:>8.4f} {m['ann_return']:>10.1%} "
              f"{m['max_drawdown']:>10.1%} {drop:>7.1%}{flag}")

    print(f"\n  Multi-Asset (0.1% slip, Test 2023-2024):")
    print(f"  {'Asset':<6} {'Sharpe':>8} {'Ann Ret':>10} {'Max DD':>10} {'WR':>8} {'Trades':>8}")
    print(f"  {'-'*52}")
    for sym in ASSETS:
        short = ASSET_SHORT[sym]
        m     = asset_results.get(sym, {}).get(0.001)
        if m:
            print(f"  {short:<6} {m['sharpe']:>8.4f} {m['ann_return']:>10.1%} "
                  f"{m['max_drawdown']:>10.1%} {m['win_rate']:>8.1%} {m['n_trades']:>8}")
    print("\n  Done. Files: slippage_report.md, charts/slippage_*.png, charts/multi_asset_*.png")


if __name__ == '__main__':
    main()
