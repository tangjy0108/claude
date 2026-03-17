"""
BTC/USD Trading Strategy Research Script
Combines RSI + MACD + Bollinger Bands with parameter optimization and backtesting.

Strategy Logic:
  BUY:  RSI < oversold threshold AND price <= lower Bollinger Band AND MACD histogram turns positive
  SELL: RSI > overbought threshold OR price >= upper Bollinger Band OR MACD histogram turns negative

Position Sizing: 10% risk per trade with a 5% stop-loss below entry.
"""

import yfinance as yf
import pandas as pd
import numpy as np
from itertools import product
import warnings
import sys
from datetime import datetime, timedelta

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Data Download
# ---------------------------------------------------------------------------

def download_data(ticker: str = "BTC-USD", years: int = 2) -> pd.DataFrame:
    end = datetime.today()
    start = end - timedelta(days=365 * years)
    print(f"[INFO] Downloading {ticker} data from {start.date()} to {end.date()} ...")
    df = yf.download(
        ticker,
        start=start.strftime("%Y-%m-%d"),
        end=end.strftime("%Y-%m-%d"),
        auto_adjust=True,
        progress=False,
    )
    if df.empty:
        raise ValueError(f"No data returned for {ticker}. Check your internet connection.")
    # Flatten MultiIndex columns produced by newer yfinance versions
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.dropna(inplace=True)
    print(f"[INFO] Downloaded {len(df)} daily bars.\n")
    return df


# ---------------------------------------------------------------------------
# Technical Indicators  (calculated without look-ahead bias)
# ---------------------------------------------------------------------------

def calc_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder-smoothed RSI."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def calc_macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def calc_bollinger_bands(close: pd.Series, period: int = 20, std_mult: float = 2.0):
    middle = close.rolling(period).mean()
    std = close.rolling(period).std()
    upper = middle + std_mult * std
    lower = middle - std_mult * std
    return upper, middle, lower


def add_indicators(
    df: pd.DataFrame,
    rsi_period: int = 14,
    macd_fast: int = 12,
    macd_slow: int = 26,
    macd_signal: int = 9,
    bb_period: int = 20,
    bb_std: float = 2.0,
) -> pd.DataFrame:
    data = df.copy()
    data["RSI"] = calc_rsi(data["Close"], rsi_period)
    data["MACD"], data["MACD_Signal"], data["MACD_Hist"] = calc_macd(
        data["Close"], macd_fast, macd_slow, macd_signal
    )
    data["BB_Upper"], data["BB_Mid"], data["BB_Lower"] = calc_bollinger_bands(
        data["Close"], bb_period, bb_std
    )
    # Detect histogram direction changes (shift avoids look-ahead)
    prev_hist = data["MACD_Hist"].shift(1)
    data["MACD_Turned_Positive"] = (data["MACD_Hist"] > 0) & (prev_hist <= 0)
    data["MACD_Turned_Negative"] = (data["MACD_Hist"] < 0) & (prev_hist >= 0)
    return data


# ---------------------------------------------------------------------------
# Signal Generation
# ---------------------------------------------------------------------------

def generate_signals(
    data: pd.DataFrame,
    rsi_oversold: float = 30.0,
    rsi_overbought: float = 70.0,
) -> pd.DataFrame:
    df = data.copy()

    # All three BUY conditions must hold simultaneously
    df["Buy_Signal"] = (
        (df["RSI"] < rsi_oversold)
        & (df["Close"] <= df["BB_Lower"])
        & df["MACD_Turned_Positive"]
    )

    # Any one SELL condition triggers exit
    df["Sell_Signal"] = (
        (df["RSI"] > rsi_overbought)
        | (df["Close"] >= df["BB_Upper"])
        | df["MACD_Turned_Negative"]
    )
    return df


# ---------------------------------------------------------------------------
# Backtester
# ---------------------------------------------------------------------------

def backtest(
    df: pd.DataFrame,
    initial_capital: float = 100_000.0,
    risk_per_trade: float = 0.10,
    stop_loss_pct: float = 0.05,
) -> dict:
    """
    Long-only backtester with position sizing and stop-loss.

    Position sizing logic:
      risk_dollar = capital * risk_per_trade
      shares      = risk_dollar / (entry_price * stop_loss_pct)

    This means if the stop is hit the loss equals exactly risk_per_trade
    of capital at entry time.
    """
    capital = initial_capital
    position = 0.0
    entry_price = 0.0
    stop_price = 0.0
    entry_date = None
    in_position = False

    equity_curve = []
    trades = []

    rows = list(df.itertuples())

    for row in rows:
        current_value = capital + (position * row.Close if in_position else 0.0)
        equity_curve.append(current_value)

        if in_position:
            # Stop-loss check (uses daily close; realistic for daily bars)
            if row.Close <= stop_price:
                proceeds = position * row.Close
                pnl = proceeds - position * entry_price
                pnl_pct = (row.Close - entry_price) / entry_price
                capital += proceeds
                trades.append(
                    dict(
                        entry_date=entry_date,
                        exit_date=row.Index,
                        entry_price=entry_price,
                        exit_price=row.Close,
                        pnl=pnl,
                        pnl_pct=pnl_pct,
                        exit_reason="stop_loss",
                    )
                )
                position = 0.0
                in_position = False
                continue

            # Sell signal check
            if row.Sell_Signal:
                proceeds = position * row.Close
                pnl = proceeds - position * entry_price
                pnl_pct = (row.Close - entry_price) / entry_price
                capital += proceeds
                trades.append(
                    dict(
                        entry_date=entry_date,
                        exit_date=row.Index,
                        entry_price=entry_price,
                        exit_price=row.Close,
                        pnl=pnl,
                        pnl_pct=pnl_pct,
                        exit_reason="signal",
                    )
                )
                position = 0.0
                in_position = False

        else:
            # Buy signal check — require that indicator values are not NaN
            if (
                row.Buy_Signal
                and not np.isnan(row.RSI)
                and not np.isnan(row.BB_Lower)
            ):
                risk_dollar = capital * risk_per_trade
                shares = risk_dollar / (row.Close * stop_loss_pct)
                cost = shares * row.Close
                # Cap at available capital
                if cost > capital:
                    shares = capital / row.Close
                    cost = capital
                if shares > 0:
                    position = shares
                    entry_price = row.Close
                    stop_price = entry_price * (1.0 - stop_loss_pct)
                    entry_date = row.Index
                    capital -= cost
                    in_position = True

    # Close any open position at last bar
    if in_position:
        last_price = df["Close"].iloc[-1]
        proceeds = position * last_price
        pnl = proceeds - position * entry_price
        pnl_pct = (last_price - entry_price) / entry_price
        capital += proceeds
        trades.append(
            dict(
                entry_date=entry_date,
                exit_date=df.index[-1],
                entry_price=entry_price,
                exit_price=last_price,
                pnl=pnl,
                pnl_pct=pnl_pct,
                exit_reason="end_of_data",
            )
        )
        equity_curve[-1] = capital

    # ---------- Performance Metrics ----------
    equity = pd.Series(equity_curve, index=df.index)
    total_return = (equity.iloc[-1] - initial_capital) / initial_capital

    n_years = (df.index[-1] - df.index[0]).days / 365.25
    ann_return = (1 + total_return) ** (1 / n_years) - 1 if n_years > 0 else 0.0

    rolling_max = equity.cummax()
    drawdown = (equity - rolling_max) / rolling_max
    max_drawdown = drawdown.min()

    daily_returns = equity.pct_change().dropna()
    sharpe = (
        (daily_returns.mean() / daily_returns.std()) * np.sqrt(252)
        if daily_returns.std() > 0
        else 0.0
    )

    trades_df = pd.DataFrame(trades)
    if not trades_df.empty:
        n_trades = len(trades_df)
        n_wins = int((trades_df["pnl"] > 0).sum())
        win_rate = n_wins / n_trades
        avg_win = (
            trades_df.loc[trades_df["pnl"] > 0, "pnl_pct"].mean() if n_wins > 0 else 0.0
        )
        n_losses = n_trades - n_wins
        avg_loss = (
            trades_df.loc[trades_df["pnl"] <= 0, "pnl_pct"].mean()
            if n_losses > 0
            else 0.0
        )
        gross_profit = trades_df.loc[trades_df["pnl"] > 0, "pnl"].sum()
        gross_loss = abs(trades_df.loc[trades_df["pnl"] <= 0, "pnl"].sum())
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else np.inf
    else:
        n_trades = n_wins = 0
        win_rate = avg_win = avg_loss = profit_factor = 0.0

    return {
        "total_return": total_return,
        "ann_return": ann_return,
        "max_drawdown": max_drawdown,
        "sharpe": sharpe,
        "win_rate": win_rate,
        "n_trades": n_trades,
        "n_wins": n_wins,
        "avg_win_pct": avg_win,
        "avg_loss_pct": avg_loss,
        "profit_factor": profit_factor,
        "final_capital": capital,
        "equity_curve": equity,
        "trades": trades_df if not trades_df.empty else pd.DataFrame(),
    }


# ---------------------------------------------------------------------------
# Run a single parameter set end-to-end
# ---------------------------------------------------------------------------

def run_strategy(
    raw_df: pd.DataFrame,
    rsi_oversold: float,
    rsi_overbought: float,
    bb_period: int,
    bb_std: float,
    rsi_period: int = 14,
    macd_fast: int = 12,
    macd_slow: int = 26,
    macd_signal: int = 9,
    initial_capital: float = 100_000.0,
    risk_per_trade: float = 0.10,
    stop_loss_pct: float = 0.05,
) -> dict:
    data = add_indicators(
        raw_df,
        rsi_period=rsi_period,
        macd_fast=macd_fast,
        macd_slow=macd_slow,
        macd_signal=macd_signal,
        bb_period=bb_period,
        bb_std=bb_std,
    )
    data = generate_signals(data, rsi_oversold=rsi_oversold, rsi_overbought=rsi_overbought)
    return backtest(
        data,
        initial_capital=initial_capital,
        risk_per_trade=risk_per_trade,
        stop_loss_pct=stop_loss_pct,
    )


# ---------------------------------------------------------------------------
# Parameter Optimization
# ---------------------------------------------------------------------------

def optimize(
    raw_df: pd.DataFrame,
    rsi_oversold_values: list = None,
    rsi_overbought_values: list = None,
    bb_period_values: list = None,
    bb_std_values: list = None,
    optimize_metric: str = "sharpe",
) -> tuple:
    if rsi_oversold_values is None:
        rsi_oversold_values = [25, 30, 35]
    if rsi_overbought_values is None:
        rsi_overbought_values = [65, 70, 75]
    if bb_period_values is None:
        bb_period_values = [15, 20, 25]
    if bb_std_values is None:
        bb_std_values = [1.5, 2.0, 2.5]

    param_grid = list(
        product(rsi_oversold_values, rsi_overbought_values, bb_period_values, bb_std_values)
    )
    total = len(param_grid)
    print(f"[INFO] Running optimization over {total} parameter combinations ...\n")

    results_list = []
    best_metric = -np.inf
    best_params = None
    best_result = None

    for i, (rsi_os, rsi_ob, bb_p, bb_s) in enumerate(param_grid):
        if (i + 1) % 10 == 0 or (i + 1) == total:
            pct = (i + 1) / total * 100
            print(f"  Progress: {i + 1}/{total}  ({pct:.0f}%)", end="\r", flush=True)

        try:
            res = run_strategy(
                raw_df,
                rsi_oversold=rsi_os,
                rsi_overbought=rsi_ob,
                bb_period=bb_p,
                bb_std=bb_s,
            )
            metric_value = res.get(optimize_metric, -np.inf)
            if pd.isna(metric_value):
                metric_value = -np.inf

            results_list.append(
                {
                    "rsi_oversold": rsi_os,
                    "rsi_overbought": rsi_ob,
                    "bb_period": bb_p,
                    "bb_std": bb_s,
                    optimize_metric: metric_value,
                    "total_return": res["total_return"],
                    "ann_return": res["ann_return"],
                    "max_drawdown": res["max_drawdown"],
                    "win_rate": res["win_rate"],
                    "n_trades": res["n_trades"],
                    "sharpe": res["sharpe"],
                    "profit_factor": res["profit_factor"],
                }
            )

            if metric_value > best_metric:
                best_metric = metric_value
                best_params = {
                    "rsi_oversold": rsi_os,
                    "rsi_overbought": rsi_ob,
                    "bb_period": bb_p,
                    "bb_std": bb_s,
                }
                best_result = res

        except Exception as exc:
            # Skip bad parameter combos silently
            _ = exc
            continue

    print(f"\n[INFO] Optimization complete.\n")
    results_df = pd.DataFrame(results_list).sort_values(optimize_metric, ascending=False)
    return best_params, best_result, results_df


# ---------------------------------------------------------------------------
# Buy-and-Hold Benchmark
# ---------------------------------------------------------------------------

def buy_and_hold(df: pd.DataFrame, initial_capital: float = 100_000.0) -> dict:
    shares = initial_capital / df["Close"].iloc[0]
    equity = shares * df["Close"]
    total_return = (equity.iloc[-1] - initial_capital) / initial_capital
    n_years = (df.index[-1] - df.index[0]).days / 365.25
    ann_return = (1 + total_return) ** (1 / n_years) - 1 if n_years > 0 else 0.0
    rolling_max = equity.cummax()
    max_drawdown = ((equity - rolling_max) / rolling_max).min()
    daily_ret = equity.pct_change().dropna()
    sharpe = (
        (daily_ret.mean() / daily_ret.std()) * np.sqrt(252)
        if daily_ret.std() > 0
        else 0.0
    )
    return {
        "total_return": total_return,
        "ann_return": ann_return,
        "max_drawdown": max_drawdown,
        "sharpe": sharpe,
    }


# ---------------------------------------------------------------------------
# Report Generation
# ---------------------------------------------------------------------------

def _pct(v: float) -> str:
    return f"{v * 100:.2f}%"


def _f(v: float, d: int = 4) -> str:
    return f"{v:.{d}f}"


def generate_report(
    raw_df: pd.DataFrame,
    best_params: dict,
    best_result: dict,
    opt_results_df: pd.DataFrame,
    bnh: dict,
    output_path: str,
) -> str:
    lines = []
    SEP = "=" * 72
    THIN = "-" * 72

    def h(title: str):
        lines.append("")
        lines.append(title)
        lines.append(THIN)

    lines.append(SEP)
    lines.append("  BTC/USD TRADING STRATEGY RESEARCH REPORT")
    lines.append(f"  Generated : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(SEP)

    # --- Data Summary ---
    h("DATA SUMMARY")
    lines.append(f"  Ticker         : BTC-USD")
    lines.append(f"  Period         : {raw_df.index[0].date()} to {raw_df.index[-1].date()}")
    lines.append(f"  Total bars     : {len(raw_df)} daily bars")
    lines.append(f"  Starting price : ${raw_df['Close'].iloc[0]:,.2f}")
    lines.append(f"  Ending price   : ${raw_df['Close'].iloc[-1]:,.2f}")
    lines.append(
        f"  Price change   : {_pct((raw_df['Close'].iloc[-1] / raw_df['Close'].iloc[0]) - 1)}"
    )

    # --- Strategy Logic ---
    h("STRATEGY LOGIC")
    lines.append("  Indicators : RSI (Wilder 14-period), MACD (12/26/9), Bollinger Bands")
    lines.append("")
    lines.append("  BUY signal — ALL three conditions must be true simultaneously:")
    lines.append("    1. RSI < oversold threshold           (momentum oversold)")
    lines.append("    2. Close <= lower Bollinger Band      (price at statistical low)")
    lines.append("    3. MACD histogram just turned positive (momentum inflecting up)")
    lines.append("")
    lines.append("  SELL signal — ANY one condition triggers exit:")
    lines.append("    1. RSI > overbought threshold          (momentum overbought)")
    lines.append("    2. Close >= upper Bollinger Band       (price at statistical high)")
    lines.append("    3. MACD histogram just turned negative (momentum inflecting down)")
    lines.append("")
    lines.append("  Risk Management:")
    lines.append("    - Position sizing : 10% risk per trade")
    lines.append("    - Stop-loss       : 5% below entry price")
    lines.append("    - Direction       : long-only (no shorting)")
    lines.append("    - Initial capital : $100,000")

    # --- Optimization ---
    h("PARAMETER OPTIMIZATION")
    lines.append("  Search space:")
    lines.append("    RSI oversold   : [25, 30, 35]")
    lines.append("    RSI overbought : [65, 70, 75]")
    lines.append("    BB period      : [15, 20, 25]")
    lines.append("    BB std mult    : [1.5, 2.0, 2.5]")
    lines.append(f"  Total combinations tested : {len(opt_results_df)}")
    lines.append("  Optimization metric       : Sharpe Ratio")
    lines.append("")
    lines.append(
        f"  {'RSI_OS':>7} {'RSI_OB':>7} {'BB_Per':>7} {'BB_Std':>7} "
        f"{'Sharpe':>8} {'AnnRet':>9} {'MaxDD':>9} {'WinRate':>9} {'Trades':>7}"
    )
    lines.append("  " + "-" * 70)
    for _, row in opt_results_df.head(10).iterrows():
        lines.append(
            f"  {int(row['rsi_oversold']):>7} {int(row['rsi_overbought']):>7} "
            f"{int(row['bb_period']):>7} {row['bb_std']:>7.1f} "
            f"{row['sharpe']:>8.3f} {row['ann_return'] * 100:>8.2f}% "
            f"{row['max_drawdown'] * 100:>8.2f}% {row['win_rate'] * 100:>8.2f}% "
            f"{int(row['n_trades']):>7}"
        )

    # --- Best Parameters ---
    h("BEST PARAMETER COMBINATION")
    lines.append(f"  RSI Oversold threshold   : {best_params['rsi_oversold']}")
    lines.append(f"  RSI Overbought threshold : {best_params['rsi_overbought']}")
    lines.append(f"  Bollinger Band period    : {best_params['bb_period']}")
    lines.append(f"  Bollinger Band std mult  : {best_params['bb_std']}")

    # --- Performance Metrics ---
    h("PERFORMANCE METRICS — BEST STRATEGY vs BUY-AND-HOLD")
    lines.append(f"  {'Metric':<30} {'Strategy':>15} {'Buy & Hold':>15}")
    lines.append("  " + "-" * 62)

    pf_str = (
        _f(best_result["profit_factor"], 3)
        if np.isfinite(best_result["profit_factor"])
        else "inf"
    )
    final_bnh = 100_000 * (1 + bnh["total_return"])
    metrics = [
        ("Total Return",       _pct(best_result["total_return"]),   _pct(bnh["total_return"])),
        ("Annualized Return",  _pct(best_result["ann_return"]),      _pct(bnh["ann_return"])),
        ("Max Drawdown",       _pct(best_result["max_drawdown"]),    _pct(bnh["max_drawdown"])),
        ("Sharpe Ratio",       _f(best_result["sharpe"], 3),         _f(bnh["sharpe"], 3)),
        ("Win Rate",           _pct(best_result["win_rate"]),        "N/A"),
        ("Number of Trades",   str(best_result["n_trades"]),         "1"),
        ("Profit Factor",      pf_str,                               "N/A"),
        ("Avg Win %",          _pct(best_result["avg_win_pct"]),     "N/A"),
        ("Avg Loss %",         _pct(best_result["avg_loss_pct"]),    "N/A"),
        ("Final Capital ($)",  f"${best_result['final_capital']:,.2f}", f"${final_bnh:,.2f}"),
    ]
    for label, sv, bv in metrics:
        lines.append(f"  {label:<30} {sv:>15} {bv:>15}")

    # --- Trade Log ---
    if not best_result["trades"].empty:
        trades_df = best_result["trades"]
        h("INDIVIDUAL TRADE LOG (Best Strategy)")
        lines.append(
            f"  {'#':>4}  {'Entry Date':>12}  {'Exit Date':>12}  "
            f"{'Entry $':>10}  {'Exit $':>10}  {'P&L $':>10}  {'P&L %':>8}  Reason"
        )
        lines.append("  " + "-" * 88)
        for j, (_, t) in enumerate(trades_df.iterrows()):
            lines.append(
                f"  {j + 1:>4}  {str(t['entry_date'])[:10]:>12}  {str(t['exit_date'])[:10]:>12}  "
                f"${t['entry_price']:>9,.2f}  ${t['exit_price']:>9,.2f}  "
                f"${t['pnl']:>9,.2f}  {t['pnl_pct'] * 100:>7.2f}%  {t['exit_reason']}"
            )

    # --- Interpretation ---
    h("INTERPRETATION")
    strat_better = best_result["ann_return"] > bnh["ann_return"]
    less_dd = abs(best_result["max_drawdown"]) < abs(bnh["max_drawdown"])
    higher_sharpe = best_result["sharpe"] > bnh["sharpe"]
    lines.append(
        f"  Return vs B&H   : Strategy {'outperformed' if strat_better else 'underperformed'} "
        f"buy-and-hold on annualized return."
    )
    lines.append(
        f"  Drawdown        : Strategy had {'lower' if less_dd else 'higher'} max drawdown "
        f"than buy-and-hold."
    )
    lines.append(
        f"  Risk-adj return : Strategy had a {'better' if higher_sharpe else 'worse'} "
        f"Sharpe ratio than buy-and-hold."
    )
    lines.append("")
    lines.append("  DISCLAIMER: Past performance does not guarantee future results.")
    lines.append("  This backtest does not account for trading fees, slippage, or taxes.")
    lines.append("  Cryptocurrency markets are highly volatile and speculative.")
    lines.append("")
    lines.append(SEP)
    lines.append("  END OF REPORT")
    lines.append(SEP)

    report_text = "\n".join(lines)
    with open(output_path, "w", encoding="utf-8") as fh:
        fh.write(report_text)
    return report_text


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    REPORT_PATH = r"C:/Users/lini/Downloads/btc-strategy/btc_report.txt"
    INITIAL_CAPITAL = 100_000.0
    RISK_PER_TRADE = 0.10
    STOP_LOSS_PCT = 0.05

    print("=" * 72)
    print("  BTC/USD  RSI + MACD + Bollinger Bands  Strategy Research")
    print("=" * 72)
    print()

    # 1. Download data
    try:
        raw_df = download_data("BTC-USD", years=2)
    except Exception as exc:
        print(f"[ERROR] Failed to download data: {exc}")
        sys.exit(1)

    # 2. Baseline run with default parameters
    print("[INFO] Running baseline strategy (RSI 30/70, BB 20/2.0) ...")
    baseline = run_strategy(
        raw_df,
        rsi_oversold=30,
        rsi_overbought=70,
        bb_period=20,
        bb_std=2.0,
        initial_capital=INITIAL_CAPITAL,
        risk_per_trade=RISK_PER_TRADE,
        stop_loss_pct=STOP_LOSS_PCT,
    )
    print(
        f"  Baseline -> Sharpe: {baseline['sharpe']:.3f}  "
        f"Ann Return: {baseline['ann_return'] * 100:.2f}%  "
        f"Max DD: {baseline['max_drawdown'] * 100:.2f}%  "
        f"Trades: {baseline['n_trades']}"
    )
    print()

    # 3. Parameter optimization
    best_params, best_result, opt_df = optimize(
        raw_df,
        rsi_oversold_values=[25, 30, 35],
        rsi_overbought_values=[65, 70, 75],
        bb_period_values=[15, 20, 25],
        bb_std_values=[1.5, 2.0, 2.5],
        optimize_metric="sharpe",
    )

    # 4. Buy-and-hold benchmark
    bnh = buy_and_hold(raw_df, initial_capital=INITIAL_CAPITAL)

    # 5. Console summary
    print("[RESULTS] Best Parameters:")
    print(f"  RSI Oversold      : {best_params['rsi_oversold']}")
    print(f"  RSI Overbought    : {best_params['rsi_overbought']}")
    print(f"  BB Period         : {best_params['bb_period']}")
    print(f"  BB Std Multiplier : {best_params['bb_std']}")
    print()
    print(f"  {'Metric':<25} {'Strategy':>14}  {'Buy & Hold':>12}")
    print(f"  {'-' * 55}")
    print(
        f"  {'Total Return':<25} {best_result['total_return'] * 100:>13.2f}%  "
        f"{bnh['total_return'] * 100:>11.2f}%"
    )
    print(
        f"  {'Annualized Return':<25} {best_result['ann_return'] * 100:>13.2f}%  "
        f"{bnh['ann_return'] * 100:>11.2f}%"
    )
    print(
        f"  {'Max Drawdown':<25} {best_result['max_drawdown'] * 100:>13.2f}%  "
        f"{bnh['max_drawdown'] * 100:>11.2f}%"
    )
    print(
        f"  {'Sharpe Ratio':<25} {best_result['sharpe']:>14.3f}  {bnh['sharpe']:>12.3f}"
    )
    print(
        f"  {'Win Rate':<25} {best_result['win_rate'] * 100:>13.2f}%  {'N/A':>12}"
    )
    print(
        f"  {'Number of Trades':<25} {best_result['n_trades']:>14}  {'1':>12}"
    )
    print(
        f"  {'Final Capital':<25} ${best_result['final_capital']:>13,.2f}  "
        f"${100_000 * (1 + bnh['total_return']):>11,.2f}"
    )
    print()

    # 6. Generate report
    print(f"[INFO] Writing report -> {REPORT_PATH}")
    report = generate_report(
        raw_df, best_params, best_result, opt_df, bnh, output_path=REPORT_PATH
    )

    # Print first 35 lines of report as preview
    print()
    print("[INFO] Report preview:")
    print("-" * 72)
    for line in report.split("\n")[:35]:
        print(line)
    print("  ...")
    print("-" * 72)
    print()
    print(f"[DONE] Full report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
