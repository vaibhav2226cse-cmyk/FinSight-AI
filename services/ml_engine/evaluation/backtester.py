"""
Quantitative Walk-Forward Backtesting Engine.
Simulates trading decisions based on model predictions with realistic transaction costs,
slippage, execution delay, and generates full equity curve and performance attribution.
"""

from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd


class ModelBacktester:
    """
    Simulates trading strategies driven by predictive model signals.
    """

    def __init__(self, transaction_cost_bps: float = 10.0, slippage_bps: float = 5.0):
        # 1 basis point (bp) = 0.01% = 0.0001
        self.fee_pct = (transaction_cost_bps + slippage_bps) / 100.0  # in percent

    def backtest_directional_strategy(
        self,
        prices: pd.Series,
        predicted_probs: pd.Series,
        buy_threshold: float = 0.52,
        sell_threshold: float = 0.48,
    ) -> Dict[str, Any]:
        """
        Simulates long/cash directional strategy based on predicted upward probabilities.
        Trades are entered at the close of t and held until signal flips.
        """
        aligned = pd.concat([prices.rename("price"), predicted_probs.rename("prob")], axis=1).dropna()
        if len(aligned) < 20:
            return {"error": "Insufficient data for backtest"}

        prices_arr = aligned["price"].values
        probs_arr = aligned["prob"].values
        dates = aligned.index

        n = len(aligned)
        positions = np.zeros(n)  # 1 = Long, 0 = Cash

        # Position signals:
        # If prob >= buy_threshold: Long (1)
        # If prob <= sell_threshold: Cash (0)
        # Else: keep previous position
        curr_pos = 0
        for i in range(n):
            if probs_arr[i] >= buy_threshold:
                curr_pos = 1
            elif probs_arr[i] <= sell_threshold:
                curr_pos = 0
            positions[i] = curr_pos

        # Daily returns of the underlying asset
        asset_daily_ret = np.zeros(n)
        asset_daily_ret[1:] = (prices_arr[1:] / prices_arr[:-1]) - 1.0

        # Strategy returns: position held yesterday * today's return
        strategy_ret = np.zeros(n)
        strategy_ret[1:] = positions[:-1] * asset_daily_ret[1:]

        # Transaction costs incurred when position changes
        trades = np.abs(np.diff(positions, prepend=0))
        fees = trades * (self.fee_pct / 100.0)
        net_strategy_ret = strategy_ret - fees

        # Cumulative equity curves (starting at 100.0)
        cum_strategy = 100.0 * np.cumprod(1.0 + net_strategy_ret)
        cum_benchmark = 100.0 * np.cumprod(1.0 + asset_daily_ret)

        # Performance metrics
        total_strategy_ret = float((cum_strategy[-1] / cum_strategy[0] - 1.0) * 100.0)
        total_benchmark_ret = float((cum_benchmark[-1] / cum_benchmark[0] - 1.0) * 100.0)

        # Annualized metrics
        years = n / 252.0
        cagr_strat = float(((cum_strategy[-1] / 100.0) ** (1.0 / max(years, 0.1)) - 1.0) * 100.0)
        cagr_bench = float(((cum_benchmark[-1] / 100.0) ** (1.0 / max(years, 0.1)) - 1.0) * 100.0)

        # Drawdowns
        strat_peaks = np.maximum.accumulate(cum_strategy)
        strat_dd = (cum_strategy - strat_peaks) / strat_peaks * 100.0
        max_dd_strat = float(np.min(strat_dd))

        bench_peaks = np.maximum.accumulate(cum_benchmark)
        bench_dd = (cum_benchmark - bench_peaks) / bench_peaks * 100.0
        max_dd_bench = float(np.min(bench_dd))

        # Sharpe
        std_strat = np.std(net_strategy_ret)
        sharpe_strat = float(np.sqrt(252) * np.mean(net_strategy_ret) / (std_strat + 1e-12)) if std_strat > 0 else 0.0

        # Win rate
        active_days = net_strategy_ret[1:][positions[:-1] == 1]
        winning_days = active_days[active_days > 0]
        win_rate = float(len(winning_days) / len(active_days) * 100.0) if len(active_days) > 0 else 0.0

        total_trades = int(np.sum(trades) / 2)  # Entry + Exit = 1 round trip

        return {
            "summary": {
                "total_return_strategy_pct": total_strategy_ret,
                "total_return_benchmark_pct": total_benchmark_ret,
                "cagr_strategy_pct": cagr_strat,
                "cagr_benchmark_pct": cagr_bench,
                "max_drawdown_strategy_pct": max_dd_strat,
                "max_drawdown_benchmark_pct": max_dd_bench,
                "sharpe_ratio": sharpe_strat,
                "win_rate_pct": win_rate,
                "total_trades_count": total_trades,
                "sample_days": n,
            },
            "equity_curve": pd.DataFrame({
                "strategy": cum_strategy,
                "benchmark": cum_benchmark,
                "drawdown": strat_dd,
            }, index=dates),
        }
