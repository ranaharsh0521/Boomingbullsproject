"""Unit tests for the historical backtester (cooldown, fees/slippage, drawdown, chart)."""

import pandas as pd

from backtest.run import (
    COOLDOWN_SECONDS,
    prepare_backtest_frame,
    render_backtest_svg,
    run_backtest,
    simulate_threshold_backtest,
)


def test_backtest_cooldown_fees_slippage_and_drawdown(tmp_path):
    # Synthetic deterministic 15m bars for BTCUSDT (2 SHORT_SQUEEZE alerts 30m apart -> cooldown keeps only 1st)
    # and ETHUSDT (1 LONG_SQUEEZE alert).
    rows = []
    base_ts = 1_700_000_000
    for i in range(14):
        ts = base_ts + i * 900
        # Trigger conditions on i==4 (BTCUSDT +3.0% squeeze over next 1h) and i==5 (within 1h cooldown!)
        btc_px = 100.0
        if i in (6, 7, 8):
            btc_px = 102.0  # +2.0% move within 1h of i==4 (>= 1.5% precision hit)
        elif i >= 9:
            btc_px = 100.0

        rows.append(
            {
                "symbol": "BTCUSDT",
                "ts_bucket": ts,
                "created_at": pd.Timestamp(ts, unit="s", tz="UTC").isoformat(),
                "price": btc_px,
                "open_interest_usd": 500_000_000.0,
                "oi_change_pct": 4.0 if i in (4, 5) else 0.2,
                "funding_annualized": -55.0 if i in (4, 5) else 5.0,
                "long_short_ratio": 0.7 if i in (4, 5) else 1.0,
                "volume_spike_ratio": 2.2 if i in (4, 5) else 1.0,
                "price_change_15m_pct": 0.2,
                "long_liq_15m": 0.0,
                "short_liq_15m": 0.0,
            }
        )

    bt_df = prepare_backtest_frame(pd.DataFrame(rows), horizon_steps=4)
    # Manually set explicit deterministic scores to verify cooldown + cost arithmetic
    bt_df["score"] = 0.0
    bt_df.loc[bt_df["ts_bucket"] == base_ts + 4 * 900, "score"] = 85.0
    bt_df.loc[bt_df["ts_bucket"] == base_ts + 5 * 900, "score"] = 90.0  # within 15m -> suppressed by 1h cooldown
    bt_df["direction"] = 1

    metrics, equity = simulate_threshold_backtest(
        bt_df,
        threshold=80,
        cooldown_sec=COOLDOWN_SECONDS,
        taker_fee_per_side_pct=0.04,
        slippage_pct=0.05,
        precision_target_pct=1.5,
    )
    # Only the 1st alert fires; the 2nd (15m later) is blocked by 3600s cooldown
    assert metrics.alert_count == 1
    assert metrics.precision_pct == 100.0
    # Close at i==8 is 102.0 (+2.0% raw), round-trip cost = 2*0.04 + 0.05 = 0.13% -> net +1.87%
    assert abs(metrics.avg_move_pct - 2.0) < 1e-4
    assert abs(metrics.avg_net_move_pct - 1.87) < 1e-4
    assert metrics.max_drawdown_pct == 0.0
    assert len(equity) == 2

    chart = tmp_path / "chart.svg"
    render_backtest_svg([metrics], {80: equity}, out_chart=chart)
    assert chart.exists()
    assert "<svg" in chart.read_text(encoding="utf-8")


def test_run_backtest_end_to_end_csv(tmp_path):
    rows = []
    base_ts = 1_700_000_000
    for i in range(25):
        ts = base_ts + i * 900
        px = 100.0 + (3.0 if i in (8, 9, 10) else 0.0)
        rows.append(
            {
                "symbol": "SOLUSDT",
                "ts_bucket": ts,
                "created_at": pd.Timestamp(ts, unit="s", tz="UTC").isoformat(),
                "price": px,
                "open_interest_usd": 200_000_000.0,
                "oi_change_pct": 4.5 if i in (5, 14) else 0.1,
                "funding_annualized": -60.0 if i == 5 else (65.0 if i == 14 else 5.0),
                "long_short_ratio": 0.7 if i == 5 else (1.5 if i == 14 else 1.0),
                "volume_spike_ratio": 2.4 if i in (5, 14) else 1.0,
                "price_change_15m_pct": 0.2,
                "long_liq_15m": 0.0,
                "short_liq_15m": 0.0,
            }
        )
    csv_path = tmp_path / "hist.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    summary = run_backtest(
        csv_path=csv_path,
        out_report=tmp_path / "backtest.md",
        out_summary=tmp_path / "summary.json",
        out_chart=tmp_path / "chart.svg",
    )
    assert (tmp_path / "backtest.md").exists()
    assert (tmp_path / "summary.json").exists()
    assert (tmp_path / "chart.svg").exists()
    assert [r["threshold"] for r in summary["results"]] == [60, 70, 80, 90]
