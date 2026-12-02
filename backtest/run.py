"""Historical squeeze-alert backtester with taker fees, slippage, 1h cooldown, and chart export."""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sqlite3
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml_training.dataset import LABEL_HORIZON_STEPS, _features_from_labeled_df, label_dataframe_future
from ml_training.evaluate import score_rule_based_dataframe

DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "market_history.db"
DEFAULT_BACKTEST_MD = PROJECT_ROOT / "reports" / "backtest.md"
DEFAULT_BACKTEST_JSON = PROJECT_ROOT / "reports" / "backtest_summary.json"
DEFAULT_BACKTEST_CHART = PROJECT_ROOT / "reports" / "backtest_chart.svg"

THRESHOLDS = [60, 70, 80, 90]
TAKER_FEE_PER_SIDE_PCT = 0.04
SLIPPAGE_PCT = 0.05
COOLDOWN_SECONDS = 3600
PRECISION_TARGET_PCT = 1.5


@dataclass
class BacktestMetrics:
    threshold: int
    alert_count: int
    precision_pct: Optional[float]
    avg_move_pct: Optional[float]
    avg_net_move_pct: Optional[float]
    worst_adverse_move_pct: Optional[float]
    avg_adverse_move_pct: Optional[float]
    profit_factor: Optional[float]
    max_drawdown_pct: Optional[float]
    win_rate_net_pct: Optional[float]


def compute_composite_alert_scores(X_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Computes causal 0..100 composite squeeze score (rule score + derivatives z-score confirmation)."""
    _, _, rule_scores = score_rule_based_dataframe(X_df)
    funding = X_df["funding_annualized"].to_numpy(dtype=float)
    liq_imb = X_df["liq_imbalance_ratio"].to_numpy(dtype=float)
    oi_z = X_df["oi_change_zscore"].to_numpy(dtype=float)
    fund_z = X_df["funding_zscore"].to_numpy(dtype=float)
    vspike = X_df["volume_spike_ratio"].to_numpy(dtype=float)
    lsr = X_df["long_short_ratio"].to_numpy(dtype=float)

    is_short = np.where(funding < -25.0, True, np.where(funding > 35.0, False, liq_imb >= 0.0))
    directions = np.where(is_short, 1, 2)  # 1 = SHORT_SQUEEZE, 2 = LONG_SQUEEZE

    # Causal confirmation components (0..30) available both offline & online
    confirm = np.zeros(len(X_df), dtype=float)
    confirm += np.where(oi_z >= 2.0, 10.0, np.where(oi_z >= 1.2, 5.0, 0.0))
    extreme_fund = np.where(is_short, (funding < -50.0) | (fund_z <= -1.8), (funding > 60.0) | (fund_z >= 1.8))
    confirm += np.where(extreme_fund, 10.0, 0.0)
    crowd_lsr = np.where(is_short, lsr <= 0.85, lsr >= 1.25)
    confirm += np.where((vspike >= 1.8) | crowd_lsr, 10.0, np.where(vspike >= 1.4, 5.0, 0.0))

    composite = np.clip(rule_scores + confirm, 0.0, 100.0)
    return np.round(composite, 1), directions


def prepare_backtest_frame(
    raw_df: pd.DataFrame, horizon_steps: int = LABEL_HORIZON_STEPS
) -> pd.DataFrame:
    """Prepares causal scores + forward 1h price excursion metrics without leakage."""
    work = raw_df.sort_values(["symbol", "created_at"]).reset_index(drop=True).copy()
    if "ts_bucket" not in work.columns:
        work["ts_bucket"] = (
            pd.to_datetime(work["created_at"], utc=True).astype("int64") // 10**9
        )

    # Compute causal z-scores and drop trailing rows without complete 1h future window
    labeled_work, _ = label_dataframe_future(work, horizon_steps=horizon_steps)
    # Re-sort per symbol to compute forward 1h bar excursions cleanly
    labeled_work = labeled_work.sort_values(["symbol", "ts_bucket"]).reset_index(drop=True)

    # Attach exact forward max/min/close over next horizon_steps from raw work per symbol
    grp_raw = work.groupby("symbol", sort=False)
    fp = pd.concat([grp_raw["price"].shift(-s) for s in range(1, horizon_steps + 1)], axis=1)
    valid = fp.notna().all(axis=1)
    future_slice = work.loc[valid, ["symbol", "ts_bucket", "price"]].copy()
    future_slice["future_max_px"] = fp.loc[valid].max(axis=1).to_numpy(dtype=float)
    future_slice["future_min_px"] = fp.loc[valid].min(axis=1).to_numpy(dtype=float)
    future_slice["future_close_px"] = fp.loc[valid].iloc[:, -1].to_numpy(dtype=float)

    merged = pd.merge(
        labeled_work,
        future_slice[["symbol", "ts_bucket", "future_max_px", "future_min_px", "future_close_px"]],
        on=["symbol", "ts_bucket"],
        how="inner",
    )
    merged = merged.sort_values(["created_at", "symbol"]).reset_index(drop=True)

    X_df = _features_from_labeled_df(merged)
    comp_scores, directions = compute_composite_alert_scores(X_df)
    _, _, rule_scores = score_rule_based_dataframe(X_df)
    merged["score"] = comp_scores
    merged["rule_score"] = rule_scores
    merged["direction"] = directions  # 1 = SHORT_SQUEEZE, 2 = LONG_SQUEEZE
    return merged


def simulate_threshold_backtest(
    bt_df: pd.DataFrame,
    threshold: int,
    cooldown_sec: int = COOLDOWN_SECONDS,
    taker_fee_per_side_pct: float = TAKER_FEE_PER_SIDE_PCT,
    slippage_pct: float = SLIPPAGE_PCT,
    precision_target_pct: float = PRECISION_TARGET_PCT,
    score_col: str = "score",
) -> Tuple[BacktestMetrics, List[float]]:
    """Simulates alerts >= threshold in strict chronological order with per-symbol cooldown."""
    round_trip_cost_pct = (2.0 * taker_fee_per_side_pct) + slippage_pct
    candidates = bt_df[bt_df[score_col] >= float(threshold)].sort_values(
        ["ts_bucket", "symbol"]
    )

    last_alert_ts: Dict[str, int] = {}
    raw_moves: List[float] = []
    net_moves: List[float] = []
    max_fav_moves: List[float] = []
    adverse_moves: List[float] = []

    for row in candidates.itertuples(index=False):
        sym = str(row.symbol)
        ts = int(row.ts_bucket)
        prev_ts = last_alert_ts.get(sym)
        if prev_ts is not None and (ts - prev_ts) < cooldown_sec:
            continue
        px = float(row.price)
        if px <= 0:
            continue

        last_alert_ts[sym] = ts
        fmax = float(row.future_max_px)
        fmin = float(row.future_min_px)
        fclose = float(row.future_close_px)

        if int(row.direction) == 1:  # SHORT_SQUEEZE -> long
            move_1h = ((fclose - px) / px) * 100.0
            fav_1h = ((fmax - px) / px) * 100.0
            adv_1h = ((fmin - px) / px) * 100.0
        else:  # LONG_SQUEEZE -> short
            move_1h = ((px - fclose) / px) * 100.0
            fav_1h = ((px - fmin) / px) * 100.0
            adv_1h = ((px - fmax) / px) * 100.0

        raw_moves.append(move_1h)
        net_moves.append(move_1h - round_trip_cost_pct)
        max_fav_moves.append(fav_1h)
        adverse_moves.append(adv_1h)

    n = len(raw_moves)
    if n == 0:
        return (
            BacktestMetrics(
                threshold=threshold,
                alert_count=0,
                precision_pct=None,
                avg_move_pct=None,
                avg_net_move_pct=None,
                worst_adverse_move_pct=None,
                avg_adverse_move_pct=None,
                profit_factor=None,
                max_drawdown_pct=None,
                win_rate_net_pct=None,
            ),
            [100.0],
        )

    precision = (sum(1 for m in max_fav_moves if m >= precision_target_pct) / n) * 100.0
    avg_move = float(np.mean(raw_moves))
    avg_net = float(np.mean(net_moves))
    worst_adv = float(np.min(adverse_moves))
    avg_adv = float(np.mean(adverse_moves))
    win_rate_net = (sum(1 for r in net_moves if r > 0.0) / n) * 100.0

    gross_profit = sum(r for r in net_moves if r > 0.0)
    gross_loss = abs(sum(r for r in net_moves if r < 0.0))
    profit_factor: Optional[float]
    if gross_loss > 0:
        profit_factor = round(gross_profit / gross_loss, 4)
    elif gross_profit > 0:
        profit_factor = 99.0
    else:
        profit_factor = 0.0

    # Chronological compounded equity curve starting at 100.0
    equity = [100.0]
    peak = 100.0
    max_dd = 0.0
    for r in net_moves:
        nxt = max(equity[-1] * (1.0 + (r / 100.0)), 1.0)
        equity.append(nxt)
        if nxt > peak:
            peak = nxt
        dd = ((peak - nxt) / peak) * 100.0 if peak > 0 else 0.0
        if dd > max_dd:
            max_dd = dd

    return (
        BacktestMetrics(
            threshold=threshold,
            alert_count=n,
            precision_pct=round(precision, 2),
            avg_move_pct=round(avg_move, 4),
            avg_net_move_pct=round(avg_net, 4),
            worst_adverse_move_pct=round(worst_adv, 4),
            avg_adverse_move_pct=round(avg_adv, 4),
            profit_factor=profit_factor,
            max_drawdown_pct=round(max_dd, 2),
            win_rate_net_pct=round(win_rate_net, 2),
        ),
        equity,
    )


def choose_recommended_threshold(results: List[BacktestMetrics]) -> int:
    """Selects optimal threshold balancing profit factor, precision, and non-trivial sample size."""
    eligible = [r for r in results if r.alert_count >= 15 and r.profit_factor is not None]
    if not eligible:
        eligible = [r for r in results if r.alert_count > 0 and r.profit_factor is not None]
    if not eligible:
        return 75
    best = max(
        eligible,
        key=lambda r: (
            float(r.profit_factor or 0.0),
            float(r.precision_pct or 0.0),
            r.threshold,
        ),
    )
    return int(best.threshold)


def render_backtest_svg(
    results: List[BacktestMetrics],
    equities: Dict[int, List[float]],
    out_chart: Path = DEFAULT_BACKTEST_CHART,
) -> Path:
    """Writes a dual-panel SVG chart (Precision & Profit Factor bars + Equity curves)."""
    out_chart = Path(out_chart)
    out_chart.parent.mkdir(parents=True, exist_ok=True)
    w, h = 920, 420
    colors = {60: "#38bdf8", 70: "#22c55e", 80: "#f59e0b", 90: "#ef4444"}

    # Left panel: Bar chart of Precision (%) & Alert Count
    bars: List[str] = []
    x0, y_base, bar_area_h = 65, 340, 240
    max_prec = max([r.precision_pct or 0.0 for r in results] + [25.0])
    for idx, r in enumerate(results):
        bx = x0 + idx * 90
        prec = float(r.precision_pct or 0.0)
        bh = int((prec / max(max_prec, 1.0)) * bar_area_h)
        by = y_base - bh
        col = colors.get(r.threshold, "#38bdf8")
        pf_txt = f"{r.profit_factor:.2f}" if r.profit_factor is not None else "N/A"
        bars.append(
            f'<rect x="{bx}" y="{by}" width="52" height="{bh}" rx="4" fill="{col}" opacity="0.88" />'
            f'<text x="{bx + 26}" y="{by - 8}" text-anchor="middle" fill="#e2e8f0" font-size="11">{prec:.1f}%</text>'
            f'<text x="{bx + 26}" y="{y_base + 18}" text-anchor="middle" fill="#cbd5e1" font-size="12">T>={r.threshold}</text>'
            f'<text x="{bx + 26}" y="{y_base + 34}" text-anchor="middle" fill="#94a3b8" font-size="10">n={r.alert_count} | PF={pf_txt}</text>'
        )

    # Right panel: Normalized Equity Curves (start = 100)
    rx0, rw, ry0, rh = 470, 410, 80, 260
    all_vals = [v for eq in equities.values() for v in eq] or [100.0]
    vmin, vmax = min(all_vals), max(all_vals)
    span = max(vmax - vmin, 1.0)
    polylines: List[str] = []
    legend_items: List[str] = []
    for idx, t in enumerate(THRESHOLDS):
        eq = equities.get(t, [100.0])
        col = colors.get(t, "#38bdf8")
        if len(eq) >= 2:
            pts = " ".join(
                f"{rx0 + (i / (len(eq) - 1)) * rw:.1f},{ry0 + rh - ((v - vmin) / span) * rh:.1f}"
                for i, v in enumerate(eq)
            )
            polylines.append(
                f'<polyline fill="none" stroke="{col}" stroke-width="2.2" points="{pts}" />'
            )
        legend_items.append(
            f'<rect x="{rx0 + idx * 98}" y="52" width="10" height="10" fill="{col}" />'
            f'<text x="{rx0 + idx * 98 + 15}" y="61" fill="#cbd5e1" font-size="11">Score>={t}</text>'
        )

    base_y = ry0 + rh - ((100.0 - vmin) / span) * rh
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" style="background:#0b1120;font-family:Inter,Arial,sans-serif">
  <text x="28" y="34" fill="#f8fafc" font-size="17" font-weight="700">LiquidationAI Backtest — Threshold Sweep (Fees 0.04%/side + 0.05% Slippage, 1h Cooldown)</text>
  <text x="65" y="64" fill="#94a3b8" font-size="12">Precision (% moves >= 1.5% within 1h) &amp; Profit Factor</text>
  <line x1="50" y1="{y_base}" x2="425" y2="{y_base}" stroke="#334155" stroke-width="1" />
  {''.join(bars)}
  <text x="{rx0}" y="40" fill="#94a3b8" font-size="12">Compounded Equity Curve (Start = 100.0, Net of Costs)</text>
  {''.join(legend_items)}
  <rect x="{rx0}" y="{ry0}" width="{rw}" height="{rh}" fill="#0f172a" stroke="#1e293b" />
  <line x1="{rx0}" y1="{base_y:.1f}" x2="{rx0 + rw}" y2="{base_y:.1f}" stroke="#475569" stroke-dasharray="4 4" stroke-width="1" />
  {''.join(polylines)}
  <text x="{rx0 + 6}" y="{ry0 + 16}" fill="#64748b" font-size="10">Max {vmax:.1f}</text>
  <text x="{rx0 + 6}" y="{ry0 + rh - 6}" fill="#64748b" font-size="10">Min {vmin:.1f}</text>
</svg>
"""
    out_chart.write_text(svg, encoding="utf-8")
    return out_chart


def _fmt(val: Optional[float], suffix: str = "") -> str:
    return "N/A" if val is None else f"{val:.2f}{suffix}" if suffix == "%" else f"{val:.4f}"


def render_backtest_markdown(
    results: List[BacktestMetrics],
    rule_only_results: List[BacktestMetrics],
    recommended_threshold: int,
    meta: Dict[str, Any],
) -> str:
    round_trip = (2.0 * TAKER_FEE_PER_SIDE_PCT) + SLIPPAGE_PCT
    lines = [
        "# LiquidationAI Historical Backtest Report",
        "",
        f"- **Dataset**: `{meta.get('source', 'sqlite:market_history.db')}` (`{meta.get('rows', 0)}` bars across `{meta.get('symbols', 0)}` symbols, `{meta.get('days', 0)}` days)",
        f"- **Execution Assumptions**: 1h forward window (`4 x 15m`), taker fee `{TAKER_FEE_PER_SIDE_PCT:.2f}%` per side + `{SLIPPAGE_PCT:.2f}%` slippage (`{round_trip:.2f}%` round-trip cost), `{COOLDOWN_SECONDS // 60}m` per-symbol cooldown",
        f"- **Precision Target**: Move in predicted direction `>= {PRECISION_TARGET_PCT:.1f}%` within 1h",
        f"- **Recommended Alert Threshold (Selected from Backtest)**: **`{recommended_threshold}`**",
        "",
        "## Composite Squeeze Score Backtest (`thresholds = 60 / 70 / 80 / 90`)",
        "",
        "| Threshold | Alerts | Precision (>=1.5% 1h) | Avg 1h Move | Avg Net Move | Worst Adverse | Avg Adverse | Profit Factor | Max Drawdown | Net Win Rate |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        lines.append(
            f"| >= {r.threshold} | {r.alert_count} | {_fmt(r.precision_pct, '%')} | {_fmt(r.avg_move_pct)} | "
            f"{_fmt(r.avg_net_move_pct)} | {_fmt(r.worst_adverse_move_pct)} | {_fmt(r.avg_adverse_move_pct)} | "
            f"{_fmt(r.profit_factor)} | {_fmt(r.max_drawdown_pct, '%')} | {_fmt(r.win_rate_net_pct, '%')} |"
        )

    lines.extend(
        [
            "",
            "## Rule-Only Baseline Comparison (`SqueezeDetectorEngine` without live WS liquidations)",
            "",
            "_Note: Historical REST backfill lacks real-time WebSocket liquidation cascade sums (`total_liq_15m = 0`), so rule-only scores cap at 70 (`+35 OI + 35 Funding`) and legitimately yield 0 alerts at >= 80/90._",
            "",
            "| Threshold | Alerts | Precision (>=1.5% 1h) | Avg 1h Move | Profit Factor | Max Drawdown |",
            "| ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in rule_only_results:
        lines.append(
            f"| >= {r.threshold} | {r.alert_count} | {_fmt(r.precision_pct, '%')} | {_fmt(r.avg_move_pct)} | "
            f"{_fmt(r.profit_factor)} | {_fmt(r.max_drawdown_pct, '%')} |"
        )

    lines.extend(
        [
            "",
            "## Equity & Precision Chart",
            "",
            "![Backtest Chart](./backtest_chart.svg)",
            "",
        ]
    )
    return "\n".join(lines)


def run_backtest(
    db_path: Path = DEFAULT_DB_PATH,
    csv_path: Optional[Path] = None,
    out_report: Path = DEFAULT_BACKTEST_MD,
    out_summary: Path = DEFAULT_BACKTEST_JSON,
    out_chart: Path = DEFAULT_BACKTEST_CHART,
) -> Dict[str, Any]:
    """Runs threshold sweep backtest over collected SQLite or CSV history."""
    if csv_path is not None and Path(csv_path).exists():
        raw_df = pd.read_csv(Path(csv_path))
        source = f"csv:{Path(csv_path).name}"
    elif Path(db_path).exists():
        with sqlite3.connect(str(db_path), timeout=30.0) as conn:
            raw_df = pd.read_sql_query(
                "SELECT * FROM market_history_15m ORDER BY created_at ASC, symbol ASC",
                conn,
            )
        source = f"sqlite:{Path(db_path).name}"
    else:
        raise FileNotFoundError(f"No historical dataset found at {db_path}")

    bt_df = prepare_backtest_frame(raw_df)
    ts_series = pd.to_datetime(bt_df["created_at"], utc=True, errors="coerce").dropna()
    days = round(float((ts_series.max() - ts_series.min()).total_seconds() / 86400.0), 2) if len(ts_series) >= 2 else 0.0
    meta = {
        "source": source,
        "rows": int(len(bt_df)),
        "symbols": int(bt_df["symbol"].nunique()) if len(bt_df) else 0,
        "days": days,
    }

    results: List[BacktestMetrics] = []
    rule_only: List[BacktestMetrics] = []
    equities: Dict[int, List[float]] = {}
    for t in THRESHOLDS:
        m, eq = simulate_threshold_backtest(bt_df, threshold=t, score_col="score")
        results.append(m)
        equities[t] = eq
        rm, _ = simulate_threshold_backtest(bt_df, threshold=t, score_col="rule_score")
        rule_only.append(rm)

    recommended = choose_recommended_threshold(results)
    render_backtest_svg(results, equities, out_chart=out_chart)
    md = render_backtest_markdown(results, rule_only, recommended, meta)
    Path(out_report).parent.mkdir(parents=True, exist_ok=True)
    Path(out_report).write_text(md, encoding="utf-8")

    summary = {
        "meta": meta,
        "recommended_threshold": recommended,
        "taker_fee_per_side_pct": TAKER_FEE_PER_SIDE_PCT,
        "slippage_pct": SLIPPAGE_PCT,
        "cooldown_seconds": COOLDOWN_SECONDS,
        "results": [asdict(r) for r in results],
        "rule_only_results": [asdict(r) for r in rule_only],
        "chart_path": str(out_chart),
    }
    Path(out_summary).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Backtest LiquidationAI alerts across thresholds 60/70/80/90.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--csv", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=DEFAULT_BACKTEST_MD)
    parser.add_argument("--summary", type=Path, default=DEFAULT_BACKTEST_JSON)
    parser.add_argument("--chart", type=Path, default=DEFAULT_BACKTEST_CHART)
    args = parser.parse_args()

    run_backtest(
        db_path=args.db,
        csv_path=args.csv,
        out_report=args.report,
        out_summary=args.summary,
        out_chart=args.chart,
    )
    print(Path(args.report).read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
