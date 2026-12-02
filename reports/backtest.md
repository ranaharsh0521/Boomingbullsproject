# LiquidationAI Historical Backtest Report

- **Dataset**: `sqlite:market_history.db` (`285600` bars across `100` symbols, `29.74` days)
- **Execution Assumptions**: 1h forward window (`4 x 15m`), taker fee `0.04%` per side + `0.05%` slippage (`0.13%` round-trip cost), `60m` per-symbol cooldown
- **Precision Target**: Move in predicted direction `>= 1.5%` within 1h
- **Recommended Alert Threshold (Selected from Backtest)**: **`90`**

## Composite Squeeze Score Backtest (`thresholds = 60 / 70 / 80 / 90`)

| Threshold | Alerts | Precision (>=1.5% 1h) | Avg 1h Move | Avg Net Move | Worst Adverse | Avg Adverse | Profit Factor | Max Drawdown | Net Win Rate |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| >= 60 | 2205 | 25.94% | -0.0136 | -0.1436 | -50.8797 | -1.1218 | 0.8741 | 99.48% | 43.13% |
| >= 70 | 1377 | 28.40% | -0.0122 | -0.1422 | -50.8797 | -1.2387 | 0.8862 | 98.89% | 43.50% |
| >= 80 | 956 | 28.56% | 0.1018 | -0.0282 | -42.3294 | -1.1386 | 0.9762 | 88.97% | 44.25% |
| >= 90 | 393 | 28.50% | 0.2220 | 0.0920 | -42.3294 | -0.8944 | 1.0962 | 68.79% | 47.33% |

## Rule-Only Baseline Comparison (`SqueezeDetectorEngine` without live WS liquidations)

_Note: Historical REST backfill lacks real-time WebSocket liquidation cascade sums (`total_liq_15m = 0`), so rule-only scores cap at 70 (`+35 OI + 35 Funding`) and legitimately yield 0 alerts at >= 80/90._

| Threshold | Alerts | Precision (>=1.5% 1h) | Avg 1h Move | Profit Factor | Max Drawdown |
| ---: | ---: | ---: | ---: | ---: | ---: |
| >= 60 | 1006 | 27.04% | 0.0486 | 0.9285 | 92.68% |
| >= 70 | 1006 | 27.04% | 0.0486 | 0.9285 | 92.68% |
| >= 80 | 0 | N/A | N/A | N/A | N/A |
| >= 90 | 0 | N/A | N/A | N/A | N/A |

## Equity & Precision Chart

![Backtest Chart](./backtest_chart.svg)
