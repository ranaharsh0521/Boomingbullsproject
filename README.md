# LiquidationAI — Multi-Exchange Squeeze & Risk Radar

A real-time crypto derivatives telemetry, all-symbol perpetual scanner, calibrated ML squeeze-probability, and liquidation-cluster intelligence platform built with **FastAPI**, **React + TypeScript + TradingView Lightweight Charts**, **scikit-learn**, **Redis / Upstash**, and **SQLite / Supabase**.

---

## Architecture Diagram

```mermaid
flowchart LR
    EX["Binance / Bybit / OKX\nREST + WS !forceOrder@arr"] --> COL["24/7 Collector & Scanner\n(Rate-limited 80% weight,\nSemaphore 20 OI, Top-100 L/S)"]
    COL --> DB[("SQLite WAL / Supabase\n15m History + Checkpoints")]
    COL --> WIN[("Redis / Memory\nSliding 1h Windows + 15m Liqs")]
    WIN --> QUANT["Quant & ML Engine\nRule Score + Isotonic VotingEnsemble\n(RF + HGB) + IsolationForest + KMeans"]
    DB --> TRAIN["Offline Training & Backtest\nml_training/train.py + backtest/run.py"]
    TRAIN --> EVAL["reports/eval.md\nreports/backtest.md + chart"]
    QUANT --> API["FastAPI + /ws/live\n/api/signals & /api/metrics/validation"]
    QUANT -->|Score >= 90 & Cooldown| TG["Gemini AI Briefing\n+ Telegram / Discord Alerts"]
    API --> UI["React + TradingView UI\nAll-Symbol Screener + Heatmaps"]
```

---

## How Scoring Works

1. **Deterministic Rule Engine ([backend/quant_engine.py](backend/quant_engine.py))**:
   - **Coiled OI Surge (`0` to `+35`)**: `+35` if 1h OI change `> +2.5%` while price change `|Δ| < 1.2%`; `+18` if 1h OI change `> +1.0%`.
   - **Crowded Funding Bias (`0` to `+35`)**: `+35` (`SHORT_SQUEEZE`) if annualized funding `< -25% APR`; `+35` (`LONG_SQUEEZE`) if funding `> +35% APR`; otherwise bias follows liquidation imbalance.
   - **Aligned Liquidation Cascade (`0` to `+30`)**: `+30` when 15m total liquidations `> $50,000` and `|liq_imbalance_ratio| > 0.65` in the squeeze direction.
   - Scores `< 45` are classified `NEUTRAL`.
2. **Causal Confirmation & Backtest Composite Score ([backtest/run.py](backtest/run.py))**:
   - Combines rule score (`0..100`) with causal derivatives confirmation (`oi_change_zscore`, `funding_zscore`, `volume_spike_ratio`, `long_short_ratio` using `<= t` data only), capped at `100`.
3. **Calibrated ML Probability Ensemble ([ml_training/train.py](ml_training/train.py), [backend/ml_engine.py](backend/ml_engine.py))**:
   - `VotingClassifier` (`RandomForestClassifier` + `HistGradientBoostingClassifier`) wrapped in `CalibratedClassifierCV(..., method="isotonic")` trained on 15 causal features (including `cap_group` and causal `[t-95..t]` rolling per-symbol z-scores).
   - **Keep-vs-Discard Gate**: ML weights are only served if calibrated holdout `macro_squeeze_pr_auc` strictly exceeds the rule-based baseline; otherwise `SqueezeMLEngine` falls back deterministically.
4. **Telegram Alert Gate**:
   - Telegram alerts are dispatched only when `score >= 90` (selected from the historical backtest below) and Redis/store cooldown (`can_send_ai_alert`) allows.

---

## Exact Label Definition (`ml_training/dataset.py`)

Features $X_t$ strictly use observations at or before bar $t$ (no future lookahead; causal rolling z-scores over `[t-95..t]`). Labels $y_t$ come strictly from the future 1h window `[t+1 .. t+4]` (`4 × 15m` bars via per-symbol `shift(-1..-4)`):

$$\text{thresh}_t = \max\left(2.0\%,\; 2 \times \text{ATR\%}_t\right)$$

- **`SHORT_SQUEEZE` (1)**: $\max_{k=1..4}\frac{P_{t+k} - P_t}{P_t} \ge \text{thresh}_t$ (and $\sum_{k=1..4} \text{short\_liq}_{t+k} > 0$ when liquidation telemetry is present).
- **`LONG_SQUEEZE` (2)**: $\min_{k=1..4}\frac{P_{t+k} - P_t}{P_t} \le -\text{thresh}_t$ (and $\sum_{k=1..4} \text{long\_liq}_{t+k} > 0$ when liquidation telemetry is present).
- **`NEUTRAL` (0)**: Otherwise (trailing $N=4$ bars per symbol dropped; purged walk-forward CV with `embargo = 4` across 5 chronological folds).

---

## Honest Evaluation Results (`reports/eval.md`)

Evaluated on **285,600** 15m bars across **100** perpetual symbols over **29.74 days** (`NEUTRAL = 266,343`, `SHORT_SQUEEZE = 9,817`, `LONG_SQUEEZE = 9,440`; chronological 80/20 split with `embargo = 4`). Headline metric: **`macro_squeeze_pr_auc`** (not accuracy).

| Model | Squeeze PR-AUC | Macro PR-AUC | Macro F1 | Log Loss | FPR | Secondary Acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Calibrated ML (Isotonic)** | **0.0857** | **0.3839** | 0.3227 | **0.2490** | 0.0000 | 0.9379 |
| Rule-Based Baseline | 0.0397 | 0.3429 | 0.3491 | 0.7109 | 0.0268 | 0.9152 |
| Always Neutral Baseline | 0.0311 | 0.3333 | 0.3227 | 0.8579 | 0.0000 | 0.9379 |

- **Gate Result**: `KEPT` — Calibrated ML Squeeze PR-AUC (`0.0857`) beats Rule-Based (`0.0397`) and Always Neutral (`0.0311`), with Isotonic Calibration ECE = `0.0180`.
- **5-Fold Purged Walk-Forward Squeeze PR-AUC**: Fold 1: `0.0552` (`1348` short / `1487` long), Fold 2: `0.0720` (`1733`/`1998`), Fold 3: `0.0719` (`1596`/`1713`), Fold 4: `0.0711` (`1790`/`1682`), Fold 5: `0.0762` (`1781`/`1008`).

See full tables, confusion matrix, and 10-bin reliability table in [reports/eval.md](reports/eval.md) and `GET /api/metrics/validation`.

---

## Historical Backtest Results (`reports/backtest.md`)

Simulated over **285,600** bars (`100` symbols, `29.74` days) with **0.04% taker fee per side + 0.05% slippage** (`0.13%` round-trip cost), **60m per-symbol cooldown**, and **1h (`4 × 15m`) horizon**:

| Threshold | Alerts | Precision (>=1.5% 1h) | Avg 1h Move | Avg Net Move | Worst Adverse | Avg Adverse | Profit Factor | Max Drawdown | Net Win Rate |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| >= 60 | 2205 | 25.94% | -0.0136% | -0.1436% | -50.88% | -1.1218% | 0.8741 | 99.48% | 43.13% |
| >= 70 | 1377 | 28.40% | -0.0122% | -0.1422% | -50.88% | -1.2387% | 0.8862 | 98.89% | 43.50% |
| >= 80 | 956 | 28.56% | +0.1018% | -0.0282% | -42.33% | -1.1386% | 0.9762 | 88.97% | 44.25% |
| **>= 90** | **393** | **28.50%** | **+0.2220%** | **+0.0920%** | -42.33% | -0.8944% | **1.0962** | **68.79%** | **47.33%** |

- **Chosen Telegram Alert Threshold**: **`90`** (the only threshold with positive net expectancy and Profit Factor `> 1.0` net of taker fees and slippage).
- Chart: [reports/backtest_chart.svg](reports/backtest_chart.svg)

---

## Honest Limitations

1. **Rare Event Base Rate & Low Precision**: True `>= 2%` (or `2× ATR`) 1h squeezes occur in only ~6.7% of 15m bars combined (~3.4% per direction). Even at threshold `>= 90`, precision for a `>= 1.5%` 1h move is **28.50%**, meaning ~71.5% of alerts do not reach `1.5%` within 1 hour.
2. **Historical Liquidation Stream Blind Spot**: Exchange REST endpoints (`openInterestHist`, Bybit `open-interest`) do not return historical 15m forced-liquidation USD sums. Those sums (`long_liq_15m`, `short_liq_15m`) are only populated in real time via the live WebSocket (`!forceOrder@arr`) once `collect_forever.py` runs continuously.
3. **Heavy Tail Adverse Excursions & Drawdowns**: Backtest max adverse 1h excursion reached `-42.33%` (unhedged altcoin volatility) and compounded un-stopped drawdown at threshold `90` was `68.79%`. No position sizing or stop-loss engine is modeled — this tool is telemetry/research software, **not financial advice**.
4. **Exchange Geo-Blocks & Rate Limits**: Binance Futures (`fapi.binance.com`) may time out or return HTTP `451/403` in restricted regions; `collect_forever.py` and `DEPLOY.md` support switching to Bybit/OKX via `EXCHANGE_PROVIDER` and `*_BASE_URL`.
5. **Calibrated Argmax Conservation**: Because isotonic calibration reflects the ~3% true positive prior per squeeze direction, raw `predict()` class labels default to `NEUTRAL` unless probabilities are ranked/thresholded against historical baselines.

---

## Quickstart & Deployment

```powershell
# 1. Install backend dependencies
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe -r backend\requirements.txt

# 2. Configure environment variables (never commit .env)
copy backend\.env.example backend\.env

# 3. Backfill 30d history (100 symbols), train, and backtest
.\.venv\Scripts\python.exe ml_training\collect_forever.py --backfill-top 100 --days 30
.\.venv\Scripts\python.exe ml_training\train.py --db data\market_history.db
.\.venv\Scripts\python.exe backtest\run.py --db data\market_history.db

# 4. Run tests & frontend build
.\.venv\Scripts\python.exe scripts\check_secrets.py
.\.venv\Scripts\python.exe -m pytest -v
cd frontend && npm install && npm run build
```

For production deployment with Docker Compose healthchecks, persistent volumes, and **Oracle Cloud Always Free Ubuntu VM** instructions (including HTTP 451/403 Bybit/OKX failover flags), see **[DEPLOY.md](DEPLOY.md)**.
