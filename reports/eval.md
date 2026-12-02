# LiquidationAI Honest Model Evaluation Report

- **Dataset Source**: `sqlite:market_history.db`
- **Rows**: `285600` | **Symbols**: `100` | **Days**: `29.74`
- **Class Counts**: NEUTRAL=`266343`, SHORT_SQUEEZE=`9817`, LONG_SQUEEZE=`9440`
- **Train / Holdout Split**: `228476` / `57120` (chronological, embargo=`4` bars)
- **Headline Metric**: `macro_squeeze_pr_auc`
- **Model Kept Gate (`ML PR-AUC > Rule PR-AUC`)**: `KEPT` — Calibrated ML squeeze PR-AUC (0.0857) > Rule-based (0.0397)

## Model vs Baselines (Chronological Holdout)

| Model | Squeeze PR-AUC | Macro PR-AUC | Macro F1 | Log Loss | FPR | Secondary Acc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Calibrated ML (Isotonic)** | 0.0857 | 0.3839 | 0.3227 | 0.2490 | 0.0000 | 0.9379 |
| Rule-Based Baseline | 0.0397 | 0.3429 | 0.3491 | 0.7109 | 0.0268 | 0.9152 |
| Always Neutral Baseline | 0.0311 | 0.3333 | 0.3227 | 0.8579 | 0.0000 | 0.9379 |

## Per-Class Holdout Metrics (Calibrated ML)

| Class | Support | Precision | Recall | F1 | PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| NEUTRAL | 53573 | 0.9379 | 1.0000 | 0.9680 | 0.9803 |
| SHORT_SQUEEZE | 2086 | 0.0000 | 0.0000 | 0.0000 | 0.1063 |
| LONG_SQUEEZE | 1461 | 0.0000 | 0.0000 | 0.0000 | 0.0650 |

## Confusion Matrix (Rows = Actual, Cols = Predicted)

| Actual \ Pred | NEUTRAL | SHORT_SQUEEZE | LONG_SQUEEZE |
| --- | ---: | ---: | ---: |
| NEUTRAL | 53573 | 0 | 0 |
| SHORT_SQUEEZE | 2086 | 0 | 0 |
| LONG_SQUEEZE | 1461 | 0 | 0 |

## 5-Fold Purged Walk-Forward Cross-Validation

| Fold | Train | Val | Neutral Pos | Short Pos | Long Pos | Short PR-AUC | Long PR-AUC | Squeeze PR-AUC | Macro F1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 47596 | 47600 | 44765 | 1348 | 1487 | 0.0587 | 0.0516 | 0.0552 | 0.3440 |
| 2 | 95196 | 47600 | 43869 | 1733 | 1998 | 0.0641 | 0.0799 | 0.0720 | 0.3367 |
| 3 | 142796 | 47600 | 44291 | 1596 | 1713 | 0.0666 | 0.0772 | 0.0719 | 0.3340 |
| 4 | 190396 | 47600 | 44128 | 1790 | 1682 | 0.0606 | 0.0815 | 0.0711 | 0.3290 |
| 5 | 237996 | 47600 | 44811 | 1781 | 1008 | 0.1025 | 0.0500 | 0.0762 | 0.3526 |

## Calibration Reliability Table (Isotonic, Squeeze Events Combined — ECE: `0.0180`)

| Predicted Bin | Count | Mean Pred Prob | Empirical Positive Rate | Abs Gap |
| --- | ---: | ---: | ---: | ---: |
| 0.0-0.1 | 45473 | 0.0476 | 0.0359 | 0.0117 |
| 0.1-0.2 | 11479 | 0.1200 | 0.1596 | 0.0396 |
| 0.2-0.3 | 163 | 0.2260 | 0.4785 | 0.2526 |
| 0.3-0.4 | 5 | 0.3119 | 1.0000 | 0.6881 |
| 0.4-0.5 | 0 | N/A | N/A | N/A |
| 0.5-0.6 | 0 | N/A | N/A | N/A |
| 0.6-0.7 | 0 | N/A | N/A | N/A |
| 0.7-0.8 | 0 | N/A | N/A | N/A |
| 0.8-0.9 | 0 | N/A | N/A | N/A |
| 0.9-1.0 | 0 | N/A | N/A | N/A |
