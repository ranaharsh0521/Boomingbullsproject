"""Live outcome validation and honest offline evaluation (PR-AUC, baselines, isotonic calibration)."""

from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

LABEL_CLASSES: List[str] = ["NEUTRAL", "SHORT_SQUEEZE", "LONG_SQUEEZE"]
DEFAULT_EVAL_REPORT_PATH = PROJECT_ROOT / "reports" / "eval.md"


def compute_live_validation_metrics(events: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Computes precision, win rate, and false-positive rate from logged squeeze_events."""
    total_events = len(events)
    resolved = [
        row
        for row in events
        if row.get("outcome_pct") is not None and row.get("price_after_1h") is not None
    ]
    resolved_count = len(resolved)
    pending_count = total_events - resolved_count

    if resolved_count == 0:
        return {
            "total_events": total_events,
            "resolved_1h": 0,
            "pending_1h": pending_count,
            "wins": 0,
            "false_positives": 0,
            "win_rate_pct": 0.0,
            "false_positive_rate_pct": 0.0,
            "avg_outcome_pct": 0.0,
        }

    outcomes = [float(row["outcome_pct"]) for row in resolved]
    wins = sum(1 for pct in outcomes if pct > 0.0)
    false_positives = resolved_count - wins

    return {
        "total_events": total_events,
        "resolved_1h": resolved_count,
        "pending_1h": pending_count,
        "wins": wins,
        "false_positives": false_positives,
        "win_rate_pct": round((wins / resolved_count) * 100.0, 2),
        "false_positive_rate_pct": round((false_positives / resolved_count) * 100.0, 2),
        "avg_outcome_pct": round(sum(outcomes) / resolved_count, 2),
    }


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    label_classes: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Computes per-class Precision/Recall/F1/PR-AUC, confusion matrix, and macro PR-AUC."""
    classes = label_classes or LABEL_CLASSES
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)
    prob_arr = np.asarray(y_prob, dtype=float)

    report = classification_report(
        y_true_arr,
        y_pred_arr,
        labels=[0, 1, 2],
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1, 2])

    per_class: Dict[str, Dict[str, Any]] = {}
    pr_aucs_all: List[float] = []
    pr_aucs_squeeze: List[float] = []

    for idx, cls_name in enumerate(classes):
        y_bin = (y_true_arr == idx).astype(int)
        pos_count = int(y_bin.sum())
        pr_auc: Optional[float]
        if pos_count > 0:
            pr_auc = round(float(average_precision_score(y_bin, prob_arr[:, idx])), 4)
            pr_aucs_all.append(pr_auc)
            if idx in (1, 2):
                pr_aucs_squeeze.append(pr_auc)
        else:
            pr_auc = None

        per_class[cls_name] = {
            "support": pos_count,
            "precision": round(float(report[cls_name]["precision"]), 4),
            "recall": round(float(report[cls_name]["recall"]), 4),
            "f1": round(float(report[cls_name]["f1-score"]), 4),
            "pr_auc": pr_auc,
        }

    neutral_total = int(cm[0].sum())
    squeeze_fp = int(cm[0, 1] + cm[0, 2])
    fpr = (squeeze_fp / neutral_total) if neutral_total > 0 else 0.0
    clipped_prob = np.clip(prob_arr, 1e-6, 1.0 - 1e-6)
    clipped_prob = clipped_prob / clipped_prob.sum(axis=1, keepdims=True)

    return {
        "macro_squeeze_pr_auc": round(float(np.mean(pr_aucs_squeeze)), 4) if pr_aucs_squeeze else None,
        "macro_pr_auc": round(float(np.mean(pr_aucs_all)), 4) if pr_aucs_all else None,
        "macro_f1": round(float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)), 4),
        "log_loss": round(float(log_loss(y_true_arr, clipped_prob, labels=[0, 1, 2])), 4),
        "false_positive_rate": round(float(fpr), 4),
        "secondary_accuracy": round(float(accuracy_score(y_true_arr, y_pred_arr)), 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def score_rule_based_dataframe(X_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Applies SqueezeDetectorEngine rule logic deterministically to feature DataFrame rows."""
    n = len(X_df)
    if n == 0:
        return np.array([], dtype=int), np.zeros((0, 3), dtype=float), np.array([], dtype=float)

    oi_chg = X_df["oi_change_pct"].to_numpy(dtype=float)
    px_chg = X_df["price_change_15m_pct"].to_numpy(dtype=float)
    funding = X_df["funding_annualized"].to_numpy(dtype=float)
    liq_imb = X_df["liq_imbalance_ratio"].to_numpy(dtype=float)
    total_liq = np.expm1(np.maximum(X_df["total_liq_15m_log"].to_numpy(dtype=float), 0.0))

    scores = np.zeros(n, dtype=float)
    scores += np.where((oi_chg > 2.5) & (np.abs(px_chg) < 1.2), 35.0, np.where(oi_chg > 1.0, 18.0, 0.0))

    is_short_crowded = funding < -25.0
    is_long_crowded = (~is_short_crowded) & (funding > 35.0)
    scores += np.where(is_short_crowded | is_long_crowded, 35.0, 0.0)

    # Bias follows SqueezeDetectorEngine: negative funding -> SHORT, positive -> LONG, else liq imbalance sign
    short_bias = np.where(
        is_short_crowded,
        True,
        np.where(is_long_crowded, False, liq_imb >= 0.0),
    )

    cascade_aligned = ((short_bias & (liq_imb > 0.65)) | ((~short_bias) & (liq_imb < -0.65))) & (
        total_liq > 50_000.0
    )
    scores += np.where(cascade_aligned, 30.0, 0.0)
    scores = np.clip(scores, 0.0, 100.0)

    y_pred = np.where(scores < 45.0, 0, np.where(short_bias, 1, 2)).astype(int)

    # Continuous probability-like ranking score for PR-AUC (preserves ordering even below 45 threshold)
    p_dir = np.clip(scores / 100.0, 0.0, 1.0)
    # Use directional tilt as tiny tiebreaker when score == 0 so rule baseline gives deterministic scores
    p_short = np.where(short_bias, np.maximum(p_dir, np.clip((-funding / 200.0), 0.0, 0.15)), 0.0)
    p_long = np.where(~short_bias, np.maximum(p_dir, np.clip((funding / 200.0), 0.0, 0.15)), 0.0)
    p_neutral = np.clip(1.0 - (p_short + p_long), 0.0, 1.0)
    y_prob = np.column_stack([p_neutral, p_short, p_long])
    return y_pred, y_prob, scores


def evaluate_always_neutral_baseline(y_true: np.ndarray) -> Dict[str, Any]:
    n = len(y_true)
    y_pred = np.zeros(n, dtype=int)
    y_prob = np.zeros((n, 3), dtype=float)
    y_prob[:, 0] = 1.0
    return evaluate_predictions(y_true, y_pred, y_prob)


def evaluate_rule_based_baseline(X_df: pd.DataFrame, y_true: np.ndarray) -> Dict[str, Any]:
    y_pred, y_prob, _ = score_rule_based_dataframe(X_df)
    return evaluate_predictions(y_true, y_pred, y_prob)


def compute_reliability_table(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> Dict[str, Any]:
    """Computes squeeze calibration reliability table and Expected Calibration Error (ECE)."""
    y_squeeze = (np.asarray(y_true, dtype=int) != 0).astype(float)
    p_squeeze = np.clip(np.asarray(y_prob, dtype=float)[:, 1] + np.asarray(y_prob, dtype=float)[:, 2], 0.0, 1.0)
    n = len(y_squeeze)
    bins: List[Dict[str, Any]] = []
    ece = 0.0

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        if i == n_bins - 1:
            mask = (p_squeeze >= lo) & (p_squeeze <= hi)
        else:
            mask = (p_squeeze >= lo) & (p_squeeze < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            bins.append(
                {
                    "bin": f"{lo:.1f}-{hi:.1f}",
                    "count": 0,
                    "mean_pred_prob": None,
                    "empirical_freq": None,
                    "abs_gap": None,
                }
            )
            continue
        mean_p = float(p_squeeze[mask].mean())
        emp_freq = float(y_squeeze[mask].mean())
        gap = abs(mean_p - emp_freq)
        ece += (cnt / max(n, 1)) * gap
        bins.append(
            {
                "bin": f"{lo:.1f}-{hi:.1f}",
                "count": cnt,
                "mean_pred_prob": round(mean_p, 4),
                "empirical_freq": round(emp_freq, 4),
                "abs_gap": round(gap, 4),
            }
        )

    return {"ece": round(float(ece), 4), "bins": bins}


def _fmt(val: Optional[float]) -> str:
    return "N/A" if val is None else f"{val:.4f}"


def render_eval_markdown(metrics: Dict[str, Any]) -> str:
    """Renders honest evaluation summary, baselines, folds, and calibration reliability to Markdown."""
    ds = metrics.get("dataset_summary", {})
    cls_counts = ds.get("class_counts", {})
    baselines = metrics.get("baselines", {})
    always_neutral = baselines.get("always_neutral", {})
    rule_based = baselines.get("rule_based", {})

    lines = [
        "# LiquidationAI Honest Model Evaluation Report",
        "",
        f"- **Dataset Source**: `{metrics.get('dataset_source', 'unknown')}`",
        f"- **Rows**: `{ds.get('rows', 0)}` | **Symbols**: `{ds.get('symbols', 0)}` | **Days**: `{ds.get('days', 0)}`",
        f"- **Class Counts**: NEUTRAL=`{cls_counts.get('NEUTRAL', 0)}`, SHORT_SQUEEZE=`{cls_counts.get('SHORT_SQUEEZE', 0)}`, LONG_SQUEEZE=`{cls_counts.get('LONG_SQUEEZE', 0)}`",
        f"- **Train / Holdout Split**: `{metrics.get('train_samples', 0)}` / `{metrics.get('test_samples', 0)}` (chronological, embargo=`{metrics.get('embargo_steps', 4)}` bars)",
        f"- **Headline Metric**: `{metrics.get('headline_metric', 'macro_squeeze_pr_auc')}`",
        f"- **Model Kept Gate (`ML PR-AUC > Rule PR-AUC`)**: `{'KEPT' if metrics.get('ml_kept') else 'DISCARDED (Rule Fallback Active)'}` — {metrics.get('keep_reason', '')}",
        "",
        "## Model vs Baselines (Chronological Holdout)",
        "",
        "| Model | Squeeze PR-AUC | Macro PR-AUC | Macro F1 | Log Loss | FPR | Secondary Acc |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| **Calibrated ML (Isotonic)** | {_fmt(metrics.get('macro_squeeze_pr_auc'))} | {_fmt(metrics.get('macro_pr_auc'))} | {_fmt(metrics.get('macro_f1'))} | {_fmt(metrics.get('log_loss'))} | {_fmt(metrics.get('false_positive_rate'))} | {_fmt(metrics.get('secondary_accuracy'))} |",
        f"| Rule-Based Baseline | {_fmt(rule_based.get('macro_squeeze_pr_auc'))} | {_fmt(rule_based.get('macro_pr_auc'))} | {_fmt(rule_based.get('macro_f1'))} | {_fmt(rule_based.get('log_loss'))} | {_fmt(rule_based.get('false_positive_rate'))} | {_fmt(rule_based.get('secondary_accuracy'))} |",
        f"| Always Neutral Baseline | {_fmt(always_neutral.get('macro_squeeze_pr_auc'))} | {_fmt(always_neutral.get('macro_pr_auc'))} | {_fmt(always_neutral.get('macro_f1'))} | {_fmt(always_neutral.get('log_loss'))} | {_fmt(always_neutral.get('false_positive_rate'))} | {_fmt(always_neutral.get('secondary_accuracy'))} |",
        "",
        "## Per-Class Holdout Metrics (Calibrated ML)",
        "",
        "| Class | Support | Precision | Recall | F1 | PR-AUC |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cls_name in LABEL_CLASSES:
        row = metrics.get("per_class", {}).get(cls_name, {})
        lines.append(
            f"| {cls_name} | {row.get('support', 0)} | {_fmt(row.get('precision'))} | {_fmt(row.get('recall'))} | {_fmt(row.get('f1'))} | {_fmt(row.get('pr_auc'))} |"
        )

    cm = metrics.get("confusion_matrix", [[0, 0, 0], [0, 0, 0], [0, 0, 0]])
    lines.extend(
        [
            "",
            "## Confusion Matrix (Rows = Actual, Cols = Predicted)",
            "",
            "| Actual \\ Pred | NEUTRAL | SHORT_SQUEEZE | LONG_SQUEEZE |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for cls_name, cm_row in zip(LABEL_CLASSES, cm):
        lines.append(f"| {cls_name} | {cm_row[0]} | {cm_row[1]} | {cm_row[2]} |")

    lines.extend(
        [
            "",
            "## 5-Fold Purged Walk-Forward Cross-Validation",
            "",
            "| Fold | Train | Val | Neutral Pos | Short Pos | Long Pos | Short PR-AUC | Long PR-AUC | Squeeze PR-AUC | Macro F1 |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for f in metrics.get("walk_forward_folds", []):
        lines.append(
            f"| {f['fold']} | {f['train_size']} | {f['val_size']} | {f.get('positives_neutral', 0)} | "
            f"{f.get('positives_short', 0)} | {f.get('positives_long', 0)} | "
            f"{_fmt(f.get('short_pr_auc'))} | {_fmt(f.get('long_pr_auc'))} | "
            f"{_fmt(f.get('macro_squeeze_pr_auc'))} | {_fmt(f.get('macro_f1'))} |"
        )

    rel = metrics.get("reliability_table", {})
    lines.extend(
        [
            "",
            f"## Calibration Reliability Table (Isotonic, Squeeze Events Combined — ECE: `{_fmt(rel.get('ece'))}`)",
            "",
            "| Predicted Bin | Count | Mean Pred Prob | Empirical Positive Rate | Abs Gap |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for b in rel.get("bins", []):
        lines.append(
            f"| {b['bin']} | {b['count']} | {_fmt(b.get('mean_pred_prob'))} | {_fmt(b.get('empirical_freq'))} | {_fmt(b.get('abs_gap'))} |"
        )
    lines.append("")
    return "\n".join(lines)
