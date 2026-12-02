"""Train calibrated squeeze probability ensemble, AnomalyDetector, KMeans regimes, and eval report."""

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import KMeans
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    IsolationForest,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from .dataset import (
        FEATURE_COLUMNS,
        LABEL_CLASSES,
        LABEL_HORIZON_STEPS,
        build_synthetic_derivatives_dataset,
        load_dataframe_dataset,
        load_sqlite_dataset,
        print_label_definition,
        purged_walk_forward_splits,
    )
    from .evaluate import (
        DEFAULT_EVAL_REPORT_PATH,
        compute_reliability_table,
        evaluate_always_neutral_baseline,
        evaluate_predictions,
        evaluate_rule_based_baseline,
        render_eval_markdown,
    )
except ImportError:
    from dataset import (
        FEATURE_COLUMNS,
        LABEL_CLASSES,
        LABEL_HORIZON_STEPS,
        build_synthetic_derivatives_dataset,
        load_dataframe_dataset,
        load_sqlite_dataset,
        print_label_definition,
        purged_walk_forward_splits,
    )
    from evaluate import (
        DEFAULT_EVAL_REPORT_PATH,
        compute_reliability_table,
        evaluate_always_neutral_baseline,
        evaluate_predictions,
        evaluate_rule_based_baseline,
        render_eval_markdown,
    )

DEFAULT_MODELS_DIR = Path(__file__).resolve().parent / "models"
DEFAULT_BUNDLE_PATH = DEFAULT_MODELS_DIR / "squeeze_bundle.joblib"
DEFAULT_METRICS_PATH = DEFAULT_MODELS_DIR / "metrics.json"


def _label_kmeans_regimes(kmeans: KMeans, scaler: StandardScaler) -> Dict[int, str]:
    """Maps KMeans cluster IDs to interpretable derivatives market regime names."""
    centroids = scaler.inverse_transform(kmeans.cluster_centers_)
    col_idx = {col: idx for idx, col in enumerate(FEATURE_COLUMNS)}

    cluster_scores: Dict[int, Dict[str, float]] = {}
    for cid, vec in enumerate(centroids):
        cluster_scores[cid] = {
            "funding": float(vec[col_idx["funding_annualized"]]),
            "atr": float(vec[col_idx["atr_pct"]]),
            "liq_log": float(vec[col_idx["total_liq_15m_log"]]),
        }

    mapping: Dict[int, str] = {}
    short_cid = min(cluster_scores, key=lambda c: cluster_scores[c]["funding"])
    mapping[short_cid] = "CROWDED_SHORTS"

    remaining = [c for c in cluster_scores if c not in mapping]
    long_cid = max(remaining, key=lambda c: cluster_scores[c]["funding"])
    mapping[long_cid] = "CROWDED_LONGS"

    remaining = [c for c in cluster_scores if c not in mapping]
    if remaining:
        vol_cid = max(remaining, key=lambda c: cluster_scores[c]["atr"] + cluster_scores[c]["liq_log"])
        mapping[vol_cid] = "CASCADE_VOLATILE"
    for cid in cluster_scores:
        mapping.setdefault(cid, "LOW_VOL_COIL")
    return mapping


def _build_classifier(seed: int) -> VotingClassifier:
    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_leaf=4,
        class_weight="balanced",
        n_jobs=-1,
        random_state=seed,
    )
    hgb = HistGradientBoostingClassifier(
        max_iter=120,
        max_depth=6,
        learning_rate=0.06,
        class_weight="balanced",
        random_state=seed,
    )
    return VotingClassifier(
        estimators=[("rf", rf), ("hgb", hgb)],
        voting="soft",
        weights=[1.0, 1.2],
    )


def _expand_probs(clf: Any, raw_prob: np.ndarray) -> np.ndarray:
    y_prob = np.zeros((len(raw_prob), 3), dtype=float)
    for col_idx, cls_id in enumerate(clf.classes_):
        y_prob[:, int(cls_id)] = raw_prob[:, col_idx]
    return y_prob


def _fit_calibrated_classifier(
    X_train: Any, y_train: np.ndarray, seed: int, embargo: int
) -> CalibratedClassifierCV:
    """Fits isotonic calibration strictly chronologically (TimeSeriesSplit or embargoed prefit)."""
    try:
        tss = TimeSeriesSplit(n_splits=3)
        # Ensure all splits contain same classes as y_train before calling CalibratedClassifierCV
        unique_all = set(np.unique(y_train).tolist())
        all_present = all(set(np.unique(y_train[tr]).tolist()) == unique_all for tr, _ in tss.split(X_train))
        if all_present and len(X_train) >= 120:
            cal = CalibratedClassifierCV(estimator=_build_classifier(seed), method="isotonic", cv=tss)
            cal.fit(X_train, y_train)
            return cal
    except Exception:
        pass

    cal_split = int(len(X_train) * 0.75)
    fit_end = max(1, cal_split - embargo)
    base = _build_classifier(seed)
    base.fit(X_train.iloc[:fit_end], y_train[:fit_end])
    cal = CalibratedClassifierCV(estimator=base, method="isotonic", cv="prefit")
    cal.fit(X_train.iloc[cal_split:], y_train[cal_split:])
    return cal


def train_models(
    csv_path: Optional[Path] = None,
    db_path: Optional[Path] = None,
    bundle_path: Path = DEFAULT_BUNDLE_PATH,
    metrics_path: Path = DEFAULT_METRICS_PATH,
    eval_report_path: Optional[Path] = DEFAULT_EVAL_REPORT_PATH,
    seed: int = 42,
    embargo: int = LABEL_HORIZON_STEPS,
) -> Dict[str, Any]:
    """Trains isotonic-calibrated ensemble, evaluates vs baselines, and enforces PR-AUC keep gate."""
    dataset_summary: Dict[str, Any]
    if db_path is not None and Path(db_path).exists():
        X_df, y, _, dataset_summary = load_sqlite_dataset(Path(db_path), horizon_steps=embargo)
        dataset_source = f"sqlite:{Path(db_path).name}"
    elif csv_path is not None and Path(csv_path).exists():
        import pandas as pd

        raw_df = pd.read_csv(Path(csv_path))
        X_df, y, _, dataset_summary = load_dataframe_dataset(raw_df, horizon_steps=embargo)
        dataset_source = f"csv:{Path(csv_path).name}"
    else:
        X_df, y = build_synthetic_derivatives_dataset(n_samples=3000, seed=seed)
        dataset_source = "synthetic_baseline_v1"
        dataset_summary = {
            "rows": int(len(X_df)),
            "symbols": 0,
            "days": 0.0,
            "class_counts": {cls_name: int((y == idx).sum()) for idx, cls_name in enumerate(LABEL_CLASSES)},
        }

    # 5-fold purged walk-forward validation (embargo = label horizon)
    wf_folds: List[Dict[str, Any]] = []
    for fold_idx, (tr_idx, va_idx) in enumerate(
        purged_walk_forward_splits(len(X_df), n_splits=5, embargo=embargo), start=1
    ):
        fold_clf = _build_classifier(seed)
        fold_clf.fit(X_df.iloc[tr_idx], y[tr_idx])
        va_pred = fold_clf.predict(X_df.iloc[va_idx])
        va_prob = _expand_probs(fold_clf, fold_clf.predict_proba(X_df.iloc[va_idx]))
        fold_eval = evaluate_predictions(y[va_idx], va_pred, va_prob)
        wf_folds.append(
            {
                "fold": fold_idx,
                "train_size": int(len(tr_idx)),
                "val_size": int(len(va_idx)),
                "positives_neutral": int((y[va_idx] == 0).sum()),
                "positives_short": int((y[va_idx] == 1).sum()),
                "positives_long": int((y[va_idx] == 2).sum()),
                "short_pr_auc": fold_eval["per_class"]["SHORT_SQUEEZE"]["pr_auc"],
                "long_pr_auc": fold_eval["per_class"]["LONG_SQUEEZE"]["pr_auc"],
                "macro_squeeze_pr_auc": fold_eval["macro_squeeze_pr_auc"],
                "macro_f1": fold_eval["macro_f1"],
            }
        )

    # Final chronological holdout split with embargo
    split_idx = int(len(X_df) * 0.8)
    train_end = max(1, split_idx - embargo)
    X_train, y_train = X_df.iloc[:train_end], y[:train_end]
    X_test, y_test = X_df.iloc[split_idx:], y[split_idx:]

    calibrated_clf = _fit_calibrated_classifier(X_train, y_train, seed=seed, embargo=embargo)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    anomaly_detector = IsolationForest(
        n_estimators=120,
        contamination=0.08,
        random_state=seed,
    )
    anomaly_detector.fit(X_train_scaled)

    regime_clusterer = KMeans(n_clusters=4, n_init=10, random_state=seed)
    regime_clusterer.fit(X_train_scaled)
    regime_labels = _label_kmeans_regimes(regime_clusterer, scaler)

    # Evaluate calibrated ML + baselines on holdout set
    y_pred = calibrated_clf.predict(X_test)
    y_prob = _expand_probs(calibrated_clf, calibrated_clf.predict_proba(X_test))

    ml_eval = evaluate_predictions(y_test, y_pred, y_prob)
    always_neutral_eval = evaluate_always_neutral_baseline(y_test)
    rule_eval = evaluate_rule_based_baseline(X_test, y_test)
    reliability = compute_reliability_table(y_test, y_prob, n_bins=10)

    ml_pr = ml_eval["macro_squeeze_pr_auc"]
    rule_pr = rule_eval["macro_squeeze_pr_auc"]
    if ml_pr is None or rule_pr is None:
        ml_kept = False
        keep_reason = "Insufficient positive squeeze samples in holdout to evaluate PR-AUC"
    elif ml_pr > rule_pr:
        ml_kept = True
        keep_reason = f"Calibrated ML squeeze PR-AUC ({ml_pr:.4f}) > Rule-based ({rule_pr:.4f})"
    else:
        ml_kept = False
        keep_reason = f"Calibrated ML squeeze PR-AUC ({ml_pr:.4f}) <= Rule-based ({rule_pr:.4f}); ML discarded"

    metrics: Dict[str, Any] = {
        "headline_metric": "macro_squeeze_pr_auc",
        "dataset_source": dataset_source,
        "dataset_summary": dataset_summary,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "ml_kept": ml_kept,
        "keep_reason": keep_reason,
        "calibration_method": "isotonic",
        **ml_eval,
        "baselines": {
            "always_neutral": always_neutral_eval,
            "rule_based": rule_eval,
        },
        "reliability_table": reliability,
        "regime_clusters": regime_labels,
        "walk_forward_folds": wf_folds,
        "embargo_steps": embargo,
    }

    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "feature_columns": FEATURE_COLUMNS,
        "label_classes": LABEL_CLASSES,
        "classifier": calibrated_clf if ml_kept else None,
        "ml_kept": ml_kept,
        "scaler": scaler,
        "anomaly_detector": anomaly_detector,
        "regime_clusterer": regime_clusterer,
        "regime_labels": regime_labels,
        "metrics": metrics,
    }
    joblib.dump(bundle, bundle_path)

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    if eval_report_path is not None:
        eval_report_path = Path(eval_report_path)
        eval_report_path.parent.mkdir(parents=True, exist_ok=True)
        eval_report_path.write_text(render_eval_markdown(metrics), encoding="utf-8")

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LiquidationAI squeeze prediction models.")
    parser.add_argument("--csv", type=Path, default=None, help="Optional exported market_snapshots CSV")
    parser.add_argument("--db", type=Path, default=None, help="Optional SQLite DB from collect_forever.py")
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE_PATH)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS_PATH)
    parser.add_argument("--report", type=Path, default=DEFAULT_EVAL_REPORT_PATH)
    args = parser.parse_args()

    print_label_definition()
    metrics = train_models(
        csv_path=args.csv,
        db_path=args.db,
        bundle_path=args.bundle,
        metrics_path=args.metrics,
        eval_report_path=args.report,
    )
    print(render_eval_markdown(metrics))


if __name__ == "__main__":
    main()
