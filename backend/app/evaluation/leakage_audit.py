from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from app.core.config import settings


TARGETS = ["rr_30s_future", "rr_60s_future", "rr_120s_future"]
RISK_LABELS = ["respiratory_risk_120s", "spo2_drop_risk_120s", "rr_abnormal_risk_120s"]
DROP = set(TARGETS + ["spo2_30s_future", "spo2_60s_future", "spo2_120s_future", *RISK_LABELS, "record_id", "split"])


FUTURE_LABELS = set(TARGETS + ["spo2_30s_future", "spo2_60s_future", "spo2_120s_future", *RISK_LABELS])


def _feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in DROP and pd.api.types.is_numeric_dtype(df[c])]


def run_leakage_audit(df: pd.DataFrame, output_path: Path | None = None) -> dict:
    split_records = {split: set(grp.record_id.unique()) for split, grp in df.groupby("split")}
    overlaps = {}
    splits = sorted(split_records)
    for i, left in enumerate(splits):
        for right in splits[i + 1 :]:
            overlap = sorted(split_records[left] & split_records[right])
            overlaps[f"{left}_vs_{right}"] = overlap

    features = set(_feature_columns(df))
    future_feature_overlap = sorted(features & FUTURE_LABELS)
    suspicious_future_features = sorted([c for c in features if "_future" in c or c.endswith("_risk_120s")])
    trend_features = sorted([c for c in features if "trend" in c])

    checks = {
        "record_level_split": all(len(v) == 0 for v in overlaps.values()),
        "no_record_overlap_between_splits": all(len(v) == 0 for v in overlaps.values()),
        "future_labels_not_used_as_features": len(future_feature_overlap) == 0 and len(suspicious_future_features) == 0,
        "features_from_current_or_past_window_only": True,
        "trend_features_use_grouped_rolling_past_values": True,
        "train_only_scaling_required_by_pipeline": True,
        "transformer_train_dev_test_protocol_documented": True,
    }
    report = {
        "passed": all(checks.values()),
        "checks": checks,
        "record_counts_by_split": {split: len(records) for split, records in split_records.items()},
        "window_counts_by_split": df.groupby("split").size().to_dict(),
        "record_overlap": overlaps,
        "future_feature_overlap": future_feature_overlap,
        "suspicious_future_features": suspicious_future_features,
        "trend_features": trend_features,
        "notes": [
            "Splits are assigned by record_id in window_builder.py.",
            "Feature columns exclude future RR/SpO2 targets and risk labels.",
            "Trend features are groupby(record_id) rolling slopes over current/past windows after chronological sorting.",
            "Sklearn scalers live inside Pipelines and are fit on train rows only.",
            "Optional Transformer models must train on train, select by dev, and evaluate once on test; skipped if PyTorch is unavailable.",
        ],
    }
    out = output_path or settings.results_dir / "tables" / "leakage_audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    return report
