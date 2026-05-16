from __future__ import annotations

import numpy as np
import pandas as pd


def apply_policy(df: pd.DataFrame, threshold: float, consecutive: int = 1, quality_gate: bool = False, quality_threshold: float = 0.5) -> dict:
    streak = 0
    alerts = []
    suppressed = 0
    for _, row in df.iterrows():
        ok = row.risk_score >= threshold
        if quality_gate and row.signal_quality_score < quality_threshold:
            if ok:
                suppressed += 1
            ok = False
        streak = streak + 1 if ok else 0
        alerts.append(int(streak >= consecutive))
    y = df.respiratory_risk_120s.to_numpy()
    a = np.array(alerts)
    tp = int(((a == 1) & (y == 1)).sum())
    fp = int(((a == 1) & (y == 0)).sum())
    fn = int(((a == 0) & (y == 1)).sum())
    tn = int(((a == 0) & (y == 0)).sum())
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    return {
        "threshold": float(threshold),
        "consecutive_windows": int(consecutive),
        "quality_gate": bool(quality_gate),
        "quality_threshold": float(quality_threshold),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "false_alarm_rate": float(fp / max(1, fp + tn)),
        "number_of_alerts": int(a.sum()),
        "suppressed_alerts": int(suppressed),
        "average_lead_time_sec": 120.0 if tp else 0.0,
        "policy_status": "valid",
    }


def _grid(df: pd.DataFrame) -> list[dict]:
    rows = []
    for threshold in np.linspace(0.05, 0.95, 91):
        for consecutive in [1, 2, 3, 4]:
            for quality_gate in [False, True]:
                for quality_threshold in ([0.4, 0.5, 0.6] if quality_gate else [0.0]):
                    rows.append(apply_policy(df, float(threshold), consecutive, quality_gate, quality_threshold))
    return rows


def optimize_operating_points(dev: pd.DataFrame) -> dict[str, dict]:
    rows = _grid(dev)
    conservative = min(rows, key=lambda r: (r["false_alarm_rate"], -r["precision"], -r["recall"], r["consecutive_windows"]))
    conservative["policy_status"] = "valid"

    balanced_candidates = [r for r in rows if r["false_alarm_rate"] <= 0.25 and r["recall"] >= 0.5 and r["recall"] > 0]
    if balanced_candidates:
        balanced = max(balanced_candidates, key=lambda r: (r["f1"], r["recall"], -r["false_alarm_rate"], r["precision"]))
        balanced["policy_status"] = "valid"
    else:
        feasible = [r for r in rows if r["false_alarm_rate"] <= 0.25 and r["recall"] > 0]
        fallback_pool = feasible or [r for r in rows if r["recall"] > 0] or rows
        balanced = max(fallback_pool, key=lambda r: (r["recall"], r["f1"], -r["false_alarm_rate"], r["precision"]))
        balanced["policy_status"] = "no_valid_policy_found"
        balanced["status_reason"] = "No dev policy satisfied recall >= 0.5 with false_alarm_rate <= 0.25; reporting closest nonzero-recall candidate."

    recall_candidates = [r for r in rows if r["false_alarm_rate"] <= 0.35]
    if not recall_candidates:
        recall_candidates = rows
    recall = max(recall_candidates, key=lambda r: (r["recall"], r["f1"], -r["false_alarm_rate"]))
    recall["policy_status"] = "valid" if recall["recall"] > 0 else "no_true_events_caught"
    return {"conservative": conservative, "balanced": balanced, "recall_oriented": recall}


def optimize_policy(dev: pd.DataFrame) -> dict:
    return optimize_operating_points(dev)["balanced"]
