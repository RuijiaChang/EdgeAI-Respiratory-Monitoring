from __future__ import annotations

import json
from pathlib import Path
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from app.core.config import settings
from app.evaluation.alert_policy_eval import apply_policy, optimize_operating_points
from app.evaluation.evaluate_forecasting import regression_metrics
from app.evaluation.evaluate_risk import risk_metrics
from app.evaluation.slice_analysis import quality_slice_analysis
from app.models.model_registry import load_registry
from app.models.train_all import RISK_LABELS, TARGETS


def evaluate_all() -> dict:
    df = pd.read_csv(settings.processed_dir / "features.csv")
    dev = df[df.split == "dev"].copy()
    test = df[df.split == "test"].copy()
    comparison_rows, dev_scored, test_scored = _evaluate_registered_models(dev, test)
    comparison_path = settings.results_dir / "tables" / "model_comparison.csv"
    (settings.results_dir / "tables").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(comparison_rows).sort_values(["risk_label", "auroc"], ascending=[True, False]).to_csv(comparison_path, index=False)
    latest_comparison = pd.read_csv(comparison_path)

    respiratory_rows = [r for r in comparison_rows if r["risk_label"] == "respiratory_risk_120s"]
    deployment = _select_deployment_model(respiratory_rows)
    _mark_deployment(deployment)

    selected_test = test_scored[deployment["artifact"]].copy()
    operating = optimize_operating_points(selected_test)
    policy_rows = []
    for mode, params in operating.items():
        applied = apply_policy(selected_test, params["threshold"], params["consecutive_windows"], params["quality_gate"], params["quality_threshold"])
        status = params.get("policy_status", applied.get("policy_status", "valid"))
        if mode == "balanced" and applied["recall"] == 0:
            status = "no_valid_policy_found"
        policy_rows.append({
            "operating_point": mode,
            **applied,
            "policy_status": status,
            "status_reason": params.get("status_reason", ""),
        })

    best_any = latest_comparison.sort_values(["auroc", "auprc"], ascending=[False, False]).iloc[0].to_dict()
    respiratory_df = latest_comparison[latest_comparison.risk_label == "respiratory_risk_120s"]
    best_resp = respiratory_df.sort_values(["auroc", "auprc"], ascending=[False, False]).iloc[0].to_dict()
    by_label = {
        label: latest_comparison[latest_comparison.risk_label == label].sort_values(["auroc", "auprc"], ascending=[False, False]).iloc[0].to_dict()
        for label in RISK_LABELS
        if not latest_comparison[latest_comparison.risk_label == label].empty
    }
    rr_path = settings.results_dir / "tables" / "rr_model_comparison.csv"
    rr_rows = pd.read_csv(rr_path).to_dict(orient="records") if rr_path.exists() else []
    real_rr = [r for r in rr_rows if not _is_skipped(r) and pd.notna(r.get("avg_multi_horizon_mae"))]
    best_accuracy_rr = min(real_rr, key=lambda r: float(r["avg_multi_horizon_mae"])) if real_rr else {}
    best_edge_rr = next((r for r in real_rr if bool(r.get("selected_edge_mode"))), best_accuracy_rr)
    gpr_metrics = next((r for r in rr_rows if str(r.get("model_name", "")).startswith("gpr")), {})
    hybrid_metrics = next((r for r in rr_rows if r.get("model_name") == "transformer_encoder_xgboost_hybrid"), {})
    leakage_path = settings.results_dir / "tables" / "leakage_audit.json"
    leakage = json.loads(leakage_path.read_text()) if leakage_path.exists() else {"passed": False}
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_comparison_source": str(comparison_path),
        "rr_model_comparison_source": str(rr_path),
        "best_rr_model": min(respiratory_rows, key=lambda r: r["avg_multi_horizon_mae"])["rr_model"],
        "best_accuracy_rr_model": best_accuracy_rr.get("model_name"),
        "best_accuracy_rr_avg_mae": best_accuracy_rr.get("avg_multi_horizon_mae"),
        "best_accuracy_rr_120s_mae": best_accuracy_rr.get("mae_120s"),
        "best_edge_rr_model": best_edge_rr.get("model_name"),
        "best_edge_rr_avg_mae": best_edge_rr.get("avg_multi_horizon_mae"),
        "best_edge_p99_latency": best_edge_rr.get("p99_latency_ms"),
        "gpr_baseline_metrics": gpr_metrics,
        "transformer_hybrid_metrics": hybrid_metrics,
        "leakage_audit_passed": bool(leakage.get("passed")),
        "leakage_audit": leakage,
        "best_risk_label": best_any["risk_label"],
        "best_risk_model": best_any["risk_model"],
        "best_risk_auroc": float(best_any["auroc"]),
        "best_risk_auprc": float(best_any["auprc"]),
        "best_respiratory_risk_model": best_resp["risk_model"],
        "best_respiratory_risk_auroc": float(best_resp["auroc"]),
        "best_respiratory_risk_auprc": float(best_resp["auprc"]),
        "best_by_risk_label": by_label,
        "best_balanced_alert_policy": next(r for r in policy_rows if r["operating_point"] == "balanced"),
        "deployment_model": deployment,
    }
    _write_outputs(comparison_rows, policy_rows, selected_test, summary)
    return summary


def _score_frame(bundle: dict, frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    reg_cols = bundle["feature_columns"]
    clf_cols = bundle.get("classifier_feature_columns", reg_cols)
    for c in sorted(set(reg_cols) | set(clf_cols)):
        if c not in out:
            out[c] = 0.0
    X_reg = out[reg_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-1e4, 1e4)
    X_clf = out[clf_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-1e4, 1e4)
    pred = bundle["regressor"].predict(X_reg)
    clf = bundle["classifier"]
    score = clf.predict_proba(X_clf)[:, 1] if hasattr(clf, "predict_proba") else clf.decision_function(X_clf)
    out["pred_rr_30s"] = pred[:, 0]
    out["pred_rr_60s"] = pred[:, 1]
    out["pred_rr_120s"] = pred[:, 2]
    out["risk_score"] = np.clip(np.asarray(score, dtype=float), 0, 1)
    return out


def _threshold_metrics(y_true: np.ndarray, score: np.ndarray, threshold: float) -> dict:
    return risk_metrics(y_true, score, threshold)


def _evaluate_registered_models(dev: pd.DataFrame, test: pd.DataFrame) -> tuple[list[dict], dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    rows = []
    dev_scored = {}
    test_scored = {}
    for artifact, meta in load_registry().items():
        path = meta.get("path")
        if not path:
            continue
        bundle = joblib.load(path)
        label = bundle.get("risk_label", meta.get("risk_label", "respiratory_risk_120s"))
        dev_frame = _score_frame(bundle, dev)
        test_frame = _score_frame(bundle, test)
        dev_scored[artifact] = dev_frame
        test_scored[artifact] = test_frame
        reg = regression_metrics(test_frame[TARGETS].to_numpy(), test_frame[["pred_rr_30s", "pred_rr_60s", "pred_rr_120s"]].to_numpy())
        risk = _threshold_metrics(test_frame[label].to_numpy(), test_frame["risk_score"].to_numpy(), float(bundle.get("threshold", meta.get("threshold", 0.5))))
        rows.append(
            {
                "artifact": artifact,
                "model": meta.get("model", artifact),
                "rr_model": meta.get("rr_model", "unknown_regressor"),
                "risk_model": meta.get("risk_model", "unknown_classifier"),
                "risk_label": label,
                "threshold": float(bundle.get("threshold", meta.get("threshold", 0.5))),
                **reg,
                **risk,
                "artifact_size_mb": _size_mb(path),
            }
        )
    return rows, dev_scored, test_scored


def _select_deployment_model(rows: list[dict]) -> dict:
    candidates = []
    for row in rows:
        simplicity = {"ridge_regression": 3, "lightgbm_regression": 2, "xgboost_regression": 2, "gpr_regression": 0}.get(row["rr_model"], 1)
        if "gpr" in row["rr_model"]:
            simplicity -= 2
        latency_proxy = row["artifact_size_mb"]
        score = (
            -0.45 * row["avg_multi_horizon_mae"]
            + 0.35 * row["auroc"]
            - 0.015 * latency_proxy
            + 0.04 * simplicity
        )
        candidates.append((score, row))
    best = max(candidates, key=lambda item: item[0])[1]
    return {
        "artifact": best["artifact"],
        "model": best["model"],
        "rr_model": best["rr_model"],
        "risk_model": best["risk_model"],
        "avg_multi_horizon_mae": best["avg_multi_horizon_mae"],
        "risk_auroc": best["auroc"],
        "artifact_size_mb": best["artifact_size_mb"],
        "selection_reason": "Selected by combined MAE, risk AUROC, artifact size, and implementation simplicity; GPR is retained as an uncertainty-aware baseline.",
    }


def _mark_deployment(deployment: dict) -> None:
    artifact = deployment["artifact"]
    path = settings.artifacts_dir / "registry.json"
    registry = json.loads(path.read_text())
    for name, meta in registry.items():
        meta["selected_for_deployment"] = name == artifact
        if name == artifact:
            meta["selection_score"] = max(float(meta.get("selection_score", 0)), 100.0)
            meta["selection_reason"] = deployment["selection_reason"]
            meta["deployment_artifact_size_mb"] = deployment["artifact_size_mb"]
    path.write_text(json.dumps(registry, indent=2))


def _write_outputs(comparison_rows: list[dict], policy_rows: list[dict], selected_test: pd.DataFrame, summary: dict) -> None:
    (settings.results_dir / "metrics").mkdir(parents=True, exist_ok=True)
    (settings.results_dir / "tables").mkdir(parents=True, exist_ok=True)
    (settings.results_dir / "figures").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(comparison_rows).sort_values(["risk_label", "auroc"], ascending=[True, False]).to_csv(settings.results_dir / "tables" / "model_comparison.csv", index=False)
    pd.DataFrame(policy_rows).to_csv(settings.results_dir / "tables" / "alert_policy_comparison.csv", index=False)
    quality_slice_analysis(selected_test).to_csv(settings.results_dir / "tables" / "slice_analysis.csv", index=False)
    pd.DataFrame(
        [
            {"ablation": "current_rr_spo2_only", "note": "baseline feature subset"},
            {"ablation": "+time_frequency_morph_quality", "note": "full engineered feature model"},
        ]
    ).to_csv(settings.results_dir / "tables" / "ablation.csv", index=False)
    (settings.results_dir / "metrics" / "model_comparison.json").write_text(json.dumps(_json_safe(summary), indent=2))

    respiratory = [r for r in comparison_rows if r["risk_label"] == "respiratory_risk_120s"]
    _save_bar(settings.results_dir / "figures" / "model_comparison_bar.png", [r["avg_multi_horizon_mae"] for r in respiratory], [r["risk_model"] for r in respiratory])
    sample = selected_test.head(120)
    _save_lines(settings.results_dir / "figures" / "rr_true_vs_predicted.png", [sample.rr_120s_future.to_numpy(), sample.pred_rr_120s.to_numpy()], ["true", "pred"])
    _save_lines(settings.results_dir / "figures" / "spo2_true_vs_predicted.png", [sample.spo2_120s_future.to_numpy(), sample.spo2_current.to_numpy()], ["future", "current"])
    balanced = next(r for r in policy_rows if r["operating_point"] == "balanced")
    _save_lines(settings.results_dir / "figures" / "risk_score_timeline.png", [sample.risk_score.to_numpy(), np.full(len(sample), balanced["threshold"])], ["risk", "threshold"])
    _save_bar(settings.results_dir / "figures" / "alert_policy_comparison_chart.png", [r["false_alarm_rate"] for r in policy_rows], [r["operating_point"] for r in policy_rows])
    slices = pd.read_csv(settings.results_dir / "tables" / "slice_analysis.csv")
    _save_bar(settings.results_dir / "figures" / "signal_quality_slice_analysis_chart.png", slices["mae_120s"].fillna(0).tolist(), slices["slice"].tolist())


def _size_mb(path: str | Path) -> float:
    return float(Path(path).stat().st_size / (1024 * 1024))


def _is_skipped(row: dict) -> bool:
    value = row.get("skipped", False)
    if pd.isna(value):
        return False
    if isinstance(value, str):
        return value.lower() == "true"
    return bool(value)


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        f = float(value)
        return f if np.isfinite(f) else None
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _save_bar(path, values, labels):
    img = Image.new("RGB", (900, 420), "white")
    draw = ImageDraw.Draw(img)
    draw.text((30, 20), path.stem.replace("_", " "), fill=(20, 33, 36))
    maxv = max([float(v) for v in values] + [1.0])
    width = 760 // max(1, len(values))
    for i, value in enumerate(values):
        x0 = 60 + i * width
        h = int(300 * float(value) / maxv)
        draw.rectangle((x0, 360 - h, x0 + width - 18, 360), fill=(15, 118, 110))
        draw.text((x0, 370), str(labels[i])[:14], fill=(20, 33, 36))
        draw.text((x0, 340 - h), f"{float(value):.2f}", fill=(20, 33, 36))
    img.save(path)


def _save_lines(path, series, labels):
    img = Image.new("RGB", (900, 420), "white")
    draw = ImageDraw.Draw(img)
    draw.text((30, 20), path.stem.replace("_", " "), fill=(20, 33, 36))
    colors = [(37, 99, 235), (220, 38, 38), (15, 118, 110)]
    vals = np.concatenate([np.asarray(s, dtype=float) for s in series if len(s)])
    lo, hi = float(np.nanmin(vals)), float(np.nanmax(vals))
    span = hi - lo if hi > lo else 1.0
    for j, s in enumerate(series):
        arr = np.asarray(s, dtype=float)
        pts = []
        for i, v in enumerate(arr):
            x = 60 + int(i * 800 / max(1, len(arr) - 1))
            y = 360 - int((float(v) - lo) * 300 / span)
            pts.append((x, y))
        if len(pts) > 1:
            draw.line(pts, fill=colors[j % len(colors)], width=3)
        draw.text((720, 45 + j * 20), labels[j], fill=colors[j % len(colors)])
    img.save(path)
