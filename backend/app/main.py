from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import alerts, monitor, policy, records, replay
from app.core.config import settings
from app.core.logging import configure_logging
from app.models.model_registry import load_model
from app.models.train_all import TARGETS

configure_logging()
app = FastAPI(title=settings.app_name)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])
app.include_router(records.router)
app.include_router(replay.router)
app.include_router(monitor.router)
app.include_router(alerts.router)
app.include_router(policy.router)


@app.get("/api/health")
def health():
    return {"status": "ok", "app": settings.app_name}


@app.get("/api/evaluation/model-comparison")
def model_comparison():
    path = settings.results_dir / "tables" / "model_comparison.csv"
    return _clean_json(pd.read_csv(path).to_dict(orient="records")) if path.exists() else []


@app.get("/api/evaluation/alert-policy")
def alert_policy():
    path = settings.results_dir / "tables" / "alert_policy_comparison.csv"
    return _clean_json(pd.read_csv(path).to_dict(orient="records")) if path.exists() else []


@app.get("/api/evaluation/latency")
def latency():
    path = settings.results_dir / "latency" / "latency_report.json"
    return _clean_json(json.loads(path.read_text())) if path.exists() else {}


@app.get("/api/evaluation/summary")
def evaluation_summary():
    metrics_path = settings.results_dir / "metrics" / "model_comparison.json"
    model_path = settings.results_dir / "tables" / "model_comparison.csv"
    rr_path = settings.results_dir / "tables" / "rr_model_comparison.csv"
    policy_path = settings.results_dir / "tables" / "alert_policy_comparison.csv"
    latency_path = settings.results_dir / "latency" / "latency_report.json"
    summary = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    models = pd.read_csv(model_path) if model_path.exists() else pd.DataFrame()
    rr_models = pd.read_csv(rr_path) if rr_path.exists() else pd.DataFrame()
    policies = pd.read_csv(policy_path) if policy_path.exists() else pd.DataFrame()
    latency_report = json.loads(latency_path.read_text()) if latency_path.exists() else {}
    balanced = policies[policies.operating_point == "balanced"].iloc[0].to_dict() if not policies.empty and "operating_point" in policies else {}
    respiratory = models[models.risk_label == "respiratory_risk_120s"] if not models.empty and "risk_label" in models else pd.DataFrame()
    spo2 = models[models.risk_label == "spo2_drop_risk_120s"] if not models.empty and "risk_label" in models else pd.DataFrame()
    best_rr = respiratory.sort_values("avg_multi_horizon_mae").iloc[0].to_dict() if not respiratory.empty else {}
    best_resp = respiratory.sort_values("auroc", ascending=False).iloc[0].to_dict() if not respiratory.empty else {}
    best_spo2 = spo2.sort_values("auroc", ascending=False).iloc[0].to_dict() if not spo2.empty else {}
    return _clean_json({
        "summary": summary,
        "rr_model_comparison": rr_models.to_dict(orient="records") if not rr_models.empty else [],
        "best_rr_model": best_rr,
        "best_respiratory_risk": best_resp,
        "best_spo2_drop_risk": best_spo2,
        "balanced_policy": balanced,
        "latency": latency_report,
    })


@app.get("/api/evaluation/slice-analysis")
def slice_analysis():
    path = settings.results_dir / "tables" / "slice_analysis.csv"
    return _clean_json(pd.read_csv(path).to_dict(orient="records")) if path.exists() else []


@app.get("/api/evaluation/diagnostics")
def diagnostics():
    model_path = settings.results_dir / "tables" / "model_comparison.csv"
    rr_path = settings.results_dir / "tables" / "rr_model_comparison.csv"
    ablation_path = settings.results_dir / "tables" / "rr_feature_ablation.csv"
    transformer_path = settings.results_dir / "tables" / "transformer_diagnostics.csv"
    embedding_path = settings.results_dir / "tables" / "embedding_utility.csv"
    policy_path = settings.results_dir / "tables" / "alert_policy_comparison.csv"
    slice_path = settings.results_dir / "tables" / "slice_analysis.csv"
    model_rows = pd.read_csv(model_path).to_dict(orient="records") if model_path.exists() else []
    rr_rows = pd.read_csv(rr_path).to_dict(orient="records") if rr_path.exists() else []
    ablation_rows = pd.read_csv(ablation_path).to_dict(orient="records") if ablation_path.exists() else []
    transformer_rows = pd.read_csv(transformer_path).to_dict(orient="records") if transformer_path.exists() else []
    embedding_rows = pd.read_csv(embedding_path).to_dict(orient="records") if embedding_path.exists() else []
    policy_rows = pd.read_csv(policy_path).to_dict(orient="records") if policy_path.exists() else []
    slice_rows = pd.read_csv(slice_path).to_dict(orient="records") if slice_path.exists() else []
    pred_points, residual_bins = _prediction_diagnostics()
    return _clean_json({
        "model_comparison": model_rows,
        "rr_model_comparison": rr_rows,
        "rr_feature_ablation": ablation_rows,
        "transformer_diagnostics": transformer_rows,
        "embedding_utility": embedding_rows,
        "alert_policy": policy_rows,
        "slice_analysis": slice_rows,
        "prediction_vs_actual": pred_points,
        "residual_histogram": residual_bins,
    })


def _prediction_diagnostics() -> tuple[list[dict], list[dict]]:
    features_path = settings.processed_dir / "features.csv"
    if not features_path.exists():
        return [], []
    _name, bundle, _meta = load_model()
    if bundle is None:
        return [], []
    df = pd.read_csv(features_path)
    test = df[df.split == "test"].copy().head(700)
    cols = bundle["feature_columns"]
    for col in cols:
        if col not in test:
            test[col] = 0.0
    X = test[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-1e4, 1e4)
    pred = bundle["regressor"].predict(X)[:, 2]
    actual = test["rr_120s_future"].to_numpy(dtype=float)
    residual = pred - actual
    points = [{"actual": float(a), "predicted": float(p), "residual": float(r)} for a, p, r in zip(actual, pred, residual)]
    counts, edges = np.histogram(residual[np.isfinite(residual)], bins=16)
    bins = [{"bin_start": float(edges[i]), "bin_end": float(edges[i + 1]), "count": int(counts[i])} for i in range(len(counts))]
    return points, bins


def _clean_json(value):
    if isinstance(value, dict):
        return {str(k): _clean_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clean_json(v) for v in value]
    if isinstance(value, tuple):
        return [_clean_json(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        f = float(value)
        return f if np.isfinite(f) else None
    if pd.isna(value):
        return None
    return value
