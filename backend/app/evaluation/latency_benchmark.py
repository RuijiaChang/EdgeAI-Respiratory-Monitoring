from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from app.core.config import settings
from app.models.inference import InferenceService


def run_latency_benchmark(n: int = 300) -> dict:
    df = pd.read_csv(settings.processed_dir / "features.csv").head(n)
    svc = InferenceService()
    lat = []
    for _, row in df.iterrows():
        t0 = time.perf_counter()
        svc.predict_row(row)
        lat.append((time.perf_counter() - t0) * 1000)
    report = {"model": svc.model_name or "baseline", "p50_ms": float(np.percentile(lat, 50)), "p95_ms": float(np.percentile(lat, 95)), "p99_ms": float(np.percentile(lat, 99)), "n": len(lat)}
    if svc.meta.get("path"):
        report["artifact_size_mb"] = float(Path(svc.meta["path"]).stat().st_size / (1024 * 1024))
    report["deployment_reason"] = svc.meta.get("selection_reason", "Selected by registry ranking.")
    out = settings.results_dir / "latency"
    out.mkdir(parents=True, exist_ok=True)
    (out / "latency_report.json").write_text(json.dumps(report, indent=2))
    return report
