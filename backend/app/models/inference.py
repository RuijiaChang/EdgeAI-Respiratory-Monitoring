from __future__ import annotations

import time

import numpy as np
import pandas as pd

from app.models.model_registry import load_model


class InferenceService:
    def __init__(self) -> None:
        self.model_name, self.bundle, self.meta = load_model()

    def predict_row(self, row: dict | pd.Series) -> dict:
        t0 = time.perf_counter()
        s = pd.DataFrame([row])
        if self.bundle is None:
            rr = float(s.get("rr_current", pd.Series([18])).iloc[0])
            spo2 = float(s.get("spo2_current", pd.Series([97])).iloc[0])
            risk = float((rr < 10) or (rr > 28) or (spo2 < 94))
            pred = np.array([[rr, rr, rr]])
        else:
            reg_cols = self.bundle["feature_columns"]
            clf_cols = self.bundle.get("classifier_feature_columns", reg_cols)
            all_cols = sorted(set(reg_cols) | set(clf_cols))
            for c in all_cols:
                if c not in s:
                    s[c] = 0.0
            X_reg = s[reg_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-1e4, 1e4)
            X_clf = s[clf_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-1e4, 1e4)
            pred = self.bundle["regressor"].predict(X_reg)
            clf = self.bundle["classifier"]
            risk = float(clf.predict_proba(X_clf)[:, 1][0]) if hasattr(clf, "predict_proba") else float(clf.decision_function(X_clf)[0])
        latency = (time.perf_counter() - t0) * 1000
        return {
            "model_name": self.model_name or "baseline",
            "pred_rr_30s": float(pred[0, 0]),
            "pred_rr_60s": float(pred[0, 1]),
            "pred_rr_120s": float(pred[0, 2]),
            "risk_score": float(np.clip(risk, 0, 1)),
            "latency_ms": float(latency),
        }
