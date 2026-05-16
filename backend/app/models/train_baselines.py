from __future__ import annotations

import numpy as np


class PersistenceBaseline:
    def fit(self, X, y=None):
        return self

    def predict_rr(self, df):
        return np.column_stack([df["rr_current"], df["rr_current"], df["rr_current"]])

    def predict_risk_proba(self, df):
        rr = df["rr_current"].to_numpy()
        spo2 = df["spo2_current"].to_numpy()
        score = ((rr < 10) | (rr > 28) | (spo2 < 94)).astype(float)
        trend = np.clip((df.get("spo2_current_trend", 0) * -0.5) + (df.get("rr_current_trend", 0) * 0.3), 0, 1)
        return np.clip(0.15 + 0.7 * score + 0.15 * trend, 0, 1)

