from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    names = ["30s", "60s", "120s"]
    out = {}
    for i, name in enumerate(names):
        out[f"mae_{name}"] = float(mean_absolute_error(y_true[:, i], y_pred[:, i]))
        out[f"rmse_{name}"] = float(np.sqrt(mean_squared_error(y_true[:, i], y_pred[:, i])))
        out[f"r2_{name}"] = float(r2_score(y_true[:, i], y_pred[:, i]))
    out["avg_multi_horizon_mae"] = float(np.mean([out[f"mae_{n}"] for n in names]))
    return out
