from __future__ import annotations

import numpy as np


def time_domain_features(window: np.ndarray, fs: float) -> dict[str, float]:
    x = np.asarray(window, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {k: 0.0 for k in ["mean", "std", "min", "max", "median", "iqr", "skewness", "kurtosis", "slope", "rolling_std_mean", "rolling_mean_slope"]}
    std = float(np.std(x))
    centered = x - np.mean(x)
    t = np.arange(x.size) / max(fs, 1.0)
    roll = max(2, int(fs))
    rolling_means = np.array([np.mean(x[i : i + roll]) for i in range(0, max(1, x.size - roll), roll)])
    return {
        "mean": float(np.mean(x)),
        "std": std,
        "min": float(np.min(x)),
        "max": float(np.max(x)),
        "median": float(np.median(x)),
        "iqr": float(np.percentile(x, 75) - np.percentile(x, 25)),
        "skewness": float(np.mean(centered**3) / (std**3 + 1e-12)),
        "kurtosis": float(np.mean(centered**4) / (std**4 + 1e-12)),
        "slope": float(np.polyfit(t, x, 1)[0]) if x.size > 1 else 0.0,
        "rolling_std_mean": float(np.mean([np.std(x[i : i + roll]) for i in range(0, max(1, x.size - roll), roll)])),
        "rolling_mean_slope": float(np.polyfit(np.arange(rolling_means.size), rolling_means, 1)[0]) if rolling_means.size > 1 else 0.0,
    }

