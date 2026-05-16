from __future__ import annotations

import numpy as np


def _peaks(x: np.ndarray, fs: float) -> np.ndarray:
    if x.size < 3 or np.std(x) < 1e-8:
        return np.array([], dtype=int)
    threshold = np.percentile(x, 65)
    cand = np.where((x[1:-1] > x[:-2]) & (x[1:-1] >= x[2:]) & (x[1:-1] > threshold))[0] + 1
    if cand.size == 0:
        return cand
    min_dist = max(1, int(0.3 * fs))
    kept = [int(cand[0])]
    for idx in cand[1:]:
        if idx - kept[-1] >= min_dist:
            kept.append(int(idx))
        elif x[idx] > x[kept[-1]]:
            kept[-1] = int(idx)
    return np.asarray(kept, dtype=int)


def morphology_features(window: np.ndarray, fs: float) -> dict[str, float]:
    x = np.asarray(window, dtype=float)
    x = np.nan_to_num(x, nan=np.nanmedian(x) if np.isfinite(x).any() else 0.0)
    peaks = _peaks(x, fs)
    intervals = np.diff(peaks) / fs if peaks.size > 1 else np.array([])
    amps = x[peaks] - np.percentile(x, 10) if peaks.size else np.array([])
    return {
        "detected_peak_count": float(peaks.size),
        "mean_peak_interval": float(np.mean(intervals)) if intervals.size else 0.0,
        "peak_interval_std": float(np.std(intervals)) if intervals.size else 0.0,
        "peak_interval_variance": float(np.var(intervals)) if intervals.size else 0.0,
        "mean_pulse_amplitude": float(np.mean(amps)) if amps.size else 0.0,
        "pulse_amplitude_std": float(np.std(amps)) if amps.size else 0.0,
        "heart_rate_proxy": float(60.0 / np.mean(intervals)) if intervals.size and np.mean(intervals) > 0 else 0.0,
        "peak_detection_success_rate": float(np.clip(peaks.size / max(1, len(x) / fs), 0, 1)),
    }

