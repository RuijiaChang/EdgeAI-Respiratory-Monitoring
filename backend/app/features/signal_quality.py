from __future__ import annotations

import numpy as np


def spectral_entropy(x: np.ndarray, fs: float) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 8 or np.nanstd(x) < 1e-8:
        return 0.0
    power = np.abs(np.fft.rfft(x - np.mean(x))) ** 2
    total = np.sum(power)
    if total <= 0:
        return 0.0
    p = power / total
    return float(-(p * np.log2(p + 1e-12)).sum() / np.log2(len(p)))


def quality_features(window: np.ndarray, fs: float) -> dict[str, float]:
    x = np.asarray(window, dtype=float)
    missing_ratio = float(np.mean(~np.isfinite(x))) if x.size else 1.0
    x = np.nan_to_num(x, nan=np.nanmedian(x) if np.isfinite(x).any() else 0.0)
    amp_range = float(np.ptp(x)) if x.size else 0.0
    amp_std = float(np.std(x)) if x.size else 0.0
    flatline_ratio = float(np.mean(np.abs(np.diff(x)) < 1e-5)) if x.size > 1 else 1.0
    baseline_drift = float(abs(np.mean(x[-max(1, int(fs)) :]) - np.mean(x[: max(1, int(fs))])))
    ent = spectral_entropy(x, fs)
    freqs = np.fft.rfftfreq(len(x), d=1.0 / fs) if len(x) else np.array([])
    power = np.abs(np.fft.rfft(x - np.mean(x))) ** 2 if len(x) else np.array([])
    high_ratio = float(power[freqs > 8].sum() / (power.sum() + 1e-12)) if power.size else 1.0
    valid_amp = np.clip(amp_range / 0.4, 0, 1)
    score = (
        0.25 * (1 - missing_ratio)
        + 0.20 * (1 - min(flatline_ratio, 1))
        + 0.20 * valid_amp
        + 0.15 * (1 - min(high_ratio * 4, 1))
        + 0.10 * (1 - min(baseline_drift / (amp_range + 1e-6), 1))
        + 0.10 * np.clip(ent, 0, 1)
    )
    return {
        "missing_ratio": missing_ratio,
        "flatline_ratio": flatline_ratio,
        "amplitude_range": amp_range,
        "amplitude_std": amp_std,
        "baseline_drift": baseline_drift,
        "spectral_entropy": ent,
        "high_frequency_noise_ratio": high_ratio,
        "signal_quality_score": float(np.clip(score, 0, 1)),
    }

