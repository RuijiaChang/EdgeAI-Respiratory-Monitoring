from __future__ import annotations

import numpy as np

from .signal_quality import spectral_entropy


def frequency_features(window: np.ndarray, fs: float) -> dict[str, float]:
    x = np.asarray(window, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 8 or np.std(x) < 1e-8:
        return {k: 0.0 for k in ["dominant_frequency", "dominant_power", "respiratory_band_power", "cardiac_band_power", "low_high_frequency_ratio", "freq_spectral_entropy"]}
    x = x - np.mean(x)
    freqs = np.fft.rfftfreq(len(x), d=1.0 / fs)
    power = np.abs(np.fft.rfft(x)) ** 2
    nonzero = freqs > 0
    dom_idx = np.argmax(power[nonzero])
    nz_freqs = freqs[nonzero]
    nz_power = power[nonzero]
    resp = (freqs >= 0.1) & (freqs <= 0.7)
    card = (freqs >= 0.8) & (freqs <= 3.0)
    low = (freqs >= 0.04) & (freqs <= 0.15)
    high = (freqs >= 0.15) & (freqs <= 0.4)
    return {
        "dominant_frequency": float(nz_freqs[dom_idx]),
        "dominant_power": float(nz_power[dom_idx] / (power.sum() + 1e-12)),
        "respiratory_band_power": float(power[resp].sum() / (power.sum() + 1e-12)),
        "cardiac_band_power": float(power[card].sum() / (power.sum() + 1e-12)),
        "low_high_frequency_ratio": float(power[low].sum() / (power[high].sum() + 1e-12)),
        "freq_spectral_entropy": spectral_entropy(x, fs),
    }

