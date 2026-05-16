from __future__ import annotations

from dataclasses import dataclass


@dataclass
class AlertPolicy:
    risk_threshold: float = 0.70
    consecutive_windows: int = 2
    quality_gate: bool = True
    quality_threshold: float = 0.50
    _streak: int = 0

    def evaluate(self, risk_score: float, signal_quality_score: float, rr: float | None = None, spo2: float | None = None) -> dict:
        valid = risk_score >= self.risk_threshold
        if self.quality_gate:
            valid = valid and signal_quality_score >= self.quality_threshold
        self._streak = self._streak + 1 if valid else 0
        status = "warning" if self._streak >= self.consecutive_windows else ("watch" if risk_score >= self.risk_threshold * 0.75 else "normal")
        reasons = []
        if rr is not None and rr > 24:
            reasons.append("RR rising trend")
        if spo2 is not None and spo2 < 94:
            reasons.append("SpO2 below watch level")
        if signal_quality_score < self.quality_threshold:
            reasons.append("low signal quality suppressed alert")
        return {"alert_status": status, "alert_reason": "; ".join(reasons) or "risk model trend", "streak": self._streak}

    def reset(self) -> None:
        self._streak = 0

