from pydantic import BaseModel


class AlertItem(BaseModel):
    timestamp: float
    risk_score: float
    alert_status: str
    alert_reason: str
    signal_quality_score: float
    latency_ms: float

