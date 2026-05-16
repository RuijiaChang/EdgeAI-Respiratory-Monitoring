from pydantic import BaseModel


class CurrentMonitoringResponse(BaseModel):
    timestamp: float
    current_rr: float
    current_spo2: float
    pred_rr_30s: float
    pred_rr_60s: float
    pred_rr_120s: float
    spo2_drop_risk: float
    risk_score: float
    signal_quality_score: float
    signal_quality_label: str
    alert_status: str
    alert_reason: str
    latency_ms: float

