from pydantic import BaseModel


class PolicyUpdateRequest(BaseModel):
    risk_threshold: float = 0.7
    consecutive_windows: int = 2
    quality_gate: bool = True
    quality_threshold: float = 0.5

