from fastapi import APIRouter

from app.api.replay import engine
from app.schemas.policy import PolicyUpdateRequest

router = APIRouter(prefix="/api/policy", tags=["policy"])


@router.post("/update")
def update_policy(req: PolicyUpdateRequest):
    engine.policy.risk_threshold = req.risk_threshold
    engine.policy.consecutive_windows = req.consecutive_windows
    engine.policy.quality_gate = req.quality_gate
    engine.policy.quality_threshold = req.quality_threshold
    return {"status": "updated", **req.model_dump()}

