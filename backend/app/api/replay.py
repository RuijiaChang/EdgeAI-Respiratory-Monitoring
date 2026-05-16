from fastapi import APIRouter

from app.data.replay_engine import ReplayEngine
from app.schemas.replay import ReplayStartRequest

router = APIRouter(prefix="/api/replay", tags=["replay"])
engine = ReplayEngine()


@router.post("/start")
def start(req: ReplayStartRequest):
    engine.start(req.record_id, req.speed)
    return {"status": "started", "record_id": engine.record_id}


@router.post("/pause")
def pause():
    engine.pause()
    return {"status": "paused"}


@router.post("/reset")
def reset():
    engine.reset()
    return {"status": "reset"}

