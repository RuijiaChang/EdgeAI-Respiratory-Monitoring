from fastapi import APIRouter

from app.api.replay import engine

router = APIRouter(prefix="/api/monitor", tags=["monitor"])


@router.get("/current")
def current():
    return engine.current()


@router.get("/waveform")
def waveform(seconds: int = 60):
    return engine.waveform(seconds)


@router.get("/history")
def history():
    return engine.history

