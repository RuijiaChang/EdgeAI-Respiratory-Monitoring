from fastapi import APIRouter

from app.api.replay import engine

router = APIRouter(prefix="/api/alerts", tags=["alerts"])


@router.get("")
def alerts():
    return engine.alerts

