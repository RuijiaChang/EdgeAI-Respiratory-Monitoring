from pydantic import BaseModel


class ReplayStartRequest(BaseModel):
    record_id: str
    speed: float = 1
    window_sec: int = 30

