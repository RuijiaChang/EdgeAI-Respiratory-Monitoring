from fastapi import APIRouter

from app.core.config import settings
from app.data.bidmc_loader import discover_bidmc_records

router = APIRouter(prefix="/api/records", tags=["records"])


@router.get("")
def list_records():
    return [{"record_id": r.record_id, "signals_path": str(r.signals_path), "numerics_path": str(r.numerics_path)} for r in discover_bidmc_records(settings.data_dir)]

