from __future__ import annotations

from pathlib import Path
from pydantic import BaseModel


ROOT_DIR = Path(__file__).resolve().parents[3]
REPO_PARENT = ROOT_DIR.parent


class Settings(BaseModel):
    app_name: str = "Edge-AI Respiratory Risk Monitoring Web System"
    data_dir: Path = REPO_PARENT / "data"
    processed_dir: Path = REPO_PARENT / "data" / "processed"
    artifacts_dir: Path = ROOT_DIR / "backend" / "app" / "models" / "artifacts"
    results_dir: Path = ROOT_DIR / "results"
    db_path: Path = ROOT_DIR / "backend" / "monitoring.sqlite"
    window_sec: int = 30
    step_sec: int = 5
    horizons_sec: tuple[int, ...] = (30, 60, 120)
    random_seed: int = 42


settings = Settings()

