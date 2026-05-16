from __future__ import annotations

import json
from pathlib import Path

import joblib

from app.core.config import settings


REGISTRY_PATH = settings.artifacts_dir / "registry.json"


def save_model(name: str, model: object, metadata: dict) -> None:
    settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
    path = settings.artifacts_dir / f"{name}.joblib"
    joblib.dump(model, path)
    registry = load_registry()
    registry[name] = {"path": str(path), **metadata}
    REGISTRY_PATH.write_text(json.dumps(registry, indent=2))


def load_registry() -> dict:
    if REGISTRY_PATH.exists():
        return json.loads(REGISTRY_PATH.read_text())
    return {}


def load_model(name: str | None = None) -> tuple[str | None, object | None, dict]:
    registry = load_registry()
    if not registry:
        return None, None, {}
    if name is None:
        selected = [item for item in registry.items() if item[1].get("selected_for_deployment")]
        ranked = selected or sorted(registry.items(), key=lambda kv: kv[1].get("selection_score", -1), reverse=True)
        name = ranked[0][0]
    meta = registry.get(name, {})
    path = Path(meta.get("path", ""))
    return name, joblib.load(path), meta if path.exists() else (None, None, {})
