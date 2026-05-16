from __future__ import annotations

from app.models.train_transformer_encoder import train_transformer_encoder


def train_hybrid_transformer_xgboost() -> dict:
    status = train_transformer_encoder()
    if status.get("status") == "skipped":
        return {"status": "skipped", "reason": "Transformer embeddings unavailable; default XGBoost/LightGBM-style engineered-feature models remain active."}
    return {"status": "available", "note": "Hybrid training hook can concatenate exported embeddings with engineered features."}


if __name__ == "__main__":
    print(train_hybrid_transformer_xgboost())

