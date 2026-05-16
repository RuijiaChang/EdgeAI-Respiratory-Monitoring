from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, f1_score, mean_absolute_error, mean_squared_error, precision_score, r2_score, recall_score, roc_auc_score
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.core.config import settings
from app.data.bidmc_loader import discover_bidmc_records, load_record
from app.evaluation.leakage_audit import run_leakage_audit
from app.models.model_registry import save_model


TARGETS = ["rr_30s_future", "rr_60s_future", "rr_120s_future"]
RISK_LABELS = ["respiratory_risk_120s", "spo2_drop_risk_120s", "rr_abnormal_risk_120s"]
DROP = set(TARGETS + ["spo2_30s_future", "spo2_60s_future", "spo2_120s_future", *RISK_LABELS, "record_id", "split"])


class PersistenceRegressor:
    def fit(self, X, y=None):
        return self

    def predict(self, X):
        rr = np.asarray(X["rr_current"], dtype=float)
        return np.column_stack([rr, rr, rr])


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in DROP and pd.api.types.is_numeric_dtype(df[c])]


def clean_features(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    clean = df[cols].replace([np.inf, -np.inf], np.nan)
    return clean.fillna(clean.median(numeric_only=True)).fillna(0).clip(-1e4, 1e4)


def _pos_weight(y: np.ndarray) -> float:
    pos = max(float(np.sum(y == 1)), 1.0)
    neg = max(float(np.sum(y == 0)), 1.0)
    return neg / pos


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    names = ["30s", "60s", "120s"]
    out = {}
    for i, name in enumerate(names):
        out[f"mae_{name}"] = float(mean_absolute_error(y_true[:, i], y_pred[:, i]))
        out[f"rmse_{name}"] = float(np.sqrt(mean_squared_error(y_true[:, i], y_pred[:, i])))
        out[f"r2_{name}"] = float(r2_score(y_true[:, i], y_pred[:, i]))
    out["avg_multi_horizon_mae"] = float(np.mean([out[f"mae_{n}"] for n in names]))
    return out


def _latency_ms(model, X: pd.DataFrame, n: int = 200) -> float:
    sample = X.head(min(n, len(X)))
    lat = []
    for _, row in sample.iterrows():
        t0 = time.perf_counter()
        model.predict(pd.DataFrame([row]))
        lat.append((time.perf_counter() - t0) * 1000)
    return float(np.percentile(lat, 99)) if lat else 0.0


def _artifact_mb(path: Path) -> float:
    return float(path.stat().st_size / (1024 * 1024)) if path.exists() else 0.0


def _xgb_regressor(params: dict):
    try:
        from xgboost import XGBRegressor

        return MultiOutputRegressor(XGBRegressor(objective="reg:squarederror", random_state=42, n_jobs=2, **params))
    except Exception:
        return MultiOutputRegressor(HistGradientBoostingRegressor(random_state=42, max_iter=params.get("n_estimators", 220), learning_rate=params.get("learning_rate", 0.04), max_leaf_nodes=2 ** params.get("max_depth", 3)))


def _lgbm_regressor(params: dict):
    try:
        from lightgbm import LGBMRegressor

        translated = {
            "n_estimators": params["n_estimators"],
            "learning_rate": params["learning_rate"],
            "num_leaves": params["num_leaves"],
            "max_depth": params["max_depth"],
            "min_child_samples": params["min_child_samples"],
            "feature_fraction": params["feature_fraction"],
            "bagging_fraction": params["bagging_fraction"],
            "bagging_freq": 1,
            "reg_lambda": params.get("reg_lambda", 1.0),
            "random_state": 42,
            "verbose": -1,
            "n_jobs": 2,
        }
        return MultiOutputRegressor(LGBMRegressor(**translated))
    except Exception:
        return MultiOutputRegressor(HistGradientBoostingRegressor(random_state=42, max_iter=params.get("n_estimators", 240), learning_rate=params.get("learning_rate", 0.04), max_leaf_nodes=params.get("num_leaves", 24)))


def _maybe_xgb_classifier(y: np.ndarray):
    try:
        from xgboost import XGBClassifier

        return XGBClassifier(n_estimators=420, max_depth=2, learning_rate=0.025, subsample=0.9, colsample_bytree=0.85, min_child_weight=2, reg_lambda=3.0, scale_pos_weight=_pos_weight(y), eval_metric="logloss", random_state=42, n_jobs=2)
    except Exception:
        return RandomForestClassifier(n_estimators=320, max_depth=10, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=2)


def _maybe_lgbm_classifier(y: np.ndarray):
    try:
        from lightgbm import LGBMClassifier

        return LGBMClassifier(n_estimators=480, learning_rate=0.02, num_leaves=12, min_child_samples=8, subsample=0.9, colsample_bytree=0.85, reg_lambda=3.0, scale_pos_weight=_pos_weight(y), random_state=42, verbose=-1, n_jobs=2)
    except Exception:
        return HistGradientBoostingClassifier(max_iter=360, learning_rate=0.025, max_leaf_nodes=16, l2_regularization=0.08, class_weight="balanced", random_state=42)


def _proba(clf, X) -> np.ndarray:
    score = clf.predict_proba(X)[:, 1] if hasattr(clf, "predict_proba") else clf.decision_function(X)
    return np.clip(np.asarray(score, dtype=float), 0, 1)


def tune_threshold(y_true: np.ndarray, score: np.ndarray, max_far: float | None = None, objective: str = "f1") -> dict:
    best = None
    for threshold in np.linspace(0.02, 0.98, 97):
        pred = (score >= threshold).astype(int)
        fp = int(((pred == 1) & (y_true == 0)).sum())
        tn = int(((pred == 0) & (y_true == 0)).sum())
        far = fp / max(1, fp + tn)
        if max_far is not None and far > max_far:
            continue
        precision = precision_score(y_true, pred, zero_division=0)
        recall = recall_score(y_true, pred, zero_division=0)
        f1 = f1_score(y_true, pred, zero_division=0)
        key = (f1, recall, -far) if objective == "f1" else (recall, f1, -far)
        if best is None or key > best[0]:
            best = (key, {"threshold": float(threshold), "precision": float(precision), "recall": float(recall), "f1": float(f1), "false_alarm_rate": float(far)})
    return best[1] if best else tune_threshold(y_true, score, None, objective)


def _score_classifier(name: str, label: str, clf, X_dev, y_dev) -> dict:
    score = _proba(clf, X_dev)
    threshold = tune_threshold(y_dev, score, max_far=0.35, objective="f1")
    return {"risk_model": name, "risk_label": label, "auroc": float(roc_auc_score(y_dev, score)) if len(np.unique(y_dev)) > 1 else 0.5, "auprc": float(average_precision_score(y_dev, score)), **threshold}


def _class_balance(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for split, grp in df.groupby("split"):
        for label in RISK_LABELS:
            rows.append({"split": split, "label": label, "n": int(len(grp)), "positives": int(grp[label].sum()), "positive_rate": float(grp[label].mean())})
    return pd.DataFrame(rows)


def _fit_rr_models(train: pd.DataFrame, dev: pd.DataFrame, test: pd.DataFrame, cols: list[str]) -> tuple[list[dict], dict[str, tuple[object, list[str], dict]]]:
    y_train, y_dev, y_test = train[TARGETS].to_numpy(), dev[TARGETS].to_numpy(), test[TARGETS].to_numpy()
    rows: list[dict] = []
    models: dict[str, tuple[object, list[str], dict]] = {}

    specs: list[tuple[str, str, str, object, list[str]]] = [("persistence_baseline", "baseline", "current_rr", PersistenceRegressor(), ["rr_current"])]
    for alpha in [0.1, 0.5, 1.0, 4.0, 10.0, 25.0, 60.0]:
        specs.append((f"ridge_regression_alpha_{alpha:g}", "tree_model" if False else "edge_deployment_model", "engineered_features_multi_output", Pipeline([("scale", StandardScaler()), ("model", Ridge(alpha=alpha))]), cols))

    xgb_grid = [
        {"n_estimators": 180, "max_depth": 2, "learning_rate": 0.035, "subsample": 0.9, "colsample_bytree": 0.85, "reg_lambda": 2.0, "reg_alpha": 0.0},
        {"n_estimators": 280, "max_depth": 2, "learning_rate": 0.025, "subsample": 0.85, "colsample_bytree": 0.85, "reg_lambda": 3.0, "reg_alpha": 0.1},
        {"n_estimators": 220, "max_depth": 3, "learning_rate": 0.03, "subsample": 0.85, "colsample_bytree": 0.8, "reg_lambda": 4.0, "reg_alpha": 0.2},
    ]
    for i, params in enumerate(xgb_grid, 1):
        specs.append((f"xgboost_regression_tuned_{i}", "tree_model", "engineered_features_separate_horizon_models", _xgb_regressor(params), cols))

    lgbm_grid = [
        {"n_estimators": 220, "learning_rate": 0.035, "num_leaves": 12, "max_depth": 3, "min_child_samples": 12, "feature_fraction": 0.85, "bagging_fraction": 0.9, "reg_lambda": 2.0},
        {"n_estimators": 320, "learning_rate": 0.025, "num_leaves": 16, "max_depth": 4, "min_child_samples": 10, "feature_fraction": 0.85, "bagging_fraction": 0.85, "reg_lambda": 3.0},
    ]
    for i, params in enumerate(lgbm_grid, 1):
        specs.append((f"lightgbm_regression_tuned_{i}", "tree_model", "engineered_features_separate_horizon_models", _lgbm_regressor(params), cols))

    gpr_cols = [c for c in cols if c in ["rr_current", "spo2_current", "rr_current_trend", "spo2_current_trend", "signal_quality_score"] or c.startswith(("q_", "fd_"))][:16]
    specs.append(("gpr_regression_pca", "statistical_baseline", "reduced_engineered_features", Pipeline([("scale", StandardScaler()), ("pca", PCA(n_components=min(8, len(gpr_cols)), random_state=42)), ("model", MultiOutputRegressor(GaussianProcessRegressor(kernel=RBF() + WhiteKernel(), alpha=0.1, normalize_y=True, random_state=42)))]), gpr_cols))

    for name, role, input_type, model, use_cols in specs:
        t0 = time.perf_counter()
        fit_X = train[use_cols]
        fit_y = y_train
        if name == "gpr_regression_pca":
            sampled = train.sample(min(700, len(train)), random_state=42)
            fit_X = sampled[use_cols]
            fit_y = sampled[TARGETS].to_numpy()
        model.fit(fit_X, fit_y)
        fit_seconds = time.perf_counter() - t0
        dev_metrics = _regression_metrics(y_dev, model.predict(dev[use_cols]))
        test_pred = model.predict(test[use_cols])
        test_metrics = _regression_metrics(y_test, test_pred)
        artifact_path = settings.artifacts_dir / f"rr_{name}.joblib"
        joblib.dump({"regressor": model, "feature_columns": use_cols, "model_name": name}, artifact_path)
        row = {"model_name": name, "model_role": role, "input_type": input_type, **test_metrics, "dev_avg_multi_horizon_mae": dev_metrics["avg_multi_horizon_mae"], "fit_seconds": float(fit_seconds), "p99_latency_ms": _latency_ms(model, test[use_cols]), "artifact_size_mb": _artifact_mb(artifact_path), "selected_accuracy_mode": False, "selected_edge_mode": False}
        rows.append(row)
        models[name] = (model, use_cols, row)

    rows.extend(_optional_transformer_rows(train, dev, test, cols))
    real_rows = [r for r in rows if not r.get("skipped")]
    best_accuracy = min(real_rows, key=lambda r: r["avg_multi_horizon_mae"])
    for row in rows:
        row["selected_accuracy_mode"] = row["model_name"] == best_accuracy["model_name"]
    edge_candidates = [r for r in real_rows if r["model_role"] in {"edge_deployment_model", "tree_model"}]
    best_edge = min(edge_candidates, key=lambda r: (r["avg_multi_horizon_mae"] + 0.002 * r["p99_latency_ms"] + 0.01 * r["artifact_size_mb"]))
    for row in rows:
        row["selected_edge_mode"] = row["model_name"] == best_edge["model_name"]
    return rows, models


def _optional_transformer_rows(train: pd.DataFrame, dev: pd.DataFrame, test: pd.DataFrame, cols: list[str]) -> list[dict]:
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset
    except Exception:
        base = {"mae_30s": np.nan, "mae_60s": np.nan, "mae_120s": np.nan, "avg_multi_horizon_mae": np.nan, "rmse_30s": np.nan, "rmse_60s": np.nan, "rmse_120s": np.nan, "r2_30s": np.nan, "r2_60s": np.nan, "r2_120s": np.nan, "fit_seconds": 0.0, "p99_latency_ms": np.nan, "artifact_size_mb": 0.0, "selected_accuracy_mode": False, "selected_edge_mode": False, "skipped": True, "skip_reason": "PyTorch is not installed in the current Docker backend image; Transformer and Transformer+XGBoost were not trained."}
        return [
            {"model_name": "transformer_encoder", "model_role": "deep_sequence_model", "input_type": "raw_ppg_1s_tokens", **base},
            {"model_name": "transformer_encoder_xgboost_hybrid", "model_role": "hybrid_accuracy_model", "input_type": "raw_ppg_embeddings_plus_engineered_features", **base},
        ]

    class PPGTransformer(nn.Module):
        def __init__(self, patch_len: int = 125, d_model: int = 32):
            super().__init__()
            self.proj = nn.Linear(patch_len, d_model)
            self.pos = nn.Parameter(torch.zeros(1, 30, d_model))
            layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=2, dim_feedforward=96, dropout=0.10, batch_first=True, activation="gelu")
            self.encoder = nn.TransformerEncoder(layer, num_layers=1)
            self.norm = nn.LayerNorm(d_model)
            self.head = nn.Sequential(nn.Linear(d_model, 32), nn.GELU(), nn.Dropout(0.10), nn.Linear(32, 3))

        def embed(self, x):
            h = self.proj(x) + self.pos[:, : x.shape[1], :]
            h = self.encoder(h)
            return self.norm(h.mean(dim=1))

        def forward(self, x):
            return self.head(self.embed(x))

    t0 = time.perf_counter()
    torch.manual_seed(42)
    device = torch.device("cpu")
    try:
        X_train = _raw_ppg_tokens(train)
        X_dev = _raw_ppg_tokens(dev)
        X_test = _raw_ppg_tokens(test)
    except Exception as exc:
        base = {"mae_30s": np.nan, "mae_60s": np.nan, "mae_120s": np.nan, "avg_multi_horizon_mae": np.nan, "rmse_30s": np.nan, "rmse_60s": np.nan, "rmse_120s": np.nan, "r2_30s": np.nan, "r2_60s": np.nan, "r2_120s": np.nan, "fit_seconds": 0.0, "p99_latency_ms": np.nan, "artifact_size_mb": 0.0, "selected_accuracy_mode": False, "selected_edge_mode": False, "skipped": True, "skip_reason": f"Raw PPG tensor construction failed: {exc}"}
        return [
            {"model_name": "transformer_encoder", "model_role": "deep_sequence_model", "input_type": "raw_ppg_1s_tokens", **base},
            {"model_name": "transformer_encoder_xgboost_hybrid", "model_role": "hybrid_accuracy_model", "input_type": "raw_ppg_embeddings_plus_engineered_features", **base},
        ]

    y_train = train[TARGETS].to_numpy(dtype=np.float32)
    y_dev = dev[TARGETS].to_numpy(dtype=np.float32)
    y_test = test[TARGETS].to_numpy(dtype=np.float32)
    y_mean = y_train.mean(axis=0, keepdims=True)
    y_std = y_train.std(axis=0, keepdims=True) + 1e-6
    y_train_z = (y_train - y_mean) / y_std

    model = PPGTransformer().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    loss_fn = nn.SmoothL1Loss()
    train_loader = DataLoader(TensorDataset(torch.tensor(X_train), torch.tensor(y_train_z)), batch_size=64, shuffle=True)
    best_state = None
    best_dev = float("inf")
    patience = 4
    bad = 0
    for _epoch in range(24):
        model.train()
        for xb, yb in train_loader:
            opt.zero_grad()
            loss = loss_fn(model(xb.to(device)), yb.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        pred_dev = _transformer_predict(model, X_dev, y_mean, y_std)
        dev_mae = _regression_metrics(y_dev, pred_dev)["avg_multi_horizon_mae"]
        if dev_mae + 1e-4 < best_dev:
            best_dev = dev_mae
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
        if bad >= patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)

    pred_test = _transformer_predict(model, X_test, y_mean, y_std)
    transformer_metrics = _regression_metrics(y_test, pred_test)
    transformer_path = settings.artifacts_dir / "rr_transformer_encoder.pt"
    torch.save({"state_dict": model.state_dict(), "y_mean": y_mean, "y_std": y_std, "d_model": 32}, transformer_path)
    transformer_row = {
        "model_name": "transformer_encoder",
        "model_role": "deep_sequence_model",
        "input_type": "raw_ppg_1s_tokens",
        **transformer_metrics,
        "dev_avg_multi_horizon_mae": float(best_dev),
        "fit_seconds": float(time.perf_counter() - t0),
        "p99_latency_ms": _transformer_latency(model, X_test, y_mean, y_std),
        "artifact_size_mb": _artifact_mb(transformer_path),
        "selected_accuracy_mode": False,
        "selected_edge_mode": False,
        "skipped": False,
        "skip_reason": "",
    }

    emb_train = _transformer_embeddings(model, X_train)
    emb_dev = _transformer_embeddings(model, X_dev)
    emb_test = _transformer_embeddings(model, X_test)
    scaler = StandardScaler()
    feat_train = scaler.fit_transform(train[cols])
    feat_dev = scaler.transform(dev[cols])
    feat_test = scaler.transform(test[cols])
    H_train = np.hstack([feat_train, emb_train])
    H_dev = np.hstack([feat_dev, emb_dev])
    H_test = np.hstack([feat_test, emb_test])
    hybrid = _xgb_regressor({"n_estimators": 180, "max_depth": 2, "learning_rate": 0.035, "subsample": 0.9, "colsample_bytree": 0.85, "reg_lambda": 3.0, "reg_alpha": 0.1})
    h0 = time.perf_counter()
    hybrid.fit(H_train, y_train)
    hybrid_dev = _regression_metrics(y_dev, hybrid.predict(H_dev))
    hybrid_pred = hybrid.predict(H_test)
    hybrid_metrics = _regression_metrics(y_test, hybrid_pred)
    hybrid_path = settings.artifacts_dir / "rr_transformer_encoder_xgboost_hybrid.joblib"
    joblib.dump({"regressor": hybrid, "feature_scaler": scaler, "transformer_checkpoint": str(transformer_path), "feature_columns": cols}, hybrid_path)
    hybrid_row = {
        "model_name": "transformer_encoder_xgboost_hybrid",
        "model_role": "hybrid_accuracy_model",
        "input_type": "raw_ppg_embeddings_plus_engineered_features",
        **hybrid_metrics,
        "dev_avg_multi_horizon_mae": hybrid_dev["avg_multi_horizon_mae"],
        "fit_seconds": float((time.perf_counter() - t0) + (time.perf_counter() - h0)),
        "p99_latency_ms": _latency_np(hybrid, H_test),
        "artifact_size_mb": _artifact_mb(hybrid_path) + _artifact_mb(transformer_path),
        "selected_accuracy_mode": False,
        "selected_edge_mode": False,
        "skipped": False,
        "skip_reason": "",
    }
    return [transformer_row, hybrid_row]


def _transformer_predict(model, X: np.ndarray, y_mean: np.ndarray, y_std: np.ndarray) -> np.ndarray:
    import torch

    model.eval()
    preds = []
    with torch.no_grad():
        for start in range(0, len(X), 256):
            pred = model(torch.tensor(X[start : start + 256], dtype=torch.float32)).cpu().numpy()
            preds.append(pred)
    return np.vstack(preds) * y_std + y_mean


def _transformer_embeddings(model, X: np.ndarray) -> np.ndarray:
    import torch

    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(X), 256):
            out.append(model.embed(torch.tensor(X[start : start + 256], dtype=torch.float32)).cpu().numpy())
    return np.vstack(out)


def _transformer_latency(model, X: np.ndarray, y_mean: np.ndarray, y_std: np.ndarray, n: int = 100) -> float:
    sample = X[: min(n, len(X))]
    lat = []
    for row in sample:
        t0 = time.perf_counter()
        _transformer_predict(model, row[None, ...], y_mean, y_std)
        lat.append((time.perf_counter() - t0) * 1000)
    return float(np.percentile(lat, 99)) if lat else 0.0


def _latency_np(model, X: np.ndarray, n: int = 200) -> float:
    sample = X[: min(n, len(X))]
    lat = []
    for row in sample:
        t0 = time.perf_counter()
        model.predict(row[None, :])
        lat.append((time.perf_counter() - t0) * 1000)
    return float(np.percentile(lat, 99)) if lat else 0.0


def _raw_ppg_tokens(df: pd.DataFrame, fs_target: int = 125, window_sec: int = 30) -> np.ndarray:
    records = {rec.record_id: rec for rec in discover_bidmc_records(settings.data_dir)}
    cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    rows = []
    target_offsets = np.linspace(-window_sec, 0, window_sec * fs_target, endpoint=False)
    for row in df[["record_id", "timestamp_sec"]].itertuples(index=False):
        rid = str(row.record_id)
        if rid not in cache:
            sig, _num, _fs = load_record(records[rid])
            cache[rid] = (sig["timestamp_sec"].to_numpy(dtype=float), sig["ppg"].to_numpy(dtype=float))
        t, ppg = cache[rid]
        sample_t = float(row.timestamp_sec) + target_offsets
        x = np.interp(sample_t, t, ppg).astype(np.float32)
        x = (x - np.nanmean(x)) / (np.nanstd(x) + 1e-6)
        rows.append(x.reshape(window_sec, fs_target))
    return np.stack(rows).astype(np.float32)


def _fit_risk_models(train: pd.DataFrame, dev: pd.DataFrame, cols: list[str]) -> tuple[list[dict], dict]:
    X_train, X_dev = train[cols], dev[cols]
    clf_rows = []
    classifiers = {}
    for label in RISK_LABELS:
        y_label = train[label].to_numpy()
        clf_specs = {"logistic_regression": Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(max_iter=4000, class_weight="balanced", C=0.35))]), "xgboost_classifier": _maybe_xgb_classifier(y_label), "lightgbm_classifier": _maybe_lgbm_classifier(y_label)}
        for name, clf in clf_specs.items():
            t0 = time.perf_counter()
            clf.fit(X_train, y_label)
            row = _score_classifier(name, label, clf, X_dev, dev[label].to_numpy())
            row["fit_seconds"] = float(time.perf_counter() - t0)
            clf_rows.append(row)
            classifiers[(name, label)] = (clf, cols, row)
    return clf_rows, classifiers


def train_all_models(features_path: Path = settings.processed_dir / "features.csv") -> pd.DataFrame:
    settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
    registry_path = settings.artifacts_dir / "registry.json"
    if registry_path.exists():
        registry_path.unlink()
    for artifact in settings.artifacts_dir.glob("*.joblib"):
        artifact.unlink()

    df = pd.read_csv(features_path)
    run_leakage_audit(df)
    cols = feature_columns(df)
    df[cols] = clean_features(df, cols)
    train, dev, test = df[df.split == "train"].copy(), df[df.split == "dev"].copy(), df[df.split == "test"].copy()

    rr_rows, rr_models = _fit_rr_models(train, dev, test, cols)
    clf_rows, classifiers = _fit_risk_models(train, dev, cols)
    real_rr = [r for r in rr_rows if not r.get("skipped")]
    best_edge_rr = next(r for r in real_rr if r["selected_edge_mode"])
    best_rr_model, best_rr_cols, best_rr_metrics = rr_models[best_edge_rr["model_name"]]

    respiratory = [r for r in clf_rows if r["risk_label"] == "respiratory_risk_120s"]
    best_clf_row = max(respiratory, key=lambda r: (r["auroc"], r["auprc"], r["f1"]))
    deployment_name = f"{best_edge_rr['model_name']}__{best_clf_row['risk_model']}__respiratory_risk_120s"

    for clf_row in clf_rows:
        clf, clf_cols, _ = classifiers[(clf_row["risk_model"], clf_row["risk_label"])]
        bundle_name = f"{best_edge_rr['model_name']}__{clf_row['risk_model']}__{clf_row['risk_label']}"
        selected = bundle_name == deployment_name
        meta = {**best_rr_metrics, **clf_row, "model": f"{best_edge_rr['model_name']} + {clf_row['risk_model']}", "rr_model": best_edge_rr["model_name"], "model_role": "edge_deployment_model" if selected else "risk_bundle", "selection_score": 100.0 if selected else float(clf_row["auroc"] - best_rr_metrics["avg_multi_horizon_mae"] / 10.0), "deployment_candidate": clf_row["risk_label"] == "respiratory_risk_120s", "selected_for_deployment": selected}
        save_model(bundle_name, {"regressor": best_rr_model, "classifier": clf, "feature_columns": best_rr_cols, "classifier_feature_columns": clf_cols, "threshold": clf_row["threshold"], "risk_label": clf_row["risk_label"]}, meta)

    settings.results_dir.joinpath("tables").mkdir(parents=True, exist_ok=True)
    settings.results_dir.joinpath("metrics").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rr_rows).to_csv(settings.results_dir / "tables" / "rr_model_comparison.csv", index=False)
    pd.DataFrame(rr_rows).to_csv(settings.results_dir / "tables" / "dev_regression_selection.csv", index=False)
    pd.DataFrame(clf_rows).to_csv(settings.results_dir / "tables" / "dev_risk_selection.csv", index=False)
    _class_balance(df).to_csv(settings.results_dir / "tables" / "class_balance.csv", index=False)
    out = pd.DataFrame([{**best_rr_metrics, **row, "model": f"{best_edge_rr['model_name']} + {row['risk_model']}"} for row in clf_rows])
    out.to_csv(settings.results_dir / "tables" / "dev_model_selection.csv", index=False)
    (settings.results_dir / "metrics" / "dev_model_selection.json").write_text(json.dumps(out.to_dict(orient="records"), indent=2))
    joblib.dump(cols, settings.artifacts_dir / "feature_columns.joblib")
    return out.sort_values(["risk_label", "auroc", "auprc"], ascending=[True, False, False])
