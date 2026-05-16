# Edge-AI Respiratory Risk Monitoring Web System

## 1. Project Overview

Edge-AI Respiratory Risk Monitoring is a full-stack physiological trend forecasting system built on the BIDMC PPG and Respiration Dataset. It simulates wearable-style replay of 125 Hz PPG and 1 Hz RR/SpO2 streams, forecasts short-term respiratory-rate trends, estimates deterioration risk, and visualizes live monitoring behavior in a React + FastAPI dashboard.

The system is designed around smartwatch-style notification logic: signal quality gating, trend prediction, consecutive-window confirmation, alert suppression, and user-facing monitoring. It is not a diagnostic device.

Core stack:

- Backend: FastAPI, Pydantic, scikit-learn, XGBoost, LightGBM, PyTorch, SQLite/JSONL-style runtime storage.
- Frontend: React, TypeScript, Vite, Tailwind CSS, Recharts, Axios, Lucide React.
- ML pipeline: leakage-safe record-level split, engineered PPG features, raw-window Transformer models, alert-policy optimization, latency benchmarking.
- Runtime: Docker-first workflow for data preparation, model training, evaluation, backend smoke tests, and frontend production builds.

## 2. Highlights

- Processed `3,498` windows across `53` BIDMC records using 30-second PPG windows and 5-second replay steps.
- Used record-level train/dev/test splitting so windows from the same patient record never appear in multiple splits.
- Engineered signal-quality, time-domain, frequency-domain, pulse-morphology, and trend features.
- Compared Ridge, GPR, XGBoost, LightGBM, Transformer Encoder, and Transformer Encoder + XGBoost models for RR forecasting.
- Evaluated risk labels separately so metrics are not mixed across definitions:
  - Combined respiratory risk: RR abnormality or SpO2 drop.
  - SpO2-drop risk: SpO2-specific deterioration label.
  - RR-abnormal risk: RR-specific abnormality label.
- Selected deployment using MAE, 120-second forecasting error, AUROC, P99 latency, artifact size, implementation simplicity, and reproducibility.
- Verified the complete workflow inside Docker.

## 3. Dashboard Preview

The dashboard is built for a data scientist or ML engineer reviewing a real-time risk-monitoring pipeline, not a toy waveform demo. It includes live replay controls, clinical-style status cards, separate vital trends, risk timeline, alert history, model diagnostics, and latency/model-size summaries.

![Dashboard overview](docs/images/dashboard_overview.png)

Risk status and alert policy behavior are shown directly in the monitoring surface, including the risk score, threshold, policy mode, signal quality state, alert reason, and suppression logic.

![Risk status and alert panel](docs/images/risk_status_alert_panel.png)

Vitals are separated into readable charts so RR, SpO2, and risk score are not forced onto one y-axis.

![Vitals trends](docs/images/vitals_trends.png)

The risk timeline and summary panel show how the alert threshold, risk score, and operating policy interact during replay.

![Risk timeline summary](docs/images/risk_timeline_summary.png)

Alert history is retained for review, including risk score, status, signal quality, reason, and inference latency.

![Alert history](docs/images/alert_history.png)

## 4. Model Evaluation

The model evaluation view compares forecasting and classification models with readable labels and role-specific interpretation.

![Model comparison](docs/images/model_comparison.png)

RR forecasting was evaluated at +30, +60, and +120 seconds. Ridge Regression with `alpha=10` produced the strongest leakage-safe held-out RR forecasting result:

| RR model | Avg multi-horizon MAE | 120s MAE | Role |
| --- | ---: | ---: | --- |
| Ridge Regression alpha=10 | `1.324` | `1.421` | Selected edge model |
| Transformer Encoder + XGBoost | `1.531` | `1.662` | Hybrid accuracy candidate |
| Transformer Encoder | `2.008` | `2.113` | Deep sequence baseline |

Risk metrics are label-specific:

| Risk label | Best reported AUROC | Interpretation |
| --- | ---: | --- |
| Combined respiratory risk | `0.842` | RR abnormality or SpO2 drop |
| SpO2-drop risk | `0.991` | SpO2-drop-only label |

The `0.991` AUROC is for **SpO2-drop risk**, not the combined respiratory-risk label. The combined respiratory-risk AUROC is `0.842`.

### Why Ridge Wins Under Record-Level Splits

I implemented several raw-signal and hybrid sequence models, including a Conv1D + Transformer Encoder, Transformer Encoder + XGBoost, and CNN Encoder + XGBoost. These models were evaluated under the same leakage-safe record-level split as the linear and tree-based baselines.

| Model | Avg MAE | 120s MAE | Interpretation |
|---|---:|---:|---|
| Ridge Regression α=10 | 1.324 | 1.421 | Best full-feature model |
| CNN Encoder + XGBoost | 1.503 | 1.616 | Best raw-signal hybrid, but below Ridge |
| Transformer Encoder + XGBoost | 1.738 | 1.880 | Transformer embeddings did not add useful signal |
| Conv1D + Transformer | 2.000 | 2.050 | Overfit under limited record-level data |

The Transformer diagnostic showed overfitting: train avg MAE was 1.391, while dev avg MAE increased to 2.666 and test avg MAE was 2.000. Embedding utility analysis also showed that Transformer embeddings were weak on their own and degraded XGBoost when concatenated with engineered features.

| Feature Set | Avg MAE | 120s MAE |
|---|---:|---:|
| XGBoost engineered features only | 1.492 | 1.635 |
| XGBoost Transformer embeddings only | 2.301 | 2.386 |
| XGBoost engineered + Transformer embeddings | 1.738 | 1.880 |

This suggests that short-horizon RR forecasting in BIDMC is dominated by current-vital and trend features rather than raw PPG morphology alone. Therefore, Ridge Regression was selected as the edge forecasting model due to its leakage-safe generalization, low latency, and small artifact size.

## 5. Data Science Diagnostics

The diagnostics section exposes model behavior beyond a single leaderboard row. It includes horizon-level MAE, risk-label AUROC, alert-policy trade-offs, accuracy-vs-latency comparison, residual distributions, prediction-vs-actual plots, and signal-quality slice analysis.

![MAE and AUROC charts](docs/images/mae_auroc_charts.png)

![Alert policy tradeoff](docs/images/alert_policy_tradeoff.png)

![RR model comparison](docs/images/rr_model_comparison.png)

![Accuracy latency residuals](docs/images/accuracy_latency_residuals.png)

![Signal quality and prediction actual](docs/images/signal_quality_prediction_actual.png)

Alert-policy operating points are designed for different product behaviors:

| Mode | Purpose | Recall | False-alarm rate |
| --- | --- | ---: | ---: |
| Conservative | Minimize false alarms | Reported honestly from evaluation | Lowest available operating point |
| Balanced | Maximize F1 under false-alarm constraint | `71.4%` | `11.9%` |
| Recall-oriented | Prioritize catching more risk windows | Tuned under relaxed false-alarm constraint | Reported in evaluation table |

The balanced mode is the primary dashboard default because it preserves useful recall while keeping false alarms below the configured constraint.

## 6. Why Ridge Was Selected Over Transformer

The Transformer Encoder and Transformer Encoder + XGBoost hybrid were implemented and evaluated under the same leakage-safe record-level split as Ridge. They were not selected by default because they did not outperform Ridge on the held-out RR forecasting target.

Ridge Regression with `alpha=10` achieved:

- Avg multi-horizon MAE: `1.324`
- 120s MAE: `1.421`
- Artifact size: `0.36 MB`
- End-to-end P99 latency: `2.79 ms`

Transformer results:

- Transformer Encoder avg MAE: `2.008`
- Transformer Encoder 120s MAE: `2.113`
- Transformer Encoder + XGBoost avg MAE: `1.531`
- Transformer Encoder + XGBoost 120s MAE: `1.662`

Under this dataset and split, engineered current-vital and trend features carry strong short-horizon signal. Ridge benefits from that structure, generalizes well across held-out records, has a small artifact, and is simple to deploy. The Transformer hybrid remains useful as an accuracy-mode comparison, but the measured result did not justify selecting it over Ridge for the edge deployment profile.

Final deployment is selected by a MAE-latency-size trade-off, not by model complexity.

## 7. Final Results

Current Docker-generated results:

| Metric | Value |
| --- | ---: |
| Processed windows | `3,498` |
| BIDMC records | `53` |
| Best RR model | Ridge Regression alpha=10 |
| Avg multi-horizon RR MAE | `1.324` |
| 120s RR MAE | `1.421` |
| Combined respiratory-risk AUROC | `0.842` |
| SpO2-drop risk AUROC | `0.991` |
| Balanced alert recall | `71.4%` |
| Balanced false-alarm rate | `11.9%` |
| End-to-end P99 latency | `2.79 ms` |
| Deployment artifact size | `0.36 MB` |
| Transformer Encoder avg MAE | `2.008` |
| Transformer Encoder 120s MAE | `2.113` |
| Transformer Encoder + XGBoost avg MAE | `1.531` |
| Transformer Encoder + XGBoost 120s MAE | `1.662` |

Generated result files:

- `results/tables/leakage_audit.json`
- `results/tables/rr_model_comparison.csv`
- `results/tables/model_comparison.csv`
- `results/tables/alert_policy_comparison.csv`
- `results/tables/slice_analysis.csv`
- `results/metrics/model_comparison.json`
- `results/latency/latency_report.json`

## 8. Docker Verification

Docker is the primary verified runtime. The reported metrics above were generated through Docker-based training, evaluation, alert-policy tuning, latency benchmarking, backend smoke testing, and frontend production build verification.

Verified workflow:

```bash
make docker-build
make docker-train
make docker-evaluate
make docker-benchmark
make docker-smoke-test
make docker-frontend-build
```

The backend Docker image installs Python and ML dependencies, including CPU-compatible PyTorch. The frontend Docker image installs Node dependencies and runs the Vite production build inside the container, so host Python, Node, and npm are not required for the verified path.

## 9. How To Run

Place the BIDMC dataset in the repository-adjacent `data/` directory, then run the full Docker workflow:

```bash
cd edge-ai-respiratory-monitoring
make docker-all
```

Run individual stages:

```bash
make docker-build
make docker-prepare-data
make docker-train
make docker-evaluate
make docker-alert-policy
make docker-benchmark
make docker-smoke-test
make docker-frontend-build
```

Start the application:

```bash
make docker-up
```

Open:

- Frontend dashboard: `http://localhost:5173`
- Backend API: `http://localhost:8000`
- API health check: `http://localhost:8000/api/health`

Troubleshooting:

- Start Docker Desktop before running the Makefile targets.
- Ensure the BIDMC dataset path is mounted correctly by Docker Compose.
- Increase Docker memory if model training exits unexpectedly.
- Use `make docker-frontend-build` to verify the frontend without host Node or npm.
