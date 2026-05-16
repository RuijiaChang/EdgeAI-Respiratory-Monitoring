from __future__ import annotations

import pandas as pd

from app.evaluation.evaluate_forecasting import regression_metrics
from app.evaluation.evaluate_risk import risk_metrics


def quality_slice_analysis(df: pd.DataFrame) -> pd.DataFrame:
    bins = [0, 0.4, 0.7, 1.01]
    labels = ["low", "medium", "high"]
    rows = []
    for label, grp in df.groupby(pd.cut(df.signal_quality_score, bins=bins, labels=labels, include_lowest=True)):
        if len(grp) == 0:
            continue
        y = grp[["rr_30s_future", "rr_60s_future", "rr_120s_future"]].to_numpy()
        p = grp[["pred_rr_30s", "pred_rr_60s", "pred_rr_120s"]].to_numpy()
        m = regression_metrics(y, p)
        r = risk_metrics(grp.respiratory_risk_120s.to_numpy(), grp.risk_score.to_numpy(), 0.5)
        rows.append({"slice": str(label), "n": len(grp), **m, "auroc": r["auroc"], "recall": r["recall"]})
    return pd.DataFrame(rows)

