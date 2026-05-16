export type MonitorCurrent = {
  timestamp: number; current_rr: number; current_spo2: number;
  pred_rr_30s: number; pred_rr_60s: number; pred_rr_120s: number;
  spo2_drop_risk: number; risk_score: number; signal_quality_score: number;
  signal_quality_label: string; alert_status: string; alert_reason: string; latency_ms: number;
  model_name?: string;
};
export type RecordItem = { record_id: string };
