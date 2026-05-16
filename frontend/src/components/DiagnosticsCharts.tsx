import { Bar, BarChart, CartesianGrid, Cell, Label, Legend, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis } from 'recharts';

const colors = ['#2563eb', '#0f766e', '#d97706', '#7c3aed'];

export function ModelEvaluationSummary({ summary }: { summary: any }) {
  const rrSummary = summary?.summary ?? {};
  const rr = summary?.best_rr_model ?? {};
  const resp = summary?.best_respiratory_risk ?? {};
  const spo2 = summary?.best_spo2_drop_risk ?? {};
  const policy = summary?.balanced_policy ?? {};
  const latency = summary?.latency ?? {};
  const cards = [
    ['Best RR Model', readable(rrSummary.best_accuracy_rr_model ?? rr.rr_model) || 'Ridge Regression'],
    ['120s RR MAE', fmt(rrSummary.best_accuracy_rr_120s_mae ?? rr.mae_120s, 2, ' br/min')],
    ['Avg Multi-Horizon MAE', fmt(rrSummary.best_accuracy_rr_avg_mae ?? rr.avg_multi_horizon_mae, 3, ' br/min')],
    ['Combined Risk AUROC', fmt(resp.auroc, 3)],
    ['SpO2 Drop AUROC', fmt(spo2.auroc, 3)],
    ['Balanced Recall', pct(policy.recall)],
    ['Balanced False Alarm Rate', pct(policy.false_alarm_rate)],
    ['P99 Latency', fmt(latency.p99_ms, 2, ' ms')],
    ['Artifact Size', fmt(latency.artifact_size_mb, 2, ' MB')],
  ];
  return <div className="panel p-4"><div className="section-title mb-3">Model Evaluation Summary</div><div className="grid grid-cols-2 md:grid-cols-3 xl:grid-cols-9 gap-3">{cards.map(([k,v]) => <div key={k} className="rounded border border-slate-200 bg-slate-50 p-3"><div className="text-[11px] uppercase text-slate-500">{k}</div><div className="mt-1 text-base font-semibold text-slate-900">{v}</div></div>)}</div></div>;
}

export function DiagnosticsCharts({ diagnostics, summary }: { diagnostics: any; summary: any }) {
  const rrModels = diagnostics?.rr_model_comparison ?? [];
  const respiratory = rrModels.find((r: any) => r.selected_accuracy_mode) ?? rrModels[0] ?? {};
  const maeData = [
    { horizon: '30s', mae: respiratory.mae_30s },
    { horizon: '60s', mae: respiratory.mae_60s },
    { horizon: '120s', mae: respiratory.mae_120s },
  ];
  const byLabel = summary?.summary?.best_by_risk_label ?? {};
  const aurocData = Object.keys(byLabel).map((label) => ({ label: readable(label), auroc: byLabel[label].auroc }));
  const policyData = diagnostics?.alert_policy ?? [];
  const residualData = diagnostics?.residual_histogram ?? [];
  const sliceData = diagnostics?.slice_analysis ?? [];
  const ablation = diagnostics?.rr_feature_ablation ?? [];
  const embedding = diagnostics?.embedding_utility ?? [];
  const transformerDiagnostics = diagnostics?.transformer_diagnostics ?? [];
  return (
    <section className="space-y-4">
      <WhyRidgeWins ablation={ablation} embedding={embedding} transformerDiagnostics={transformerDiagnostics} />
      <div className="grid grid-cols-1 xl:grid-cols-3 gap-4">
        <BarPanel title="MAE by Horizon" data={maeData} xKey="horizon" bars={[['mae', 'MAE', '#2563eb']]} yLabel="br/min" />
        <BarPanel title="AUROC by Risk Label" data={aurocData} xKey="label" bars={[['auroc', 'AUROC', '#0f766e']]} yLabel="AUROC" domain={[0, 1]} />
        <BarPanel title="Alert Policy Trade-off" data={policyData} xKey="operating_point" bars={[['recall', 'Recall', '#0f766e'], ['false_alarm_rate', 'False alarm rate', '#dc2626']]} yLabel="Rate" domain={[0, 1]} />
      </div>
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
        <RRModelComparison rows={rrModels} />
        <AccuracyLatencyScatter rows={rrModels} />
      </div>
      <div className="grid grid-cols-1 xl:grid-cols-3 gap-4">
        <ResidualHistogram data={residualData} />
        <BarPanel title="Signal Quality Slice Analysis" data={sliceData} xKey="slice" bars={[['mae_120s', '120s MAE', '#7c3aed']]} yLabel="MAE" />
        <div className="panel p-4"><div className="section-title mb-2">Rare-Label Note</div><p className="text-sm leading-6 text-slate-600">AUROC measures ranking quality. AUPRC, precision, and recall can be unstable when a risk label has very few positives in the held-out split, so label names are shown explicitly throughout the dashboard.</p></div>
      </div>
    </section>
  );
}

function WhyRidgeWins({ ablation, embedding, transformerDiagnostics }: { ablation: any[]; embedding: any[]; transformerDiagnostics: any[] }) {
  const fullWinner = bestBy(ablation.filter((r) => r.leaderboard === 'full_feature_leaderboard' || r.ablation === 'full_features'));
  const ppgWinner = bestBy(ablation.filter((r) => r.leaderboard === 'ppg_only_leaderboard'));
  const engOnly = embedding.find((r) => r.setting === 'xgboost_engineered_features_only');
  const hybrid = embedding.find((r) => r.setting === 'xgboost_engineered_plus_transformer_embeddings');
  const embedDelta = Number.isFinite(Number(engOnly?.avg_multi_horizon_mae)) && Number.isFinite(Number(hybrid?.avg_multi_horizon_mae))
    ? Number(engOnly.avg_multi_horizon_mae) - Number(hybrid.avg_multi_horizon_mae)
    : NaN;
  const diag = transformerDiagnostics.find((r) => r.split === 'test') ?? transformerDiagnostics[0] ?? {};
  return (
    <div className="panel p-4">
      <div className="section-title mb-2">Why Ridge Wins / Feature Ablation</div>
      <div className="grid grid-cols-1 md:grid-cols-4 gap-3">
        <MiniStat label="Full-feature winner" value={readable(fullWinner?.model_name) || '-'} sub={fmt(fullWinner?.avg_multi_horizon_mae, 3, ' avg MAE')} />
        <MiniStat label="PPG-only winner" value={readable(ppgWinner?.model_name) || '-'} sub={fmt(ppgWinner?.avg_multi_horizon_mae, 3, ' avg MAE')} />
        <MiniStat label="Transformer embedding gain" value={Number.isFinite(embedDelta) ? `${embedDelta >= 0 ? '+' : ''}${embedDelta.toFixed(3)} MAE` : '-'} sub="positive means hybrid improved XGBoost" />
        <MiniStat label="Transformer diagnosis" value={readable(diag.fit_diagnosis) || '-'} sub={`test ${fmt(diag.avg_multi_horizon_mae, 3, ' avg MAE')}`} />
      </div>
      <p className="mt-3 text-xs leading-5 text-slate-500">Final deployment is chosen by leakage-safe generalization and MAE-latency-size trade-off. The ablation separates full-feature models from PPG-only models so current RR and trend dominance is visible instead of hidden in one leaderboard.</p>
    </div>
  );
}

function MiniStat({ label, value, sub }: { label: string; value: string; sub: string }) {
  return <div className="rounded border border-slate-200 bg-slate-50 p-3"><div className="text-[11px] uppercase text-slate-500">{label}</div><div className="mt-1 text-sm font-semibold text-slate-900">{value}</div><div className="mt-1 text-xs text-slate-500">{sub}</div></div>;
}

function bestBy(rows: any[]) {
  return rows.filter((r) => Number.isFinite(Number(r.avg_multi_horizon_mae))).sort((a, b) => Number(a.avg_multi_horizon_mae) - Number(b.avg_multi_horizon_mae))[0];
}

export function RRModelComparison({ rows }: { rows: any[] }) {
  return <div className="panel p-4 overflow-auto"><div className="section-title mb-1">RR Model Comparison</div><p className="text-xs text-slate-500 mb-3">Final deployment is selected by MAE-latency-size trade-off, not by MAE alone.</p><table className="w-full text-sm"><thead><tr className="text-left text-slate-500"><th>Model</th><th>Role</th><th>Input</th><th>Avg MAE</th><th>120s MAE</th><th>P99</th><th>Size</th><th>Selection</th></tr></thead><tbody>{rows.map((r: any) => <tr key={r.model_name} className={`border-t border-slate-100 ${r.selected_accuracy_mode ? 'bg-blue-50' : r.selected_edge_mode ? 'bg-emerald-50' : ''}`}><td className="font-medium">{readable(r.model_name)}</td><td>{readable(r.model_role)}</td><td>{readable(r.input_type)}</td><td>{fmt(r.avg_multi_horizon_mae, 3)}</td><td>{fmt(r.mae_120s, 3)}</td><td>{fmt(r.p99_latency_ms, 2)} ms</td><td>{fmt(r.artifact_size_mb, 2)} MB</td><td>{r.selected_accuracy_mode ? 'Accuracy' : r.selected_edge_mode ? 'Edge' : r.skipped ? 'Skipped' : ''}</td></tr>)}</tbody></table></div>;
}

function AccuracyLatencyScatter({ rows }: { rows: any[] }) {
  const data = rows.filter((r: any) => !r.skipped && Number.isFinite(Number(r.avg_multi_horizon_mae))).map((r: any) => ({ ...r, x: Number(r.p99_latency_ms), y: Number(r.avg_multi_horizon_mae), name: readable(r.model_name) }));
  return <div className="panel p-4 chart-card"><div className="section-title mb-2">Accuracy vs Latency</div><ResponsiveContainer><ScatterChart margin={{ top: 8, right: 24, bottom: 34, left: 22 }}><CartesianGrid stroke="#edf2f3"/><XAxis type="number" dataKey="x" name="P99 latency"><Label value="P99 latency (ms)" offset={-18} position="insideBottom"/></XAxis><YAxis type="number" dataKey="y" name="Avg MAE" width={58}><Label value="Avg MAE" angle={-90} position="insideLeft"/></YAxis><Tooltip formatter={(v: unknown) => Number(v ?? 0).toFixed(3)} labelFormatter={(_: unknown, payload: any) => payload?.[0]?.payload?.name ?? ''}/><Scatter data={data} fill="#7c3aed"/></ScatterChart></ResponsiveContainer></div>;
}

function BarPanel({ title, data, xKey, bars, yLabel, domain }: { title: string; data: any[]; xKey: string; bars: Array<[string, string, string]>; yLabel: string; domain?: [number, number] }) {
  return <div className="panel p-4 chart-card"><div className="section-title mb-2">{title}</div><ResponsiveContainer><BarChart data={data} margin={{ top: 8, right: 18, bottom: 36, left: 24 }}><CartesianGrid stroke="#edf2f3"/><XAxis dataKey={xKey} interval={0} tick={{ fontSize: 11 }}><Label value="" offset={-18} position="insideBottom"/></XAxis><YAxis width={54} domain={domain}><Label value={yLabel} angle={-90} position="insideLeft" offset={-8}/></YAxis><Tooltip/><Legend/>{bars.map(([key, name, color]) => <Bar key={key} dataKey={key} name={name} fill={color} radius={[3,3,0,0]}/>)}</BarChart></ResponsiveContainer></div>;
}

function ResidualHistogram({ data }: { data: any[] }) {
  const chartData = data.map((d: any) => ({ bin: `${Number(d.bin_start).toFixed(1)}..${Number(d.bin_end).toFixed(1)}`, count: d.count }));
  return <div className="panel p-4 chart-card"><div className="section-title mb-2">Residual Distribution</div><ResponsiveContainer><BarChart data={chartData} margin={{ top: 8, right: 18, bottom: 36, left: 24 }}><CartesianGrid stroke="#edf2f3"/><XAxis dataKey="bin" tick={false}><Label value="Predicted RR - Actual RR" offset={-18} position="insideBottom"/></XAxis><YAxis width={54}><Label value="Count" angle={-90} position="insideLeft"/></YAxis><Tooltip/><ReferenceLine x="0" stroke="#64748b"/><Bar dataKey="count" name="Windows" fill="#d97706">{chartData.map((_: any, i: number) => <Cell key={i} fill={colors[i % colors.length]}/>)}</Bar></BarChart></ResponsiveContainer></div>;
}

export function readable(value?: string) {
  if (!value) return '';
  return value.replace('ridge_regression', 'Ridge Regression')
    .replace('transformer_encoder_xgboost_hybrid', 'Transformer Encoder + XGBoost')
    .replace('transformer_encoder', 'Transformer Encoder')
    .replace('cnn_encoder_xgboost_hybrid', 'CNN Encoder + XGBoost')
    .replace('cnn_1d_regressor', '1D CNN Regressor')
    .replace('tcn_regressor', 'TCN Regressor')
    .replace('logistic_regression', 'Logistic Regression')
    .replace('xgboost_classifier', 'XGBoost Classifier')
    .replace('lightgbm_classifier', 'LightGBM Classifier')
    .replace('respiratory_risk_120s', 'Combined Respiratory Risk')
    .replace('spo2_drop_risk_120s', 'SpO2 Drop Risk')
    .replace('rr_abnormal_risk_120s', 'RR Abnormal Risk')
    .split('_').join(' ');
}

function fmt(value: any, digits = 2, suffix = '') {
  const n = Number(value);
  return Number.isFinite(n) ? `${n.toFixed(digits)}${suffix}` : '-';
}

function pct(value: any) {
  const n = Number(value);
  return Number.isFinite(n) ? `${(n * 100).toFixed(1)}%` : '-';
}
