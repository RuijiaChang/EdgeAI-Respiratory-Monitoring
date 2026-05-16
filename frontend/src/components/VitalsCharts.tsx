import type { ReactElement } from 'react';
import { CartesianGrid, ComposedChart, Label, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis } from 'recharts';

export function RRTrendChart({ data }: { data: any[] }) {
  return <ChartShell title="RR Trend"><LineChart data={data} margin={{ top: 8, right: 20, bottom: 28, left: 18 }}><CartesianGrid stroke="#edf2f3"/><XAxis dataKey="timestamp"><Label value="Time (s)" offset={-18} position="insideBottom"/></XAxis><YAxis width={54} domain={[0,40]}><Label value="br/min" angle={-90} position="insideLeft"/></YAxis><Tooltip/><Legend/><ReferenceLine y={10} stroke="#dc2626" strokeDasharray="4 4"/><ReferenceLine y={28} stroke="#dc2626" strokeDasharray="4 4"/><Line dataKey="current_rr" name="Current RR" stroke="#2563eb" dot={false}/><Line dataKey="pred_rr_120s" name="Pred RR +120s" stroke="#7c3aed" dot={false}/></LineChart></ChartShell>;
}

export function SpO2TrendChart({ data }: { data: any[] }) {
  return <ChartShell title="SpO2 Trend"><LineChart data={data} margin={{ top: 8, right: 20, bottom: 28, left: 18 }}><CartesianGrid stroke="#edf2f3"/><XAxis dataKey="timestamp"><Label value="Time (s)" offset={-18} position="insideBottom"/></XAxis><YAxis width={54} domain={[85,100]}><Label value="%" angle={-90} position="insideLeft"/></YAxis><Tooltip/><Legend/><ReferenceLine y={92} stroke="#dc2626" strokeDasharray="4 4"/><Line dataKey="current_spo2" name="Current SpO2" stroke="#0f766e" dot={false}/></LineChart></ChartShell>;
}

export function RiskTimelineChart({ data, threshold }: { data: any[]; threshold: number }) {
  const alerts = data.filter((d) => d.alert_status === 'warning');
  return <ChartShell title="Risk Timeline"><ComposedChart data={data} margin={{ top: 8, right: 20, bottom: 28, left: 18 }}><CartesianGrid stroke="#edf2f3"/><XAxis dataKey="timestamp"><Label value="Time (s)" offset={-18} position="insideBottom"/></XAxis><YAxis width={54} domain={[0,1]}><Label value="Risk" angle={-90} position="insideLeft"/></YAxis><Tooltip/><Legend/><ReferenceLine y={threshold} stroke="#dc2626" strokeDasharray="4 4"/><Line dataKey="risk_score" name="Risk score" stroke="#dc2626" dot={false}/><Scatter data={alerts} dataKey="risk_score" name="Alerts" fill="#991b1b"/></ComposedChart></ChartShell>;
}

function ChartShell({ title, children }: { title: string; children: ReactElement }) {
  return <div className="panel p-4 chart-card"><div className="section-title mb-2">{title}</div><ResponsiveContainer>{children}</ResponsiveContainer></div>;
}

export function PredictionScatter({ data }: { data: any[] }) {
  return <div className="panel p-4 chart-card"><div className="section-title mb-2">Prediction vs Actual RR</div><ResponsiveContainer><ScatterChart margin={{ top: 8, right: 24, bottom: 28, left: 22 }}><CartesianGrid stroke="#edf2f3"/><XAxis type="number" dataKey="actual" name="Actual RR"><Label value="Actual RR" offset={-18} position="insideBottom"/></XAxis><YAxis type="number" dataKey="predicted" name="Predicted RR" width={58}><Label value="Predicted RR" angle={-90} position="insideLeft" offset={-8}/></YAxis><Tooltip cursor={{ strokeDasharray: '3 3' }}/><ReferenceLine segment={[{ x: 0, y: 0 }, { x: 40, y: 40 }]} stroke="#64748b" strokeDasharray="4 4"/><Scatter data={data} fill="#2563eb" opacity={0.55}/></ScatterChart></ResponsiveContainer></div>;
}
