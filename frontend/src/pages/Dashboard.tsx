import { useEffect, useMemo, useState } from 'react';
import MetricCard from '../components/MetricCard';
import WaveformChart from '../components/WaveformChart';
import AlertHistoryTable from '../components/AlertHistoryTable';
import ReplayControls from '../components/ReplayControls';
import RiskGauge from '../components/RiskGauge';
import SystemHealthPanel from '../components/SystemHealthPanel';
import ModelComparisonTable from '../components/ModelComparisonTable';
import { DiagnosticsCharts, ModelEvaluationSummary, readable } from '../components/DiagnosticsCharts';
import { PredictionScatter, RiskTimelineChart, RRTrendChart, SpO2TrendChart } from '../components/VitalsCharts';
import { getAlertPolicy, getAlerts, getCurrent, getDiagnostics, getEvaluationSummary, getHistory, getLatency, getModelComparison, getRecords, getWaveform, pauseReplay, resetReplay, startReplay, updatePolicy } from '../api/client';

export default function Dashboard() {
  const [records, setRecords] = useState<any[]>([]);
  const [selected, setSelected] = useState('');
  const [speed, setSpeed] = useState(1);
  const [current, setCurrent] = useState<any>({});
  const [history, setHistory] = useState<any[]>([]);
  const [wave, setWave] = useState<any[]>([]);
  const [alerts, setAlerts] = useState<any[]>([]);
  const [models, setModels] = useState<any[]>([]);
  const [latency, setLatency] = useState<any>({});
  const [summary, setSummary] = useState<any>({});
  const [diagnostics, setDiagnostics] = useState<any>({});
  const [policyRows, setPolicyRows] = useState<any[]>([]);
  const [policyMode, setPolicyMode] = useState('balanced');
  const [threshold, setThreshold] = useState(.35);
  const [consecutive, setConsecutive] = useState(1);
  const [qualityGate, setQualityGate] = useState(false);

  useEffect(() => {
    getRecords().then((r) => { setRecords(r); if (r[0]) setSelected(r[0].record_id); });
    getModelComparison().then(setModels).catch(() => {});
    getLatency().then(setLatency).catch(() => {});
    getEvaluationSummary().then(setSummary).catch(() => {});
    getDiagnostics().then(setDiagnostics).catch(() => {});
    getAlertPolicy().then(setPolicyRows).catch(() => {});
  }, []);

  useEffect(() => {
    const row = policyRows.find((p) => p.operating_point === policyMode);
    if (row) {
      setThreshold(Number(row.threshold));
      setConsecutive(Number(row.consecutive_windows));
      setQualityGate(Boolean(row.quality_gate));
    }
  }, [policyMode, policyRows]);

  useEffect(() => {
    updatePolicy({ risk_threshold: threshold, consecutive_windows: consecutive, quality_gate: qualityGate, quality_threshold: .5 }).catch(() => {});
  }, [threshold, consecutive, qualityGate]);

  useEffect(() => {
    const id = setInterval(() => {
      getCurrent().then(setCurrent).catch(() => {});
      getHistory().then(setHistory).catch(() => {});
      getWaveform().then(setWave).catch(() => {});
      getAlerts().then(setAlerts).catch(() => {});
    }, 1500);
    return () => clearInterval(id);
  }, []);

  const deploymentModel = readable(summary?.summary?.deployment_model?.model ?? latency.model ?? current.model_name);
  const alertSuppression = useMemo(() => explainSuppression(current, threshold, consecutive, qualityGate), [current, threshold, consecutive, qualityGate]);

  return (
    <main className="min-h-screen p-4 md:p-5">
      <header className="mb-4 flex flex-col md:flex-row md:items-end md:justify-between gap-3">
        <div>
          <h1 className="text-2xl font-semibold text-slate-950">Edge-AI Respiratory Risk Monitoring</h1>
          <p className="text-sm text-slate-600">Real-time PPG replay, short-horizon forecasting, risk scoring, and model diagnostics.</p>
        </div>
        <div className="text-xs text-slate-500">Deployment: <span className="font-semibold text-slate-800">{deploymentModel || '-'}</span></div>
      </header>

      <section className="grid grid-cols-2 md:grid-cols-4 xl:grid-cols-8 gap-3 mb-4">
        <MetricCard label="Current RR" value={current.current_rr?.toFixed?.(1) ?? '-'} unit="br/min"/>
        <MetricCard label="Pred RR +120s" value={current.pred_rr_120s?.toFixed?.(1) ?? '-'} unit="br/min"/>
        <MetricCard label="Current SpO2" value={current.current_spo2?.toFixed?.(1) ?? '-'} unit="%"/>
        <MetricCard label="SpO2 Drop Risk" value={current.spo2_drop_risk?.toFixed?.(2) ?? '-'}/>
        <MetricCard label="Combined Risk Score" value={current.risk_score?.toFixed?.(2) ?? '-'}/>
        <MetricCard label="Signal Quality" value={current.signal_quality_score?.toFixed?.(2) ?? '-'}/>
        <MetricCard label="Alert Status" value={current.alert_status ?? '-'}/>
        <MetricCard label="P99 Latency" value={latency.p99_ms?.toFixed?.(2) ?? '-'} unit="ms"/>
      </section>

      <section className="grid grid-cols-1 xl:grid-cols-4 gap-4 mb-4">
        <div className="xl:col-span-3 space-y-4">
          <ReplayControls records={records} selected={selected} setSelected={setSelected} speed={speed} setSpeed={setSpeed} threshold={threshold} setThreshold={setThreshold} consecutive={consecutive} setConsecutive={setConsecutive} qualityGate={qualityGate} setQualityGate={setQualityGate} policyMode={policyMode} setPolicyMode={setPolicyMode} onStart={() => startReplay(selected, speed)} onPause={pauseReplay} onReset={resetReplay}/>
          <WaveformChart data={wave}/>
        </div>
        <div className="space-y-4">
          <RiskGauge score={current.risk_score ?? 0} status={current.alert_status ?? 'normal'} threshold={threshold} policyMode={policyMode} consecutive={consecutive} qualityGate={qualityGate}/>
          <AlertPanel current={current} suppression={alertSuppression}/>
        </div>
      </section>

      <section className="grid grid-cols-1 xl:grid-cols-3 gap-4 mb-4">
        <RRTrendChart data={history}/>
        <SpO2TrendChart data={history}/>
        <RiskTimelineChart data={history} threshold={threshold}/>
      </section>

      <section className="mb-4"><ModelEvaluationSummary summary={summary}/></section>

      <section className="grid grid-cols-1 xl:grid-cols-3 gap-4 mb-4">
        <div className="xl:col-span-2"><ModelComparisonTable rows={models}/></div>
        <div className="space-y-4"><SystemHealthPanel current={current} latency={latency}/><AlertHistoryTable alerts={alerts}/></div>
      </section>

      <section className="mb-4">
        <div className="mb-2 section-title">Data Science Diagnostics</div>
        <div className="space-y-4">
          <DiagnosticsCharts diagnostics={diagnostics} summary={summary}/>
          <PredictionScatter data={diagnostics?.prediction_vs_actual ?? []}/>
        </div>
      </section>
    </main>
  );
}

function AlertPanel({ current, suppression }: { current: any; suppression: string }) {
  const status = current.alert_status ?? 'normal';
  const color = status === 'warning' ? 'text-red-700 bg-red-50' : status === 'watch' ? 'text-amber-700 bg-amber-50' : 'text-emerald-700 bg-emerald-50';
  return (
    <div className="panel p-4">
      <div className="section-title">Alert Panel</div>
      <div className={`mt-3 rounded px-3 py-2 text-sm font-semibold ${color}`}>{status === 'warning' ? 'Alert triggered' : 'No warning alert'}</div>
      <div className="mt-3 text-sm leading-6 text-slate-700">
        <div><span className="text-slate-500">Reason:</span> {current.alert_reason ?? 'No active replay'}</div>
        <div><span className="text-slate-500">Signal quality:</span> {current.signal_quality_label ?? '-'} ({current.signal_quality_score?.toFixed?.(2) ?? '-'})</div>
        <div><span className="text-slate-500">Suppression:</span> {suppression}</div>
      </div>
    </div>
  );
}

function explainSuppression(current: any, threshold: number, consecutive: number, qualityGate: boolean) {
  const score = Number(current.risk_score ?? 0);
  const quality = Number(current.signal_quality_score ?? 1);
  if ((current.alert_status ?? 'normal') === 'warning') return 'not suppressed';
  if (score < threshold) return 'below threshold';
  if (qualityGate && quality < 0.5) return 'low signal quality';
  return `not enough consecutive windows (${consecutive} required)`;
}
