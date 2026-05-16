import { readable } from './DiagnosticsCharts';

export default function ModelComparisonTable({ rows }: { rows: any[] }) {
  const bestMae = Math.min(...rows.map((r) => Number(r.avg_multi_horizon_mae)).filter(Number.isFinite));
  const bestCombined = Math.max(...rows.filter((r) => r.risk_label === 'respiratory_risk_120s').map((r) => Number(r.auroc)).filter(Number.isFinite));
  const bestSpo2 = Math.max(...rows.filter((r) => r.risk_label === 'spo2_drop_risk_120s').map((r) => Number(r.auroc)).filter(Number.isFinite));
  return (
    <div className="panel p-4 overflow-auto">
      <div className="flex items-start justify-between gap-4 mb-3">
        <div>
          <div className="section-title">Model Comparison</div>
          <p className="text-xs text-slate-500 mt-1">AUROC measures ranking quality; AUPRC/precision may be unstable for rare risk labels.</p>
        </div>
      </div>
      <table className="w-full text-sm">
        <thead><tr className="text-left text-slate-500"><th>RR Model</th><th>Risk Model</th><th>Risk Label</th><th>Avg MAE</th><th>MAE 120</th><th>AUROC</th><th>AUPRC</th><th>Recall</th><th>FAR</th></tr></thead>
        <tbody>{rows.map((r, i) => {
          const isBestMae = Number(r.avg_multi_horizon_mae) === bestMae;
          const isBestCombined = r.risk_label === 'respiratory_risk_120s' && Number(r.auroc) === bestCombined;
          const isBestSpo2 = r.risk_label === 'spo2_drop_risk_120s' && Number(r.auroc) === bestSpo2;
          return <tr key={i} className={`border-t border-slate-100 ${isBestMae || isBestCombined || isBestSpo2 ? 'bg-emerald-50/60' : ''}`}>
            <td>{readable(r.rr_model)}</td><td>{readable(r.risk_model)}</td><td>{readable(r.risk_label)}</td>
            <td>{num(r.avg_multi_horizon_mae)}</td><td>{num(r.mae_120s)}</td><td>{num(r.auroc, 3)}</td><td>{num(r.auprc, 3)}</td><td>{pct(r.recall)}</td><td>{pct(r.false_alarm_rate)}</td>
          </tr>;
        })}</tbody>
      </table>
    </div>
  );
}

function num(v: any, d = 2) {
  const n = Number(v);
  return Number.isFinite(n) ? n.toFixed(d) : '-';
}

function pct(v: any) {
  const n = Number(v);
  return Number.isFinite(n) ? `${(n * 100).toFixed(1)}%` : '-';
}
