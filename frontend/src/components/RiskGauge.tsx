export default function RiskGauge({ score, status, threshold, policyMode, consecutive, qualityGate }: { score: number; status: string; threshold: number; policyMode: string; consecutive: number; qualityGate: boolean }) {
  const pct = Math.round(score * 100);
  const color = status === 'warning' ? '#dc2626' : status === 'watch' ? '#d97706' : '#0f766e';
  return (
    <div className="panel p-4">
      <div className="section-title">Risk Status</div>
      <div className="mt-3 h-3 rounded bg-slate-200"><div className="h-3 rounded" style={{ width: `${Math.min(100, pct)}%`, background: color }} /></div>
      <div className="mt-3 flex items-end justify-between">
        <div className="text-3xl font-semibold" style={{ color }}>{pct}%</div>
        <div className="rounded px-2 py-1 text-xs font-semibold capitalize" style={{ background: `${color}18`, color }}>{status}</div>
      </div>
      <div className="mt-4 grid grid-cols-2 gap-2 text-sm">
        <span className="text-slate-500">Threshold</span><span className="font-medium">{threshold.toFixed(2)}</span>
        <span className="text-slate-500">Policy mode</span><span className="font-medium capitalize">{policyMode.replace('_', ' ')}</span>
        <span className="text-slate-500">Confirmation</span><span className="font-medium">{consecutive} window{consecutive > 1 ? 's' : ''}</span>
        <span className="text-slate-500">Quality gate</span><span className="font-medium">{qualityGate ? 'Enabled' : 'Disabled'}</span>
      </div>
    </div>
  );
}

