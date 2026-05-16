export default function MetricCard({ label, value, unit }: { label: string; value: string | number; unit?: string }) {
  return <div className="panel p-4"><div className="text-xs uppercase tracking-wide text-slate-500">{label}</div><div className="mt-2 text-2xl font-semibold text-slate-900">{value}<span className="ml-1 text-sm font-normal text-slate-500">{unit}</span></div></div>;
}

