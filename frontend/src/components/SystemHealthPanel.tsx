export default function SystemHealthPanel({ current, latency }: { current: any; latency: any }) {
  return <div className="panel p-4"><h2 className="font-semibold mb-3">System Health</h2><div className="grid grid-cols-2 gap-3 text-sm"><div>Backend</div><div className="font-medium text-emerald-700">ok</div><div>Model</div><div>{current?.model_name ?? 'baseline'}</div><div>Current latency</div><div>{current?.latency_ms?.toFixed(1) ?? '-'} ms</div><div>P99 latency</div><div>{latency?.p99_ms?.toFixed?.(1) ?? '-'} ms</div></div></div>;
}

