export default function AlertHistoryTable({ alerts }: { alerts: any[] }) {
  return <div className="panel p-4 overflow-auto"><h2 className="font-semibold mb-3">Alert History</h2><table className="w-full text-sm"><thead><tr className="text-left text-slate-500"><th>Time</th><th>Risk</th><th>Status</th><th>Reason</th><th>Quality</th><th>Latency</th></tr></thead><tbody>{alerts.slice(-8).reverse().map((a, i) => <tr key={i} className="border-t border-slate-100"><td>{a.timestamp?.toFixed(1)}</td><td>{a.risk_score?.toFixed(2)}</td><td className="capitalize">{a.alert_status}</td><td>{a.alert_reason}</td><td>{a.signal_quality_score?.toFixed(2)}</td><td>{a.latency_ms?.toFixed(1)} ms</td></tr>)}</tbody></table></div>;
}

