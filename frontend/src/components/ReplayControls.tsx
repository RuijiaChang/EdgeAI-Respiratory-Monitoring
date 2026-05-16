import { Pause, Play, RotateCcw } from 'lucide-react';

export default function ReplayControls({
  records, selected, setSelected, speed, setSpeed, onStart, onPause, onReset,
  threshold, setThreshold, consecutive, setConsecutive, qualityGate, setQualityGate, policyMode, setPolicyMode,
}: any) {
  return (
    <div className="panel p-4">
      <div className="section-title mb-3">Replay Controls</div>
      <div className="grid grid-cols-2 lg:grid-cols-6 gap-3">
        <select className="field col-span-2 lg:col-span-1" value={selected} onChange={(e) => setSelected(e.target.value)}>
          {records.map((r: any) => <option key={r.record_id}>{r.record_id}</option>)}
        </select>
        <select className="field" value={speed} onChange={(e) => setSpeed(Number(e.target.value))}>
          <option value={1}>1x</option><option value={2}>2x</option><option value={5}>5x</option>
        </select>
        <select className="field" value={policyMode} onChange={(e) => setPolicyMode(e.target.value)}>
          <option value="conservative">Conservative</option>
          <option value="balanced">Balanced</option>
          <option value="recall_oriented">Recall-oriented</option>
        </select>
        <select className="field" value={consecutive} onChange={(e) => setConsecutive(Number(e.target.value))}>
          <option value={1}>1 window</option><option value={2}>2 windows</option><option value={3}>3 windows</option><option value={4}>4 windows</option>
        </select>
        <button className="btn primary" onClick={onStart}><Play size={16}/>Start</button>
        <div className="flex gap-2">
          <button className="btn flex-1" onClick={onPause}><Pause size={16}/></button>
          <button className="btn flex-1" onClick={onReset}><RotateCcw size={16}/></button>
        </div>
      </div>
      <div className="mt-3 grid grid-cols-1 lg:grid-cols-3 gap-3">
        <label className="text-sm text-slate-600 lg:col-span-2">Risk threshold <span className="font-semibold text-slate-900">{threshold.toFixed(2)}</span>
          <input className="w-full accent-teal-700" type="range" min="0.05" max="0.95" step="0.01" value={threshold} onChange={(e) => setThreshold(Number(e.target.value))}/>
        </label>
        <label className="text-sm flex items-center gap-2 text-slate-700"><input type="checkbox" checked={qualityGate} onChange={(e) => setQualityGate(e.target.checked)}/> Quality gate enabled</label>
      </div>
    </div>
  );
}

