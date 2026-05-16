import { Line, LineChart, ResponsiveContainer, XAxis, YAxis, Tooltip, CartesianGrid, Label } from 'recharts';

export default function WaveformChart({ data }: { data: Array<{ time_offset: number; ppg: number }> }) {
  return (
    <div className="panel p-4 chart-card">
      <div className="section-title mb-2">Live PPG Waveform</div>
      <ResponsiveContainer>
        <LineChart data={data} margin={{ top: 8, right: 24, bottom: 34, left: 28 }}>
          <CartesianGrid stroke="#edf2f3" />
          <XAxis dataKey="time_offset" type="number" domain={['dataMin', 0]} tickFormatter={(v: number) => `${Math.round(v)}`}>
            <Label value="Time (s)" offset={-22} position="insideBottom" />
          </XAxis>
          <YAxis width={64} domain={['auto', 'auto']}>
            <Label value="Normalized PPG Amplitude" angle={-90} position="insideLeft" offset={-18} style={{ textAnchor: 'middle' }} />
          </YAxis>
          <Tooltip formatter={(value: unknown) => [Number(value ?? 0).toFixed(3), 'Normalized PPG']} labelFormatter={(label: unknown) => `t ${Number(label ?? 0).toFixed(2)}s`} />
          <Line type="linear" dataKey="ppg" stroke="#0f766e" dot={false} strokeWidth={1.6} isAnimationActive={false} />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
