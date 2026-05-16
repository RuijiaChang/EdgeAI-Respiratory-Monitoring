import axios from 'axios';
import { MonitorCurrent, RecordItem } from '../types/monitoring';

export const api = axios.create({ baseURL: import.meta.env.VITE_API_URL ?? 'http://localhost:8000' });
export const getRecords = async () => (await api.get<RecordItem[]>('/api/records')).data;
export const startReplay = async (record_id: string, speed: number) => (await api.post('/api/replay/start', { record_id, speed, window_sec: 30 })).data;
export const pauseReplay = async () => (await api.post('/api/replay/pause')).data;
export const resetReplay = async () => (await api.post('/api/replay/reset')).data;
export const getCurrent = async () => (await api.get<MonitorCurrent>('/api/monitor/current')).data;
export const getHistory = async () => (await api.get<MonitorCurrent[]>('/api/monitor/history')).data;
export const getWaveform = async () => (await api.get('/api/monitor/waveform?seconds=60')).data;
export const getAlerts = async () => (await api.get<MonitorCurrent[]>('/api/alerts')).data;
export const updatePolicy = async (p: object) => (await api.post('/api/policy/update', p)).data;
export const getModelComparison = async () => (await api.get('/api/evaluation/model-comparison')).data;
export const getLatency = async () => (await api.get('/api/evaluation/latency')).data;
export const getEvaluationSummary = async () => (await api.get('/api/evaluation/summary')).data;
export const getDiagnostics = async () => (await api.get('/api/evaluation/diagnostics')).data;
export const getAlertPolicy = async () => (await api.get('/api/evaluation/alert-policy')).data;
