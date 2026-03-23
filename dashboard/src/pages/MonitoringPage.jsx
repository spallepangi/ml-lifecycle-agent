import { useEffect, useState } from 'react'
import { getDriftSummary, getAlerts, listReports, runDriftCheck } from '../api/client'
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell,
} from 'recharts'

export default function MonitoringPage() {
  const [summary, setSummary] = useState(null)
  const [alerts, setAlerts] = useState([])
  const [reports, setReports] = useState([])
  const [running, setRunning] = useState(false)
  const [err, setErr] = useState(null)
  const [msg, setMsg] = useState(null)

  const load = () => {
    getDriftSummary().then((r) => setSummary(r.data)).catch(() => {})
    getAlerts().then((r) => setAlerts(r.data)).catch(() => {})
    listReports().then((r) => setReports(r.data)).catch(() => {})
  }

  useEffect(() => { load() }, [])

  const handleRunDrift = async () => {
    setRunning(true)
    setErr(null)
    setMsg(null)
    try {
      const { data } = await runDriftCheck()
      setSummary({
        has_data: true,
        feature_drift_scores: data.feature_drift_scores,
        feature_drift_detected: data.feature_drift_detected,
        share_drifted_features: data.share_drifted_features,
        n_drifted_features: data.n_drifted_features,
        n_features: data.n_features,
        alert_triggered: data.alert_triggered,
        timestamp: data.timestamp,
      })
      setMsg('Drift check complete')
      load()
    } catch (e) {
      setErr(e.response?.data?.detail || e.message)
    } finally {
      setRunning(false)
    }
  }

  const driftChartData = summary?.feature_drift_scores
    ? Object.entries(summary.feature_drift_scores)
        .map(([name, score]) => ({
          name,
          score: parseFloat(score.toFixed(4)),
          drifted: summary.feature_drift_detected?.[name] ?? false,
        }))
        .sort((a, b) => b.score - a.score)
    : []

  const share = summary?.share_drifted_features

  return (
    <div className="max-w-4xl space-y-6">
      <div className="flex items-center justify-between">
        <h1 className="text-xl font-semibold text-slate-100">Monitoring</h1>
        <button
          onClick={handleRunDrift}
          disabled={running}
          className="px-4 py-2 bg-indigo-600 hover:bg-indigo-500 disabled:bg-slate-700 disabled:text-slate-500 text-white rounded-lg text-sm font-medium transition-colors"
        >
          {running ? 'Running…' : 'Run Drift Check'}
        </button>
      </div>

      {err && <p className="text-sm text-red-400 bg-red-900/20 rounded-lg px-4 py-2">{err}</p>}
      {msg && <p className="text-sm text-green-400 bg-green-900/20 rounded-lg px-4 py-2">{msg}</p>}

      {/* Alerts */}
      {alerts.length > 0 && (
        <div className="space-y-2">
          {alerts.map((a, i) => (
            <div
              key={i}
              className="flex items-start gap-3 bg-amber-900/20 border border-amber-700/40 rounded-xl px-4 py-3"
            >
              <span className="w-2 h-2 rounded-full bg-amber-400 shrink-0 mt-1" />
              <div>
                <p className="text-sm text-amber-300">{a.message}</p>
                <p className="text-xs text-amber-600 mt-0.5">
                  Source: {a.source} · {a.timestamp ? new Date(a.timestamp).toLocaleString() : ''}
                </p>
              </div>
            </div>
          ))}
        </div>
      )}

      {/* Summary stats */}
      {summary?.has_data && (
        <div className="grid grid-cols-4 gap-3">
          <StatCard label="Features Checked" value={summary.n_features ?? '—'} />
          <StatCard label="Drifted" value={summary.n_drifted_features ?? '—'} accent="text-amber-400" />
          <StatCard
            label="Drift Share"
            value={share != null ? `${(share * 100).toFixed(1)}%` : '—'}
            accent={share > 0.1 ? 'text-red-400' : 'text-green-400'}
          />
          <StatCard
            label="Alert"
            value={summary.alert_triggered ? 'YES' : 'No'}
            accent={summary.alert_triggered ? 'text-red-400' : 'text-green-400'}
          />
        </div>
      )}

      {/* Drift scores chart */}
      {driftChartData.length > 0 ? (
        <div className="bg-slate-800 rounded-xl p-5">
          <h2 className="text-xs font-semibold text-slate-400 uppercase tracking-wider mb-4">
            Feature Drift Scores
          </h2>
          <ResponsiveContainer width="100%" height={Math.max(200, driftChartData.length * 28)}>
            <BarChart data={driftChartData} layout="vertical" margin={{ left: 10 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" horizontal={false} />
              <XAxis
                type="number"
                domain={[0, 1]}
                tick={{ fill: '#64748b', fontSize: 11 }}
                tickLine={false}
              />
              <YAxis
                type="category"
                dataKey="name"
                tick={{ fill: '#94a3b8', fontSize: 11 }}
                width={120}
                tickLine={false}
              />
              <Tooltip
                contentStyle={{ backgroundColor: '#1e293b', border: '1px solid #334155', borderRadius: 8 }}
                labelStyle={{ color: '#94a3b8' }}
                formatter={(v, _n, props) => [
                  v.toFixed(4),
                  props.payload.drifted ? 'Drift Score (DRIFTED)' : 'Drift Score',
                ]}
              />
              <Bar dataKey="score" radius={[0, 3, 3, 0]}>
                {driftChartData.map((entry, i) => (
                  <Cell key={i} fill={entry.drifted ? '#f59e0b' : '#6366f1'} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
          <div className="flex gap-4 mt-3 text-xs text-slate-500">
            <span className="flex items-center gap-1.5">
              <span className="w-3 h-3 rounded-sm bg-indigo-500 inline-block" /> No drift
            </span>
            <span className="flex items-center gap-1.5">
              <span className="w-3 h-3 rounded-sm bg-amber-500 inline-block" /> Drifted
            </span>
          </div>
        </div>
      ) : (
        <div className="bg-slate-800 rounded-xl p-10 text-center text-sm text-slate-600">
          No drift data. Run a drift check or complete the deploy pipeline stage.
        </div>
      )}

      {/* HTML Reports */}
      <div className="bg-slate-800 rounded-xl p-5">
        <h2 className="text-xs font-semibold text-slate-400 uppercase tracking-wider mb-3">
          Evidently HTML Reports
        </h2>
        {reports.length === 0 ? (
          <p className="text-xs text-slate-600">No HTML reports found in reports/monitoring/</p>
        ) : (
          <div className="space-y-2">
            {reports.map((r) => (
              <a
                key={r.filename}
                href={`http://localhost:8080/monitoring/report/${r.filename}`}
                target="_blank"
                rel="noreferrer"
                className="flex items-center justify-between px-3 py-2 rounded-lg hover:bg-slate-700 transition-colors group"
              >
                <span className="text-sm text-indigo-400 group-hover:text-indigo-300">{r.filename}</span>
                <span className="text-xs text-slate-500">{(r.size_bytes / 1024).toFixed(1)} KB</span>
              </a>
            ))}
          </div>
        )}
      </div>
    </div>
  )
}

function StatCard({ label, value, accent = 'text-slate-100' }) {
  return (
    <div className="bg-slate-800 rounded-xl px-4 py-3">
      <div className="text-xs text-slate-400 mb-1">{label}</div>
      <div className={`text-xl font-semibold ${accent}`}>{value}</div>
    </div>
  )
}
