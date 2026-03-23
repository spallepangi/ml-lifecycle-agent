import { useEffect, useState } from 'react'
import { listRuns, getRun } from '../api/client'
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer,
} from 'recharts'

const KEY_METRICS = ['f1_weighted', 'roc_auc', 'accuracy', 'precision_weighted', 'recall_weighted']

export default function ExperimentsPage() {
  const [runs, setRuns] = useState([])
  const [loading, setLoading] = useState(true)
  const [selected, setSelected] = useState(null)
  const [detail, setDetail] = useState(null)
  const [sortKey, setSortKey] = useState('start_time')
  const [sortDir, setSortDir] = useState('desc')
  const [err, setErr] = useState(null)

  useEffect(() => {
    listRuns()
      .then((r) => setRuns(r.data))
      .catch((e) => setErr(e.message))
      .finally(() => setLoading(false))
  }, [])

  const handleSort = (key) => {
    if (key === sortKey) setSortDir((d) => (d === 'asc' ? 'desc' : 'asc'))
    else { setSortKey(key); setSortDir('desc') }
  }

  const handleSelect = async (run) => {
    setSelected(run.run_id)
    try {
      const { data } = await getRun(run.run_id)
      setDetail(data)
    } catch (e) {
      setDetail(run)
    }
  }

  const sorted = [...runs].sort((a, b) => {
    let av = a.metrics?.[sortKey] ?? a[sortKey] ?? ''
    let bv = b.metrics?.[sortKey] ?? b[sortKey] ?? ''
    if (typeof av === 'string') av = av.toLowerCase()
    if (typeof bv === 'string') bv = bv.toLowerCase()
    return sortDir === 'asc' ? (av > bv ? 1 : -1) : (av < bv ? 1 : -1)
  })

  const SortIcon = ({ k }) => {
    if (k !== sortKey) return <span className="text-slate-700 ml-1">↕</span>
    return <span className="text-indigo-400 ml-1">{sortDir === 'asc' ? '↑' : '↓'}</span>
  }

  const chartData = detail
    ? Object.entries(detail.metrics)
        .filter(([, v]) => typeof v === 'number')
        .map(([k, v]) => ({ name: k.replace(/_/g, ' '), value: parseFloat(v.toFixed(4)) }))
        .slice(0, 12)
    : []

  return (
    <div className="space-y-6">
      <h1 className="text-xl font-semibold text-slate-100">Experiments</h1>

      {err && <p className="text-sm text-red-400 bg-red-900/20 rounded-lg px-4 py-2">{err}</p>}

      <div className="flex gap-6">
        {/* Runs table */}
        <div className="flex-1 min-w-0 bg-slate-800 rounded-xl overflow-hidden">
          <div className="px-4 py-3 border-b border-slate-700 flex items-center justify-between">
            <h2 className="text-xs font-semibold text-slate-400 uppercase tracking-wider">
              MLflow Runs ({runs.length})
            </h2>
            {loading && <span className="text-xs text-slate-500">Loading…</span>}
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="text-left text-slate-500 border-b border-slate-700">
                  <th className="px-4 py-2 font-medium">Run ID</th>
                  <th
                    className="px-4 py-2 font-medium cursor-pointer hover:text-slate-300"
                    onClick={() => handleSort('f1_weighted')}
                  >
                    F1 <SortIcon k="f1_weighted" />
                  </th>
                  <th
                    className="px-4 py-2 font-medium cursor-pointer hover:text-slate-300"
                    onClick={() => handleSort('roc_auc')}
                  >
                    ROC-AUC <SortIcon k="roc_auc" />
                  </th>
                  <th
                    className="px-4 py-2 font-medium cursor-pointer hover:text-slate-300"
                    onClick={() => handleSort('accuracy')}
                  >
                    Accuracy <SortIcon k="accuracy" />
                  </th>
                  <th className="px-4 py-2 font-medium">Status</th>
                  <th
                    className="px-4 py-2 font-medium cursor-pointer hover:text-slate-300"
                    onClick={() => handleSort('start_time')}
                  >
                    Started <SortIcon k="start_time" />
                  </th>
                </tr>
              </thead>
              <tbody>
                {sorted.map((run) => (
                  <tr
                    key={run.run_id}
                    onClick={() => handleSelect(run)}
                    className={`border-b border-slate-700/40 cursor-pointer transition-colors ${
                      selected === run.run_id ? 'bg-indigo-900/30' : 'hover:bg-slate-700/40'
                    }`}
                  >
                    <td className="px-4 py-2.5 font-mono text-indigo-400">
                      {run.run_id?.slice(0, 8)}…
                    </td>
                    <td className="px-4 py-2.5 text-slate-200">
                      {run.metrics?.f1_weighted?.toFixed(4) ?? '—'}
                    </td>
                    <td className="px-4 py-2.5 text-slate-200">
                      {run.metrics?.roc_auc?.toFixed(4) ?? '—'}
                    </td>
                    <td className="px-4 py-2.5 text-slate-200">
                      {run.metrics?.accuracy?.toFixed(4) ?? '—'}
                    </td>
                    <td className="px-4 py-2.5">
                      <span
                        className={`px-1.5 py-0.5 rounded text-xs ${
                          run.status === 'FINISHED'
                            ? 'bg-green-900/50 text-green-400'
                            : run.status === 'FAILED'
                            ? 'bg-red-900/50 text-red-400'
                            : 'bg-slate-700 text-slate-400'
                        }`}
                      >
                        {run.status}
                      </span>
                    </td>
                    <td className="px-4 py-2.5 text-slate-500">
                      {run.start_time ? new Date(run.start_time).toLocaleString() : '—'}
                    </td>
                  </tr>
                ))}
                {!loading && runs.length === 0 && (
                  <tr>
                    <td colSpan={6} className="px-4 py-8 text-center text-slate-600">
                      No MLflow runs found. Run the pipeline first.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>

        {/* Detail panel */}
        {detail && (
          <div className="w-80 shrink-0 space-y-4">
            <div className="bg-slate-800 rounded-xl p-4">
              <h3 className="text-xs font-semibold text-slate-400 uppercase tracking-wider mb-3">
                Run Detail
              </h3>
              <p className="text-xs font-mono text-indigo-400 mb-3 break-all">{detail.run_id}</p>

              <div className="space-y-1.5 mb-4">
                {KEY_METRICS.filter((k) => detail.metrics?.[k] != null).map((k) => (
                  <div key={k} className="flex justify-between">
                    <span className="text-xs text-slate-400">{k.replace(/_/g, ' ')}</span>
                    <span className="text-xs font-mono text-slate-200">
                      {detail.metrics[k].toFixed(4)}
                    </span>
                  </div>
                ))}
              </div>

              {Object.keys(detail.params || {}).length > 0 && (
                <>
                  <div className="text-xs font-semibold text-slate-500 uppercase tracking-wider mb-2 mt-4">
                    Params
                  </div>
                  <div className="space-y-1">
                    {Object.entries(detail.params).slice(0, 10).map(([k, v]) => (
                      <div key={k} className="flex justify-between gap-2">
                        <span className="text-xs text-slate-500 truncate">{k}</span>
                        <span className="text-xs font-mono text-slate-300 shrink-0">{String(v)}</span>
                      </div>
                    ))}
                  </div>
                </>
              )}
            </div>

            {/* Metrics chart */}
            {chartData.length > 0 && (
              <div className="bg-slate-800 rounded-xl p-4">
                <h3 className="text-xs font-semibold text-slate-400 uppercase tracking-wider mb-3">
                  Metrics
                </h3>
                <ResponsiveContainer width="100%" height={180}>
                  <BarChart data={chartData} margin={{ left: -10 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis
                      dataKey="name"
                      tick={{ fill: '#64748b', fontSize: 9 }}
                      angle={-35}
                      textAnchor="end"
                      height={45}
                    />
                    <YAxis tick={{ fill: '#64748b', fontSize: 9 }} domain={[0, 1]} />
                    <Tooltip
                      contentStyle={{ backgroundColor: '#1e293b', border: '1px solid #334155', borderRadius: 8 }}
                      labelStyle={{ color: '#94a3b8' }}
                      itemStyle={{ color: '#a5b4fc' }}
                    />
                    <Bar dataKey="value" fill="#6366f1" radius={[3, 3, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  )
}
