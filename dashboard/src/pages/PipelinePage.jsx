import { useEffect, useRef, useState } from 'react'
import { listDatasets, runPipeline, getPipelineStatus } from '../api/client'

const ALL_STAGES = ['ingest', 'features', 'train', 'deploy']

const STATUS_DOT = {
  pending: 'bg-slate-600',
  running: 'bg-yellow-400 animate-pulse',
  completed: 'bg-green-400',
  failed: 'bg-red-500',
  skipped: 'bg-slate-700',
}

const STATUS_TEXT = {
  pending: 'text-slate-500',
  running: 'text-yellow-400',
  completed: 'text-green-400',
  failed: 'text-red-400',
  skipped: 'text-slate-600',
}

export default function PipelinePage() {
  const [source, setSource] = useState('data/raw/sample.csv')
  const [target, setTarget] = useState('churn')
  const [stages, setStages] = useState(['ingest', 'features', 'train', 'deploy'])
  const [datasets, setDatasets] = useState([])
  const [runId, setRunId] = useState(null)
  const [runState, setRunState] = useState(null)
  const [logs, setLogs] = useState([])
  const [running, setRunning] = useState(false)
  const [err, setErr] = useState(null)
  const logRef = useRef(null)
  const wsRef = useRef(null)
  const pollRef = useRef(null)

  useEffect(() => {
    listDatasets().then((r) => setDatasets(r.data)).catch(() => {})
  }, [])

  useEffect(() => {
    if (logRef.current) logRef.current.scrollTop = logRef.current.scrollHeight
  }, [logs])

  useEffect(() => {
    if (!runId) return

    // Poll status
    pollRef.current = setInterval(async () => {
      try {
        const { data } = await getPipelineStatus(runId)
        setRunState(data)
        if (data.status === 'completed' || data.status === 'failed') {
          setRunning(false)
          clearInterval(pollRef.current)
        }
      } catch (_) {}
    }, 2000)

    // WebSocket log stream
    const ws = new WebSocket(`ws://localhost:8080/pipeline/logs/${runId}`)
    wsRef.current = ws
    ws.onmessage = (e) => {
      if (e.data === '__DONE__') { ws.close(); return }
      setLogs((prev) => [...prev, e.data])
    }
    ws.onerror = () => setLogs((prev) => [...prev, 'WebSocket error — check server'])

    return () => {
      clearInterval(pollRef.current)
      ws.close()
    }
  }, [runId])

  const handleRun = async () => {
    setErr(null)
    setLogs([])
    setRunState(null)
    setRunning(true)
    try {
      const { data } = await runPipeline({ source, target, stages })
      setRunId(data.run_id)
    } catch (e) {
      setRunning(false)
      setErr(e.response?.data?.detail || e.message)
    }
  }

  const toggleStage = (s) =>
    setStages((prev) => (prev.includes(s) ? prev.filter((x) => x !== s) : [...prev, s]))

  const overallColor = runState
    ? runState.status === 'completed'
      ? 'text-green-400'
      : runState.status === 'failed'
      ? 'text-red-400'
      : 'text-yellow-400'
    : ''

  return (
    <div className="max-w-3xl space-y-6">
      <h1 className="text-xl font-semibold text-slate-100">Pipeline Runner</h1>

      {/* Config */}
      <div className="bg-slate-800 rounded-xl p-6 space-y-5">
        <h2 className="text-xs font-semibold text-slate-400 uppercase tracking-wider">Configuration</h2>

        <div className="grid grid-cols-2 gap-4">
          <div>
            <label className="block text-xs text-slate-400 mb-1.5">Data Source</label>
            <select
              value={source}
              onChange={(e) => setSource(e.target.value)}
              className="w-full bg-slate-700 border border-slate-600 rounded-lg px-3 py-2 text-sm text-slate-100 focus:outline-none focus:border-indigo-500"
            >
              <option value="data/raw/sample.csv">sample.csv (default)</option>
              {datasets.map((d) => (
                <option key={d.filename} value={`data/raw/${d.filename}`}>{d.filename}</option>
              ))}
            </select>
          </div>
          <div>
            <label className="block text-xs text-slate-400 mb-1.5">Target Column</label>
            <input
              value={target}
              onChange={(e) => setTarget(e.target.value)}
              placeholder="churn"
              className="w-full bg-slate-700 border border-slate-600 rounded-lg px-3 py-2 text-sm text-slate-100 focus:outline-none focus:border-indigo-500"
            />
          </div>
        </div>

        <div>
          <label className="block text-xs text-slate-400 mb-2">Stages</label>
          <div className="flex gap-2">
            {ALL_STAGES.map((s) => (
              <button
                key={s}
                onClick={() => toggleStage(s)}
                className={`px-4 py-1.5 rounded-full text-xs font-medium border transition-colors ${
                  stages.includes(s)
                    ? 'bg-indigo-600 border-indigo-600 text-white'
                    : 'border-slate-600 text-slate-400 hover:border-indigo-500 hover:text-slate-200'
                }`}
              >
                {s}
              </button>
            ))}
          </div>
        </div>

        {err && <p className="text-sm text-red-400 bg-red-900/20 rounded-lg px-4 py-2">{err}</p>}

        <button
          onClick={handleRun}
          disabled={running || stages.length === 0}
          className="px-6 py-2 bg-indigo-600 hover:bg-indigo-500 disabled:bg-slate-700 disabled:text-slate-500 text-white rounded-lg text-sm font-medium transition-colors"
        >
          {running ? 'Running…' : 'Run Pipeline'}
        </button>
      </div>

      {/* Stage progress */}
      {runState && (
        <div className="bg-slate-800 rounded-xl p-6 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-xs font-semibold text-slate-400 uppercase tracking-wider">
              Run {runState.run_id}
            </h2>
            <span className={`text-sm font-medium ${overallColor}`}>{runState.status}</span>
          </div>
          <div className="space-y-3">
            {runState.stages.map((st) => (
              <div key={st.name} className="flex items-center gap-3">
                <span className={`w-2 h-2 rounded-full shrink-0 ${STATUS_DOT[st.status] || 'bg-slate-600'}`} />
                <span className="text-sm text-slate-300 w-20">{st.name}</span>
                <span className={`text-xs ${STATUS_TEXT[st.status] || 'text-slate-400'}`}>{st.status}</span>
                {st.error && <span className="text-xs text-red-400 ml-2 truncate">{st.error}</span>}
                {st.elapsed && <span className="text-xs text-slate-500 ml-auto">{st.elapsed}</span>}
              </div>
            ))}
          </div>
          {runState.finished_at && (
            <p className="text-xs text-slate-500">Finished {new Date(runState.finished_at).toLocaleTimeString()}</p>
          )}
        </div>
      )}

      {/* Log terminal */}
      {logs.length > 0 && (
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-4">
          <div className="flex items-center justify-between mb-3">
            <h2 className="text-xs font-semibold text-slate-500 uppercase tracking-wider">Log Stream</h2>
            <span className="text-xs text-slate-600">{logs.length} lines</span>
          </div>
          <div
            ref={logRef}
            className="font-mono text-xs text-green-400 h-64 overflow-y-auto leading-5 space-y-0.5"
          >
            {logs.map((line, i) => (
              <div key={i} className="whitespace-pre-wrap break-all">{line}</div>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}
