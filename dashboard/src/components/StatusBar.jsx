import { useEffect, useState } from 'react'
import { getHealth } from '../api/client'

export default function StatusBar() {
  const [health, setHealth] = useState(null)
  const [error, setError] = useState(false)

  const check = () => {
    getHealth()
      .then((r) => { setHealth(r.data); setError(false) })
      .catch(() => { setHealth(null); setError(true) })
  }

  useEffect(() => {
    check()
    const id = setInterval(check, 15000)
    return () => clearInterval(id)
  }, [])

  return (
    <header className="h-12 bg-slate-900 border-b border-slate-800 flex items-center px-6 gap-6 shrink-0">
      {/* API status */}
      <div className="flex items-center gap-2">
        <span
          className={`w-2 h-2 rounded-full ${error ? 'bg-red-500' : 'bg-green-400'} ${
            !error ? 'animate-pulse' : ''
          }`}
        />
        <span className="text-xs text-slate-400">
          API {error ? 'offline' : 'online'}
        </span>
      </div>

      {health && (
        <>
          <Divider />
          <Chip label="Model" value={health.model_type} />
          <Divider />
          <Chip label="Version" value={health.model_version} />
          <Divider />
          <Chip label="Features" value={`${health.n_features} features`} />
        </>
      )}

      <div className="ml-auto text-xs text-slate-600">
        ML Lifecycle Agent v1.0
      </div>
    </header>
  )
}

function Divider() {
  return <span className="text-slate-700">|</span>
}

function Chip({ label, value }) {
  return (
    <span className="text-xs text-slate-400">
      <span className="text-slate-600">{label}: </span>
      {value}
    </span>
  )
}
