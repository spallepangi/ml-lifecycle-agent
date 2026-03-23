import { useCallback, useEffect, useRef, useState } from 'react'
import { listDatasets, profileDataset, uploadDataset } from '../api/client'

export default function DatasetsPage() {
  const [datasets, setDatasets] = useState([])
  const [profile, setProfile] = useState(null)
  const [loading, setLoading] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [dragging, setDragging] = useState(false)
  const [err, setErr] = useState(null)
  const inputRef = useRef(null)

  const fetchList = () =>
    listDatasets().then((r) => setDatasets(r.data)).catch(() => {})

  useEffect(() => { fetchList() }, [])

  const handleProfile = async (filename) => {
    setLoading(true)
    setErr(null)
    try {
      const { data } = await profileDataset(filename)
      setProfile(data)
    } catch (e) {
      setErr(e.response?.data?.detail || e.message)
    } finally {
      setLoading(false)
    }
  }

  const doUpload = async (file) => {
    setUploading(true)
    setErr(null)
    try {
      const { data } = await uploadDataset(file)
      setProfile(data)
      fetchList()
    } catch (e) {
      setErr(e.response?.data?.detail || e.message)
    } finally {
      setUploading(false)
    }
  }

  const onDrop = useCallback((e) => {
    e.preventDefault()
    setDragging(false)
    const file = e.dataTransfer.files[0]
    if (file) doUpload(file)
  }, [])

  const onDragOver = (e) => { e.preventDefault(); setDragging(true) }
  const onDragLeave = () => setDragging(false)

  const fmt = (bytes) => bytes > 1024 ? `${(bytes / 1024).toFixed(1)} KB` : `${bytes} B`

  return (
    <div className="max-w-5xl space-y-6">
      <h1 className="text-xl font-semibold text-slate-100">Datasets</h1>

      {/* Drop zone */}
      <div
        onDrop={onDrop}
        onDragOver={onDragOver}
        onDragLeave={onDragLeave}
        onClick={() => inputRef.current?.click()}
        className={`border-2 border-dashed rounded-xl p-10 text-center cursor-pointer transition-colors ${
          dragging ? 'border-indigo-500 bg-indigo-950/30' : 'border-slate-700 hover:border-slate-500'
        }`}
      >
        <input
          ref={inputRef}
          type="file"
          accept=".csv,.parquet,.json,.xlsx"
          className="hidden"
          onChange={(e) => e.target.files[0] && doUpload(e.target.files[0])}
        />
        <div className="text-slate-400 text-sm">
          {uploading ? 'Uploading…' : 'Drop a CSV, Parquet, JSON, or Excel file here, or click to browse'}
        </div>
        <div className="text-xs text-slate-600 mt-1">Saved to data/raw/ and profiled automatically</div>
      </div>

      {err && <p className="text-sm text-red-400 bg-red-900/20 rounded-lg px-4 py-2">{err}</p>}

      <div className="grid grid-cols-3 gap-6">
        {/* File list */}
        <div className="bg-slate-800 rounded-xl p-4 space-y-2">
          <h2 className="text-xs font-semibold text-slate-400 uppercase tracking-wider mb-3">data/raw/</h2>
          {datasets.length === 0 && (
            <p className="text-xs text-slate-600">No datasets found</p>
          )}
          {datasets.map((d) => (
            <button
              key={d.filename}
              onClick={() => handleProfile(d.filename)}
              className={`w-full text-left px-3 py-2 rounded-lg text-sm transition-colors ${
                profile?.filename === d.filename
                  ? 'bg-indigo-600 text-white'
                  : 'text-slate-300 hover:bg-slate-700'
              }`}
            >
              <div className="truncate">{d.filename}</div>
              <div className="text-xs text-slate-500">{fmt(d.size_bytes)}</div>
            </button>
          ))}
        </div>

        {/* Profile panel */}
        <div className="col-span-2">
          {loading && <div className="text-sm text-slate-400 py-10 text-center">Profiling…</div>}

          {profile && !loading && (
            <div className="space-y-4">
              {/* Shape */}
              <div className="grid grid-cols-2 gap-3">
                <StatCard label="Rows" value={profile.shape.rows.toLocaleString()} />
                <StatCard label="Columns" value={profile.shape.columns} />
              </div>

              {/* Dtypes + nulls table */}
              <div className="bg-slate-800 rounded-xl overflow-hidden">
                <div className="px-4 py-3 border-b border-slate-700">
                  <h3 className="text-xs font-semibold text-slate-400 uppercase tracking-wider">Schema</h3>
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full text-xs">
                    <thead>
                      <tr className="text-left text-slate-500 border-b border-slate-700">
                        <th className="px-4 py-2 font-medium">Column</th>
                        <th className="px-4 py-2 font-medium">Type</th>
                        <th className="px-4 py-2 font-medium text-right">Nulls</th>
                        <th className="px-4 py-2 font-medium text-right">Null %</th>
                      </tr>
                    </thead>
                    <tbody>
                      {profile.columns.map((col) => (
                        <tr key={col} className="border-b border-slate-700/50 hover:bg-slate-700/30">
                          <td className="px-4 py-2 font-mono text-slate-200">{col}</td>
                          <td className="px-4 py-2 text-indigo-400">{profile.dtypes[col]}</td>
                          <td className="px-4 py-2 text-right text-slate-400">{profile.null_counts[col]}</td>
                          <td className="px-4 py-2 text-right">
                            <span className={profile.null_pct[col] > 10 ? 'text-amber-400' : 'text-slate-500'}>
                              {profile.null_pct[col]}%
                            </span>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              {/* Sample rows */}
              {profile.sample_rows.length > 0 && (
                <div className="bg-slate-800 rounded-xl overflow-hidden">
                  <div className="px-4 py-3 border-b border-slate-700">
                    <h3 className="text-xs font-semibold text-slate-400 uppercase tracking-wider">
                      Sample Rows (5)
                    </h3>
                  </div>
                  <div className="overflow-x-auto">
                    <table className="text-xs w-full">
                      <thead>
                        <tr className="text-left text-slate-500 border-b border-slate-700">
                          {profile.columns.map((col) => (
                            <th key={col} className="px-3 py-2 font-medium whitespace-nowrap">{col}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {profile.sample_rows.map((row, i) => (
                          <tr key={i} className="border-b border-slate-700/30 hover:bg-slate-700/20">
                            {profile.columns.map((col) => (
                              <td key={col} className="px-3 py-1.5 text-slate-300 whitespace-nowrap max-w-[120px] truncate">
                                {row[col]}
                              </td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </div>
          )}

          {!profile && !loading && (
            <div className="flex items-center justify-center h-48 text-sm text-slate-600">
              Select a dataset to view its profile
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

function StatCard({ label, value }) {
  return (
    <div className="bg-slate-800 rounded-xl px-4 py-3">
      <div className="text-xs text-slate-400 mb-1">{label}</div>
      <div className="text-2xl font-semibold text-slate-100">{value}</div>
    </div>
  )
}
