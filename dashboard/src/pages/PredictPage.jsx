import { useEffect, useState } from 'react'
import { getSchema, predict } from '../api/client'
import { RadialBarChart, RadialBar, PolarAngleAxis } from 'recharts'

export default function PredictPage() {
  const [schema, setSchema] = useState(null)
  const [form, setForm] = useState({})
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [err, setErr] = useState(null)
  const [schemaErr, setSchemaErr] = useState(null)

  useEffect(() => {
    getSchema()
      .then(({ data }) => {
        setSchema(data)
        // Pre-fill defaults
        const defaults = {}
        data.feature_names.forEach((f) => { defaults[f] = '' })
        setForm(defaults)
      })
      .catch((e) => setSchemaErr(e.response?.data?.detail || e.message))
  }, [])

  const handleChange = (name, value) => {
    setForm((prev) => ({ ...prev, [name]: value }))
  }

  const handleSubmit = async (e) => {
    e.preventDefault()
    setLoading(true)
    setErr(null)
    setResult(null)
    try {
      const features = {}
      Object.entries(form).forEach(([k, v]) => {
        const num = parseFloat(v)
        features[k] = isNaN(num) ? 0.0 : num
      })
      const { data } = await predict(features)
      setResult(data)
    } catch (e) {
      setErr(e.response?.data?.detail || e.message)
    } finally {
      setLoading(false)
    }
  }

  const handleClear = () => {
    const empty = {}
    schema?.feature_names.forEach((f) => { empty[f] = '' })
    setForm(empty)
    setResult(null)
    setErr(null)
  }

  const prob = result?.probability ?? null
  const gaugeData = prob != null ? [{ value: Math.round(prob * 100) }] : []

  return (
    <div className="max-w-4xl space-y-6">
      <h1 className="text-xl font-semibold text-slate-100">Predict</h1>

      {schemaErr && (
        <div className="bg-red-900/20 border border-red-700/40 rounded-xl px-4 py-3 text-sm text-red-400">
          Could not load feature schema: {schemaErr}
        </div>
      )}

      {schema && (
        <div className="grid grid-cols-3 gap-6">
          {/* Form */}
          <div className="col-span-2 bg-slate-800 rounded-xl p-6">
            <div className="flex items-center justify-between mb-4">
              <h2 className="text-xs font-semibold text-slate-400 uppercase tracking-wider">
                {schema.model_type} · {schema.task} · {schema.n_features} features
              </h2>
              <button
                type="button"
                onClick={handleClear}
                className="text-xs text-slate-500 hover:text-slate-300 transition-colors"
              >
                Clear
              </button>
            </div>

            <form onSubmit={handleSubmit}>
              <div className="grid grid-cols-2 gap-3 mb-5">
                {schema.feature_names.map((name) => (
                  <div key={name}>
                    <label className="block text-xs text-slate-400 mb-1 truncate" title={name}>
                      {name}
                    </label>
                    <input
                      type="number"
                      step="any"
                      value={form[name] ?? ''}
                      onChange={(e) => handleChange(name, e.target.value)}
                      placeholder="0.0"
                      className="w-full bg-slate-700 border border-slate-600 rounded-lg px-3 py-2 text-sm text-slate-100 focus:outline-none focus:border-indigo-500 placeholder-slate-600"
                    />
                  </div>
                ))}
              </div>

              {err && (
                <p className="text-sm text-red-400 bg-red-900/20 rounded-lg px-3 py-2 mb-3">{err}</p>
              )}

              <button
                type="submit"
                disabled={loading}
                className="w-full py-2.5 bg-indigo-600 hover:bg-indigo-500 disabled:bg-slate-700 disabled:text-slate-500 text-white rounded-lg text-sm font-medium transition-colors"
              >
                {loading ? 'Predicting…' : 'Predict'}
              </button>
            </form>
          </div>

          {/* Result panel */}
          <div className="space-y-4">
            {result ? (
              <>
                <div className="bg-slate-800 rounded-xl p-5 text-center">
                  <p className="text-xs text-slate-400 mb-2">Prediction</p>
                  <p className="text-4xl font-bold text-indigo-400 mb-1">{result.prediction}</p>
                  <p className="text-xs text-slate-500">{result.model_type}</p>
                </div>

                {prob != null && (
                  <div className="bg-slate-800 rounded-xl p-5 text-center">
                    <p className="text-xs text-slate-400 mb-2">Confidence</p>
                    <div className="flex justify-center">
                      <div className="relative">
                        <RadialBarChart
                          width={140}
                          height={140}
                          innerRadius="65%"
                          outerRadius="85%"
                          data={gaugeData}
                          startAngle={90}
                          endAngle={-270}
                        >
                          <PolarAngleAxis type="number" domain={[0, 100]} tick={false} />
                          <RadialBar
                            dataKey="value"
                            cornerRadius={6}
                            fill="#6366f1"
                            background={{ fill: '#1e293b' }}
                          />
                        </RadialBarChart>
                        <div className="absolute inset-0 flex items-center justify-center">
                          <span className="text-xl font-bold text-slate-100">
                            {Math.round(prob * 100)}%
                          </span>
                        </div>
                      </div>
                    </div>
                  </div>
                )}

                <div className="bg-slate-800 rounded-xl p-4 space-y-1.5">
                  <div className="flex justify-between text-xs">
                    <span className="text-slate-400">Model version</span>
                    <span className="text-slate-200 font-mono">{result.model_version}</span>
                  </div>
                  <div className="flex justify-between text-xs">
                    <span className="text-slate-400">Model type</span>
                    <span className="text-slate-200">{result.model_type}</span>
                  </div>
                </div>
              </>
            ) : (
              <div className="bg-slate-800 rounded-xl p-10 flex items-center justify-center text-sm text-slate-600">
                Fill in features and click Predict
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  )
}
