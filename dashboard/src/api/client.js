import axios from 'axios'

const api = axios.create({
  baseURL: 'http://localhost:8080',
  timeout: 30000,
})

// Health & schema
export const getHealth = () => api.get('/health')
export const getSchema = () => api.get('/schema')

// Pipeline
export const runPipeline = (data) => api.post('/pipeline/run', data)
export const listPipelineRuns = () => api.get('/pipeline/runs')
export const getPipelineStatus = (runId) => api.get(`/pipeline/status/${runId}`)

// Datasets
export const listDatasets = () => api.get('/datasets/list')
export const profileDataset = (filename) => api.get(`/datasets/profile/${filename}`)
export const uploadDataset = (file) => {
  const form = new FormData()
  form.append('file', file)
  return api.post('/datasets/upload', form, {
    headers: { 'Content-Type': 'multipart/form-data' },
  })
}

// Experiments
export const listExperiments = () => api.get('/experiments')
export const listRuns = (experimentName) =>
  api.get('/experiments/runs', experimentName ? { params: { experiment_name: experimentName } } : {})
export const getRun = (runId) => api.get(`/experiments/runs/${runId}`)

// Monitoring
export const getDriftSummary = () => api.get('/monitoring/summary')
export const runDriftCheck = () => api.post('/monitoring/drift')
export const getAlerts = () => api.get('/monitoring/alerts')
export const listReports = () => api.get('/monitoring/report')

// Predict
export const predict = (features) => api.post('/predict', { features })

export default api
