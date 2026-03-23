import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom'
import Sidebar from './components/Sidebar'
import StatusBar from './components/StatusBar'
import PipelinePage from './pages/PipelinePage'
import DatasetsPage from './pages/DatasetsPage'
import ExperimentsPage from './pages/ExperimentsPage'
import MonitoringPage from './pages/MonitoringPage'
import PredictPage from './pages/PredictPage'

export default function App() {
  return (
    <BrowserRouter>
      <div className="flex h-screen bg-slate-950 text-slate-100 overflow-hidden">
        <Sidebar />
        <div className="flex-1 flex flex-col overflow-hidden min-w-0">
          <StatusBar />
          <main className="flex-1 overflow-y-auto p-6">
            <Routes>
              <Route path="/" element={<Navigate to="/pipeline" replace />} />
              <Route path="/pipeline" element={<PipelinePage />} />
              <Route path="/datasets" element={<DatasetsPage />} />
              <Route path="/experiments" element={<ExperimentsPage />} />
              <Route path="/monitoring" element={<MonitoringPage />} />
              <Route path="/predict" element={<PredictPage />} />
            </Routes>
          </main>
        </div>
      </div>
    </BrowserRouter>
  )
}
