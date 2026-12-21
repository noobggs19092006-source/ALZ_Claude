import { useState, useEffect } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import Sidebar from './components/Sidebar'
import ImageUploader from './components/ImageUploader'
import ResultsView from './components/ResultsView'
import Header from './components/Header'
import BatchView from './components/BatchView'
import {
  Brain, AlertCircle, Stethoscope, Zap, Play,
  Scan, Layers, RotateCcw
} from 'lucide-react'

const LOADING_STEPS = [
  { id: 0, label: 'Uploading scan…',          duration: 400 },
  { id: 1, label: 'Preprocessing MRI…',       duration: 600 },
  { id: 2, label: 'Running ensemble inference…', duration: 0 },
  { id: 3, label: 'Generating XAI maps…',     duration: 500 },
]

const STAT_ITEMS = [
  { value: '98.67%', label: 'Test Accuracy',    color: 'from-blue-500 to-cyan-400' },
  { value: '3',      label: 'Ensemble Models',  color: 'from-violet-500 to-indigo-400' },
  { value: '4',      label: 'AD Stages',        color: 'from-emerald-500 to-teal-400' },
  { value: '<10s',   label: 'Inference Time',   color: 'from-amber-500 to-yellow-400' },
]

export default function App() {
  const [mode, setMode]               = useState('single')
  const [patientData, setPatientData] = useState({ age: 65, gender: 'Male', comorbidities: '' })
  const [selectedFile, setSelectedFile] = useState(null)
  const [prediction, setPrediction]   = useState(null)
  const [loading, setLoading]         = useState(false)
  const [loadingStep, setLoadingStep] = useState(0)
  const [error, setError]             = useState(null)
  const [backendOnline, setBackendOnline] = useState(null)

  // Backend health polling
  useEffect(() => {
    const check = async () => {
      try {
        const res = await fetch('http://localhost:8000/api/health', { signal: AbortSignal.timeout(3000) })
        const data = await res.json()
        setBackendOnline(data.model_loaded === true)
      } catch { setBackendOnline(false) }
    }
    check()
    const interval = setInterval(check, 5000)
    return () => clearInterval(interval)
  }, [])

  const handleFileSelect = (file) => { setSelectedFile(file); setPrediction(null); setError(null) }

  const handleAnalyze = async () => {
    if (!selectedFile) return
    setLoading(true); setLoadingStep(0); setError(null); setPrediction(null)
    const advanceStep = (step, delay) =>
      new Promise(resolve => setTimeout(() => { setLoadingStep(step); resolve() }, delay))
    await advanceStep(1, LOADING_STEPS[0].duration)
    await advanceStep(2, LOADING_STEPS[1].duration)
    const formData = new FormData()
    formData.append('file', selectedFile)
    formData.append('age', patientData.age)
    formData.append('gender', patientData.gender)
    formData.append('comorbidities', patientData.comorbidities)
    try {
      const response = await fetch('http://localhost:8000/api/predict', { method: 'POST', body: formData })
      if (!response.ok) {
        const e = await response.json().catch(() => ({}))
        if (e.detail) {
          if (e.detail.includes('Ollama') || e.detail.includes('Meditron')) {
            throw new Error('Clinical AI unavailable — Meditron LLM is offline. Running with FDA guidelines fallback.')
          }
          throw new Error(e.detail)
        }
        throw new Error(`Server error: ${response.status}`)
      }
      const result = await response.json()
      await advanceStep(3, 300)
      await new Promise(r => setTimeout(r, LOADING_STEPS[3].duration))
      setPrediction(result); setBackendOnline(true)
    } catch (err) {
      let userFriendlyMsg = err.message || 'Failed to connect to backend.'
      // User-friendly error messages for common failure states
      if (err.message?.includes('Failed to fetch') || err.message?.includes('NetworkError')) {
        userFriendlyMsg = 'Backend server is offline. Please start the backend with `python main.py` in the backend folder.'
      } else if (err.message?.includes('timeout')) {
        userFriendlyMsg = 'Request timed out. The backend may be busy or offline.'
      } else if (err.message?.includes('Meditron') || err.message?.includes('Ollama')) {
        userFriendlyMsg = 'Meditron LLM is offline. Analysis will use FDA guideline fallback (fully functional).'
      } else if (err.message?.includes('file') || err.message?.includes('upload')) {
        userFriendlyMsg = 'File upload failed. Please ensure the file is a valid MRI scan (PNG/JPG, max 10MB).'
      }
      setError(userFriendlyMsg)
      setPrediction(null); setBackendOnline(false)
    } finally { setLoading(false); setLoadingStep(0) }
  }

  const handleClear = () => { setSelectedFile(null); setPrediction(null); setError(null) }

  return (
    <div className="flex min-h-screen" style={{ background:'#020917' }}>

      {/* Ambient background orbs */}
      <div className="fixed inset-0 pointer-events-none overflow-hidden">
        <div className="absolute -top-40 -left-40 w-96 h-96 rounded-full opacity-[0.06] blur-3xl"
             style={{ background:'radial-gradient(circle, #3b82f6, transparent)' }} />
        <div className="absolute top-1/3 -right-40 w-80 h-80 rounded-full opacity-[0.05] blur-3xl"
             style={{ background:'radial-gradient(circle, #8b5cf6, transparent)' }} />
        <div className="absolute -bottom-20 left-1/3 w-72 h-72 rounded-full opacity-[0.04] blur-3xl"
             style={{ background:'radial-gradient(circle, #22d3ee, transparent)' }} />
      </div>

      <Sidebar patientData={patientData} setPatientData={setPatientData} />

      <div className="flex-1 flex flex-col min-w-0 relative">
        <Header backendOnline={backendOnline} />

        <main className="flex-1 px-6 py-8 overflow-auto">
          <div className="max-w-5xl mx-auto space-y-7">

            {/* ── Hero Section ───────────────────────────────────────────── */}
            <AnimatePresence>
              {!prediction && !loading && !error && (
                <motion.section
                  initial={{ opacity: 0, y: 32 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -20, scale: 0.97 }}
                  transition={{ duration: 0.6, ease: [0.16,1,0.3,1] }}
                  className="text-center pt-6 pb-4"
                >
                  {/* Brain orb */}
                  <div className="flex justify-center mb-7">
                    <div className="relative">
                      <div className="absolute inset-0 rounded-3xl gradient-accent blur-2xl opacity-25 anim-float scale-110" />
                      <div className="relative w-20 h-20 gradient-accent rounded-3xl flex items-center justify-center shadow-2xl anim-neon-pulse">
                        <Brain className="w-10 h-10 text-white" strokeWidth={2} />
                      </div>
                    </div>
                  </div>

                  {/* Title */}
                  <h1 className="font-display text-5xl font-extrabold text-white mb-3 leading-tight tracking-tight">
                    Alzheimer's<br />
                    <span className="text-gradient">Detection System</span>
                  </h1>
                  <p className="text-slate-400 text-lg max-w-2xl mx-auto leading-relaxed mb-8">
                    AI-powered clinical decision support — detect and stage Alzheimer's from MRI scans
                    in under 10 seconds, with full explainability and Meditron LLM personalization.
                  </p>

                  {/* Stats row */}
                  <div className="grid grid-cols-2 md:grid-cols-4 gap-3 max-w-2xl mx-auto mb-8">
                    {STAT_ITEMS.map((s, i) => (
                      <motion.div
                        key={s.label}
                        initial={{ opacity: 0, y: 16 }}
                        animate={{ opacity: 1, y: 0 }}
                        transition={{ delay: 0.1 + i * 0.08, ease: [0.16,1,0.3,1] }}
                        className="rounded-2xl p-4"
                        style={{ background:'rgba(13,28,53,0.6)', border:'1px solid rgba(59,130,246,0.1)' }}
                      >
                        <p className={`text-2xl font-extrabold bg-gradient-to-r ${s.color} bg-clip-text text-transparent`}>{s.value}</p>
                        <p className="text-[11px] text-slate-500 mt-0.5 font-medium uppercase tracking-wider">{s.label}</p>
                      </motion.div>
                    ))}
                  </div>

                  {/* Feature badges */}
                  <div className="flex flex-wrap items-center justify-center gap-2">
                    {[
                      { icon: Zap, label: '3-Model Ensemble', cls: 'badge-primary' },
                      { icon: Brain, label: 'Grad-CAM + EigenCAM', cls: 'badge-violet' },
                      { icon: Stethoscope, label: 'Meditron Clinical AI', cls: 'badge-success' },
                      { icon: AlertCircle, label: '98.67% Accuracy', cls: 'badge-warning' },
                    ].map(({ icon: Icon, label, cls }) => (
                      <span key={label} className={`badge ${cls} text-xs`}>
                        <Icon className="w-3 h-3" /> {label}
                      </span>
                    ))}
                  </div>
                </motion.section>
              )}
            </AnimatePresence>

            {/* ── Mode Toggle ─────────────────────────────────────────────── */}
            <motion.div
              initial={{ opacity: 0, y: 12 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: 0.2, ease: [0.16,1,0.3,1] }}
              className="flex justify-center"
            >
              <div className="p-1 rounded-2xl flex gap-1" style={{ background:'rgba(8,15,30,0.8)', border:'1px solid rgba(59,130,246,0.1)', backdropFilter:'blur(12px)' }}>
                {[
                  { id: 'single', label: 'Single Scan', icon: Scan,   gradient: 'linear-gradient(135deg, #2563eb, #0ea5e9)' },
                  { id: 'batch',  label: 'Batch Triage',icon: Layers, gradient: 'linear-gradient(135deg, #7c3aed, #8b5cf6)' },
                ].map(tab => (
                  <motion.button
                    key={tab.id}
                    onClick={() => { setMode(tab.id); if (tab.id === 'single') handleClear() }}
                    className="relative flex items-center gap-2.5 px-6 py-2.5 rounded-xl text-sm font-semibold transition-colors duration-200"
                    style={{ color: mode === tab.id ? 'white' : '#64748b' }}
                    whileHover={mode !== tab.id ? { color: '#94a3b8' } : {}}
                    whileTap={{ scale: 0.97 }}
                  >
                    {mode === tab.id && (
                      <motion.div
                        layoutId="activeTab"
                        className="absolute inset-0 rounded-xl"
                        style={{ background: tab.gradient, boxShadow: `0 4px 20px ${tab.id === 'single' ? 'rgba(59,130,246,0.3)' : 'rgba(139,92,246,0.3)'}` }}
                        transition={{ type: 'spring', stiffness: 400, damping: 30 }}
                      />
                    )}
                    <tab.icon className="w-4 h-4 relative" />
                    <span className="relative">{tab.label}</span>
                  </motion.button>
                ))}
              </div>
            </motion.div>

            {/* ── Main Content ─────────────────────────────────────────────── */}
            <AnimatePresence mode="wait">
              {mode === 'batch' ? (
                <motion.div key="batch"
                  initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -20 }}
                  transition={{ duration: 0.4, ease: [0.16,1,0.3,1] }}
                >
                  <BatchView patientData={patientData} backendOnline={backendOnline} />
                </motion.div>
              ) : (
                <motion.div key="single"
                  initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -20 }}
                  transition={{ duration: 0.4, ease: [0.16,1,0.3,1] }}
                  className="space-y-6"
                >
                  {/* Upload */}
                  <ImageUploader
                    onFileSelect={handleFileSelect} onClear={handleClear}
                    selectedFile={selectedFile} loading={loading}
                    loadingStep={loadingStep} loadingSteps={LOADING_STEPS}
                    hasPrediction={!!prediction}
                  />

                  {/* Analyze Button */}
                  <AnimatePresence>
                    {selectedFile && !loading && !prediction && (
                      <motion.div
                        initial={{ opacity: 0, y: 16, scale: 0.95 }}
                        animate={{ opacity: 1, y: 0, scale: 1 }}
                        exit={{ opacity: 0, y: -10, scale: 0.95 }}
                        transition={{ duration: 0.35, ease: [0.16,1,0.3,1] }}
                        className="flex justify-center"
                      >
                        <motion.button
                          onClick={handleAnalyze}
                          disabled={!backendOnline}
                          className="relative group flex items-center gap-3 px-12 py-4 rounded-2xl font-bold text-lg text-white overflow-hidden disabled:opacity-40 disabled:cursor-not-allowed"
                          style={{ background: 'linear-gradient(135deg, #2563eb 0%, #0ea5e9 60%, #22d3ee 100%)', boxShadow:'0 8px 40px rgba(59,130,246,0.4), 0 0 0 1px rgba(59,130,246,0.2)' }}
                          whileHover={backendOnline ? { scale: 1.04, boxShadow:'0 12px 60px rgba(59,130,246,0.6), 0 0 60px rgba(34,211,238,0.2)' } : {}}
                          whileTap={backendOnline ? { scale: 0.97 } : {}}
                        >
                          {/* Shimmer sweep */}
                          <span className="absolute inset-0 bg-gradient-to-r from-transparent via-white/20 to-transparent -translate-x-full group-hover:translate-x-full transition-transform duration-700" />
                          {/* Pulse rings */}
                          <motion.span
                            className="absolute inset-0 rounded-2xl border-2 border-cyan-400/30"
                            animate={{ scale: [1, 1.05, 1], opacity: [0.5, 0, 0.5] }}
                            transition={{ duration: 2.5, repeat: Infinity }}
                          />
                          <Play className="w-5 h-5 relative fill-white" />
                          <span className="relative">Run Analysis</span>
                        </motion.button>
                      </motion.div>
                    )}
                  </AnimatePresence>

                  {/* Error */}
                  <AnimatePresence>
                    {error && (
                      <motion.div
                        initial={{ opacity: 0, y: -12 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -12 }}
                        className="result-card"
                        style={{ borderColor:'rgba(239,68,68,0.2)', background:'linear-gradient(135deg, rgba(239,68,68,0.07) 0%, rgba(13,28,53,0.95) 100%)' }}
                      >
                        <div className="flex items-start gap-4">
                          <div className="w-11 h-11 rounded-xl flex items-center justify-center flex-shrink-0" style={{ background:'linear-gradient(135deg, #dc2626, #ef4444)', boxShadow:'0 0 20px rgba(239,68,68,0.3)' }}>
                            <AlertCircle className="w-5 h-5 text-white" />
                          </div>
                          <div className="flex-1">
                            <h3 className="font-bold text-white mb-1.5">Analysis Failed</h3>
                            <p className="text-red-300/80 text-sm">{error}</p>
                            <div className="mt-4 space-y-2">
                              {/* Context-aware troubleshooting */}
                              {error.includes('offline') || error.includes('NetworkError') || error.includes('Failed to fetch') ? (
                                <div className="p-3 rounded-xl text-xs font-mono space-y-1" style={{ background:'rgba(2,9,23,0.6)', border:'1px solid rgba(59,130,246,0.15)' }}>
                                  <p className="text-blue-400/80 font-semibold">Backend Server Offline</p>
                                  <p className="text-slate-500">Start the FastAPI backend:</p>
                                  <code className="text-emerald-400/80 block bg-slate-900/50 p-2 rounded">cd backend && python main.py</code>
                                  <p className="text-slate-500 mt-2">Verify with:</p>
                                  <code className="text-cyan-400/80 block bg-slate-900/50 p-2 rounded">curl http://localhost:8000/api/health</code>
                                </div>
                              ) : error.includes('Meditron') || error.includes('LLM') ? (
                                <div className="p-3 rounded-xl text-xs font-mono space-y-1" style={{ background:'rgba(16,185,129,0.1)', border:'1px solid rgba(16,185,129,0.2)' }}>
                                  <p className="text-emerald-400/80 font-semibold">LLM Offline — Using Fallback</p>
                                  <p className="text-slate-500">Meditron LLM is unavailable. Analysis continues with FDA/NIA-AA guidelines.</p>
                                  <p className="text-slate-500 mt-2">To enable LLM features:</p>
                                  <code className="text-emerald-400/80 block bg-slate-900/50 p-2 rounded">ollama serve && ollama pull meditron</code>
                                </div>
                              ) : error.includes('timeout') ? (
                                <div className="p-3 rounded-xl text-xs font-mono space-y-1" style={{ background:'rgba(245,158,11,0.1)', border:'1px solid rgba(245,158,11,0.2)' }}>
                                  <p className="text-amber-400/80 font-semibold">Request Timeout</p>
                                  <p className="text-slate-500">The backend is taking too long to respond.</p>
                                  <p className="text-slate-500 mt-2">Try:</p>
                                  <ul className="text-slate-400/70 list-disc list-inside space-y-0.5">
                                    <li>Check if backend is still running</li>
                                    <li>Reduce image size if >5MB</li>
                                    <li>Restart backend server</li>
                                  </ul>
                                </div>
                              ) : error.includes('file') || error.includes('upload') ? (
                                <div className="p-3 rounded-xl text-xs font-mono space-y-1" style={{ background:'rgba(139,92,246,0.1)', border:'1px solid rgba(139,92,246,0.2)' }}>
                                  <p className="text-violet-400/80 font-semibold">File Upload Issue</p>
                                  <p className="text-slate-500">Please ensure:</p>
                                  <ul className="text-slate-400/70 list-disc list-inside space-y-0.5">
                                    <li>File is PNG or JPG format</li>
                                    <li>File size is under 10MB</li>
                                    <li>File is a valid MRI axial slice</li>
                                  </ul>
                                </div>
                              ) : (
                                <div className="p-3 rounded-xl text-xs font-mono space-y-1" style={{ background:'rgba(2,9,23,0.6)', border:'1px solid rgba(239,68,68,0.15)' }}>
                                  <p className="text-slate-500">Start the backend:</p>
                                  <code className="text-blue-400/80 block">cd backend && python main.py</code>
                                </div>
                              )}
                            </div>
                          </div>
                          <button onClick={handleClear} className="p-2 rounded-lg hover:bg-white/5 transition-colors">
                            <RotateCcw className="w-4 h-4 text-slate-500" />
                          </button>
                        </div>
                      </motion.div>
                    )}
                  </AnimatePresence>

                  {/* Results */}
                  {prediction && (
                    <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ duration: 0.5 }}>
                      <ResultsView prediction={prediction} patientData={patientData} />
                    </motion.div>
                  )}
                </motion.div>
              )}
            </AnimatePresence>

          </div>
        </main>

        {/* ── Footer ─────────────────────────────────────────────────────── */}
        <footer
          className="flex-shrink-0 px-6 py-3"
          style={{ borderTop:'1px solid rgba(59,130,246,0.06)', background:'rgba(2,9,23,0.5)', backdropFilter:'blur(8px)' }}
        >
          <div className="max-w-5xl mx-auto flex items-center justify-between text-[11px] text-slate-700">
            <span>NeuroDetect AI v3.0 · Clinical Decision Support System</span>
            <span>For Healthcare Professionals Only · Not FDA Approved</span>
          </div>
        </footer>
      </div>
    </div>
  )
}
