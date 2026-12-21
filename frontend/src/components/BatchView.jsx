import { useState, useCallback, useRef } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import {
  Upload, X, Play, AlertTriangle, CheckCircle, Clock,
  Download, Brain, TrendingUp, Activity, FileWarning, Loader2, Layers
} from 'lucide-react'

const SEVERITY_ORDER = { ModerateDemented: 0, MildDemented: 1, VeryMildDemented: 2, NonDemented: 3 }

const RISK_CONFIG = {
  red:    { bg:'rgba(239,68,68,0.08)',    border:'rgba(239,68,68,0.2)',    text:'#fca5a5', label:'High Risk',     dot:'#ef4444' },
  orange: { bg:'rgba(249,115,22,0.08)',   border:'rgba(249,115,22,0.2)',   text:'#fdba74', label:'Moderate Risk', dot:'#f97316' },
  yellow: { bg:'rgba(234,179,8,0.08)',    border:'rgba(234,179,8,0.2)',    text:'#fde047', label:'Low Risk',      dot:'#eab308' },
  green:  { bg:'rgba(16,185,129,0.08)',   border:'rgba(16,185,129,0.2)',   text:'#6ee7b7', label:'Normal',       dot:'#10b981' },
}

const STAGE_COLOR = {
  NonDemented:'#10b981', VeryMildDemented:'#eab308',
  MildDemented:'#f97316', ModerateDemented:'#ef4444'
}

function RiskBadge({ stage, riskColor }) {
  const cfg = RISK_CONFIG[riskColor] || RISK_CONFIG.green
  return (
    <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[11px] font-bold border"
          style={{ background: cfg.bg, borderColor: cfg.border, color: cfg.text }}>
      <span className="w-1.5 h-1.5 rounded-full" style={{ background: cfg.dot }} />
      {stage.replace('Demented', ' Dem.')}
    </span>
  )
}

function QueueRow({ file, status, result, index }) {
  const isPending    = status === 'queued'
  const isProcessing = status === 'processing'
  const isDone       = status === 'done'
  const isError      = status === 'error'
  return (
    <motion.div
      initial={{ opacity: 0, x: -16 }} animate={{ opacity: 1, x: 0 }}
      transition={{ delay: index * 0.04, ease: [0.16,1,0.3,1] }}
      className="flex items-center gap-3 px-4 py-3 rounded-xl transition-all"
      style={{ background: isProcessing ? 'rgba(59,130,246,0.06)' : 'rgba(13,28,53,0.5)', border:`1px solid ${isProcessing ? 'rgba(59,130,246,0.15)' : 'rgba(59,130,246,0.06)'}` }}
    >
      <div className="w-7 h-7 rounded-lg flex items-center justify-center flex-shrink-0 text-xs font-bold text-slate-600"
           style={{ background:'rgba(5,13,26,0.8)', border:'1px solid rgba(59,130,246,0.08)' }}>
        {index + 1}
      </div>
      <div className="flex-1 min-w-0">
        <p className="text-sm text-white truncate font-medium">{file.name}</p>
        <p className="text-[11px] text-slate-600 mt-0.5">{(file.size/1024).toFixed(0)} KB</p>
      </div>
      <div className="flex-shrink-0">
        {isPending    && <span className="flex items-center gap-1.5 text-[11px] text-slate-600"><Clock className="w-3 h-3" /> Queued</span>}
        {isProcessing && <span className="flex items-center gap-1.5 text-[11px] text-blue-400"><Loader2 className="w-3 h-3 animate-spin" /> Analyzing…</span>}
        {isDone && result && <RiskBadge stage={result.predicted_class} riskColor={result.risk_color} />}
        {isError && <span className="flex items-center gap-1 text-[11px] text-red-400"><AlertTriangle className="w-3 h-3" /> Error</span>}
      </div>
    </motion.div>
  )
}

export default function BatchView({ patientData, backendOnline }) {
  const [files, setFiles]               = useState([])
  const [fileStatuses, setFileStatuses] = useState({})
  const [batchResult, setBatchResult]   = useState(null)
  const [loading, setLoading]           = useState(false)
  const [error, setError]               = useState(null)
  const [isDragging, setIsDragging]     = useState(false)
  const inputRef = useRef(null)

  const fileKey = f => f.name + f.size

  const addFiles = (newFiles) => {
    setFiles(prev => {
      const combined = [...prev, ...newFiles].slice(0, 10)
      const s = {}; combined.forEach(f => { s[fileKey(f)] = 'queued' })
      setFileStatuses(s)
      return combined
    })
    setBatchResult(null); setError(null)
  }

  const handleDrop = useCallback((e) => {
    e.preventDefault(); setIsDragging(false)
    addFiles(Array.from(e.dataTransfer.files).filter(f => f.name.match(/\.(png|jpg|jpeg)$/i)).slice(0, 10))
  }, [])

  const removeFile = (idx) => {
    setFiles(prev => {
      const next = prev.filter((_, i) => i !== idx)
      const s = {}; next.forEach(f => { s[fileKey(f)] = 'queued' })
      setFileStatuses(s); return next
    })
    setBatchResult(null)
  }

  const handleRunBatch = async () => {
    if (!files.length || loading) return
    setLoading(true); setBatchResult(null); setError(null)
    const init = {}; files.forEach(f => { init[fileKey(f)] = 'queued' })
    setFileStatuses(init)
    files.forEach((f, i) => setTimeout(() => setFileStatuses(prev => ({ ...prev, [fileKey(f)]: 'processing' })), i * 8000))
    const formData = new FormData()
    files.forEach(f => formData.append('files', f))
    formData.append('age', patientData.age)
    formData.append('gender', patientData.gender)
    formData.append('comorbidities', patientData.comorbidities)
    try {
      const resp = await fetch('http://localhost:8000/api/predict/batch', { method:'POST', body:formData })
      if (!resp.ok) { const e = await resp.json(); throw new Error(e.detail || 'Batch failed') }
      const data = await resp.json()
      const done = {}
      files.forEach(f => { done[fileKey(f)] = 'queued' })
      data.results.forEach(r => {
        const f = files[r.index]
        if (f) done[fileKey(f)] = r.success ? 'done' : 'error'
      })
      setFileStatuses(done); setBatchResult(data)
    } catch (err) {
      setError(err.message)
      const errS = {}; files.forEach(f => { errS[fileKey(f)] = 'error' })
      setFileStatuses(errS)
    } finally { setLoading(false) }
  }

  const exportCSV = () => {
    if (!batchResult) return
    const rows = [['#','Filename','Stage','Confidence','MMSE Range','Risk Level']]
    batchResult.results.filter(r => r.success).forEach((r, i) => {
      rows.push([i+1, r.filename, r.predicted_class, r.confidence_percentage, r.mmse_range, RISK_CONFIG[r.risk_color]?.label])
    })
    const csv = rows.map(r => r.map(v => `"${v}"`).join(',')).join('\n')
    const a = Object.assign(document.createElement('a'), {
      href: URL.createObjectURL(new Blob([csv], { type:'text/csv' })),
      download: `neurodetect_triage_${new Date().toISOString().slice(0,10)}.csv`
    })
    a.click()
  }

  return (
    <div className="space-y-6">

      {/* Header */}
      <div className="flex items-center gap-4">
        <div className="w-12 h-12 rounded-2xl flex items-center justify-center shadow-xl flex-shrink-0"
             style={{ background:'linear-gradient(135deg, #7c3aed, #8b5cf6)', boxShadow:'0 0 30px rgba(139,92,246,0.35)' }}>
          <Layers className="w-6 h-6 text-white" />
        </div>
        <div>
          <h2 className="text-xl font-bold text-white">Batch Triage Mode</h2>
          <p className="text-sm text-slate-500 mt-0.5">Up to 10 MRI scans — results sorted by risk severity</p>
        </div>
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">

        {/* ── Left: Upload & Queue ─────────────────────────────── */}
        <div className="space-y-4">

          {/* Drop Zone */}
          <motion.div
            onDragOver={e => { e.preventDefault(); setIsDragging(true) }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={handleDrop}
            onClick={() => inputRef.current?.click()}
            animate={{ borderColor: isDragging ? 'rgba(139,92,246,0.7)' : 'rgba(139,92,246,0.2)' }}
            className="relative rounded-2xl p-8 text-center cursor-pointer transition-all group"
            style={{ border:'2px dashed rgba(139,92,246,0.2)', background:`rgba(${isDragging ? '139,92,246,0.06' : '8,15,30,0.5'})` }}
            whileHover={{ background:'rgba(139,92,246,0.04)' }}
          >
            {/* Corner accents */}
            {[['top-0 left-0','8px 0 0 0'],['top-0 right-0','0 8px 0 0'],['bottom-0 left-0','0 0 0 8px'],['bottom-0 right-0','0 0 8px 0']].map(([pos, r], i) => (
              <div key={i} className={`absolute ${pos} w-5 h-5`} style={{
                borderTop:i<2?'2px solid rgba(139,92,246,0.4)':'none', borderBottom:i>=2?'2px solid rgba(139,92,246,0.4)':'none',
                borderLeft:[0,2].includes(i)?'2px solid rgba(139,92,246,0.4)':'none', borderRight:[1,3].includes(i)?'2px solid rgba(139,92,246,0.4)':'none', borderRadius:r
              }} />
            ))}
            <input ref={inputRef} type="file" multiple accept=".png,.jpg,.jpeg" className="hidden"
                   onChange={e => addFiles(Array.from(e.target.files).slice(0, 10 - files.length))} />
            <div className="flex flex-col items-center gap-3">
              <div className="w-14 h-14 rounded-2xl flex items-center justify-center" style={{ background:'rgba(139,92,246,0.12)', border:'1px solid rgba(139,92,246,0.2)' }}>
                <Upload className="w-7 h-7 text-violet-400" />
              </div>
              <div>
                <p className="text-white font-semibold">Drop MRI scans here</p>
                <p className="text-sm text-slate-600 mt-0.5">PNG, JPG · up to 10 files · max 10 MB each</p>
              </div>
              {files.length > 0 && <span className="badge badge-violet">{files.length}/10 loaded</span>}
            </div>
          </motion.div>

          {/* Queue */}
          {files.length > 0 && (
            <div className="space-y-2 max-h-72 overflow-y-auto pr-1">
              {files.map((file, idx) => (
                <div key={fileKey(file)} className="relative group">
                  <QueueRow file={file} status={fileStatuses[fileKey(file)] || 'queued'} result={batchResult?.results?.find(r => r.filename === file.name)} index={idx} />
                  {!loading && (
                    <button onClick={() => removeFile(idx)}
                            className="absolute right-2 top-1/2 -translate-y-1/2 w-6 h-6 rounded-lg flex items-center justify-center opacity-0 group-hover:opacity-100 transition-all"
                            style={{ background:'rgba(239,68,68,0.15)', border:'1px solid rgba(239,68,68,0.2)' }}>
                      <X className="w-3 h-3 text-red-400" />
                    </button>
                  )}
                </div>
              ))}
            </div>
          )}

          {/* Run Button */}
          {files.length > 0 && (
            <motion.button
              onClick={handleRunBatch}
              disabled={loading || !backendOnline}
              className="w-full py-4 rounded-2xl font-bold text-white flex items-center justify-center gap-3 disabled:opacity-40 transition-all relative overflow-hidden group"
              style={{ background:'linear-gradient(135deg, #7c3aed, #8b5cf6)', boxShadow:'0 4px 30px rgba(139,92,246,0.3)' }}
              whileHover={!loading ? { scale:1.02, boxShadow:'0 8px 40px rgba(139,92,246,0.5)' } : {}}
              whileTap={!loading ? { scale:0.98 } : {}}
            >
              <span className="absolute inset-0 bg-gradient-to-r from-transparent via-white/15 to-transparent -translate-x-full group-hover:translate-x-full transition-transform duration-700" />
              {loading
                ? <><Loader2 className="w-5 h-5 animate-spin" /> Analyzing {files.length} scans…</>
                : <><Play className="w-5 h-5 fill-white" /> Run Triage ({files.length} scans)</>
              }
            </motion.button>
          )}

          {/* Error */}
          {error && (
            <div className="p-4 rounded-xl flex items-start gap-3 text-sm text-red-300"
                 style={{ background:'rgba(239,68,68,0.07)', border:'1px solid rgba(239,68,68,0.15)' }}>
              <AlertTriangle className="w-4 h-4 flex-shrink-0 mt-0.5" /> {error}
            </div>
          )}
        </div>

        {/* ── Right: Results ──────────────────────────────────── */}
        <div>
          {!batchResult && !loading && (
            <div className="h-full min-h-64 flex flex-col items-center justify-center rounded-2xl"
                 style={{ border:'2px dashed rgba(59,130,246,0.07)', background:'rgba(8,15,30,0.3)' }}>
              <Brain className="w-10 h-10 text-slate-800 mb-3" />
              <p className="text-slate-700 text-sm">Results will appear here after analysis</p>
            </div>
          )}

          {batchResult && (
            <motion.div initial={{ opacity:0, y:16 }} animate={{ opacity:1, y:0 }} className="space-y-4">

              {/* Summary Card */}
              <div className="rounded-2xl p-5" style={{ background:'linear-gradient(135deg, rgba(139,92,246,0.08) 0%, rgba(13,28,53,0.9) 100%)', border:'1px solid rgba(139,92,246,0.2)' }}>
                <div className="flex items-center justify-between mb-4">
                  <h3 className="font-bold text-white flex items-center gap-2">
                    <TrendingUp className="w-4 h-4 text-violet-400" /> Triage Summary
                  </h3>
                  <span className="text-[11px] font-mono text-slate-500">{batchResult.processing_time_seconds}s</span>
                </div>
                <div className="grid grid-cols-2 gap-3">
                  <div className="p-3 rounded-xl" style={{ background:'rgba(5,13,26,0.7)', border:'1px solid rgba(59,130,246,0.06)' }}>
                    <p className="text-[11px] text-slate-600 uppercase tracking-wider mb-1">Highest Risk</p>
                    <p className="font-bold text-sm" style={{ color: STAGE_COLOR[batchResult.highest_risk_stage] || 'white' }}>
                      {batchResult.highest_risk_stage?.replace('Demented',' Dem.') || '—'}
                    </p>
                  </div>
                  <div className="p-3 rounded-xl" style={{ background:'rgba(5,13,26,0.7)', border:'1px solid rgba(59,130,246,0.06)' }}>
                    <p className="text-[11px] text-slate-600 uppercase tracking-wider mb-1">Success Rate</p>
                    <p className="font-bold text-sm text-white">{batchResult.successful}/{batchResult.total_files} scans</p>
                  </div>
                </div>
                <div className="mt-3 flex flex-wrap gap-2">
                  {Object.entries(batchResult.stage_counts).map(([stage, count]) => (
                    <span key={stage} className="badge" style={{ background:`${STAGE_COLOR[stage] || '#fff'}18`, color: STAGE_COLOR[stage] || 'white', border:`1px solid ${STAGE_COLOR[stage] || '#fff'}30` }}>
                      {count}× {stage.replace('Demented','')}
                    </span>
                  ))}
                </div>
              </div>

              {/* Results Table */}
              <div className="rounded-2xl overflow-hidden" style={{ border:'1px solid rgba(59,130,246,0.08)' }}>
                <div className="px-4 py-3 flex items-center justify-between" style={{ background:'rgba(5,13,26,0.8)', borderBottom:'1px solid rgba(59,130,246,0.07)' }}>
                  <div className="flex items-center gap-2">
                    <Activity className="w-3.5 h-3.5 text-slate-600" />
                    <span className="text-[11px] font-bold text-slate-500 uppercase tracking-wider">Risk-Ranked Results</span>
                  </div>
                  <button onClick={exportCSV} className="flex items-center gap-1.5 text-[11px] font-semibold text-violet-400 hover:text-violet-300 transition-colors">
                    <Download className="w-3 h-3" /> CSV
                  </button>
                </div>
                <div className="divide-y max-h-64 overflow-y-auto" style={{ divideColor:'rgba(59,130,246,0.05)' }}>
                  {batchResult.results.map((r, i) => (
                    <div key={i} className="flex items-center gap-3 px-4 py-3 hover:bg-white/[0.01] transition-colors">
                      <span className="text-[11px] font-mono text-slate-700 w-4">{i+1}</span>
                      <div className="flex-1 min-w-0">
                        <p className="text-sm text-white truncate">{r.filename}</p>
                        {r.success && <p className="text-[11px] text-slate-600 mt-0.5">MMSE {r.mmse_range} · {r.confidence_percentage}</p>}
                      </div>
                      {r.success
                        ? <RiskBadge stage={r.predicted_class} riskColor={r.risk_color} />
                        : <span className="flex items-center gap-1 text-[11px] text-red-400"><FileWarning className="w-3 h-3" />{r.error}</span>
                      }
                    </div>
                  ))}
                </div>
              </div>
            </motion.div>
          )}
        </div>

      </div>
    </div>
  )
}
