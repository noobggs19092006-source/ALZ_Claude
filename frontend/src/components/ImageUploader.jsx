import { useState, useCallback, useRef } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import {
  Upload, FileImage, X, CheckCircle, Brain, Shield, Zap,
  FlaskConical, ImageIcon, Cpu, Microscope
} from 'lucide-react'

const DEMO_SCANS = [
  { key: 'NonDemented',     label: 'Healthy',   sub:'Normal findings',    color: '#10b981', glow:'rgba(16,185,129,0.3)',  file: '/samples/sample_NonDemented.jpg' },
  { key: 'VeryMildDemented',label: 'Very Mild', sub:'Early impairment',   color: '#f59e0b', glow:'rgba(245,158,11,0.3)',  file: '/samples/sample_VeryMildDemented.jpg' },
  { key: 'MildDemented',    label: 'Mild',      sub:'Cognitive decline',  color: '#f97316', glow:'rgba(249,115,22,0.3)',  file: '/samples/sample_MildDemented.jpg' },
  { key: 'ModerateDemented',label: 'Moderate',  sub:'Established AD',     color: '#ef4444', glow:'rgba(239,68,68,0.3)',   file: '/samples/sample_ModerateDemented.jpg' },
]

const STEP_ICONS = [Brain, Cpu, Microscope, CheckCircle]

export default function ImageUploader({ onFileSelect, onClear, selectedFile, loading, loadingStep, loadingSteps, hasPrediction }) {
  const [isDragging, setIsDragging]     = useState(false)
  const [previewUrl, setPreviewUrl]     = useState(null)
  const [showDemoPanel, setShowDemoPanel] = useState(false)
  const inputRef = useRef(null)

  const handleDrag = useCallback((e) => { e.preventDefault(); e.stopPropagation() }, [])
  const handleDragIn = useCallback((e) => {
    e.preventDefault(); e.stopPropagation()
    if (e.dataTransfer.files?.length > 0) setIsDragging(true)
  }, [])
  const handleDragOut = useCallback((e) => { e.preventDefault(); e.stopPropagation(); setIsDragging(false) }, [])

  const handleDrop = useCallback((e) => {
    e.preventDefault(); e.stopPropagation(); setIsDragging(false)
    const file = e.dataTransfer.files?.[0]
    if (file?.type.startsWith('image/')) {
      if (previewUrl) URL.revokeObjectURL(previewUrl)
      setPreviewUrl(URL.createObjectURL(file))
      onFileSelect(file)
    }
  }, [onFileSelect, previewUrl])

  const handleFileSelect = (e) => {
    const file = e.target.files?.[0]
    if (file) {
      if (previewUrl) URL.revokeObjectURL(previewUrl)
      setPreviewUrl(URL.createObjectURL(file))
      onFileSelect(file)
    }
  }

  const handleDemoScan = async (demo) => {
    try {
      const res = await fetch(demo.file)
      const blob = await res.blob()
      const file = new File([blob], `demo_${demo.key}.jpg`, { type: 'image/jpeg' })
      if (previewUrl) URL.revokeObjectURL(previewUrl)
      setPreviewUrl(URL.createObjectURL(file))
      onFileSelect(file)
      setShowDemoPanel(false)
    } catch (err) { console.error('Failed to load demo scan', err) }
  }

  const handleClearWithCleanup = () => {
    if (previewUrl) { URL.revokeObjectURL(previewUrl); setPreviewUrl(null) }
    onClear()
  }

  // ── Post-prediction compact state ───────────────────────────────────────────
  if (hasPrediction) {
    return (
      <motion.div
        initial={{ opacity: 0, y: -12 }} animate={{ opacity: 1, y: 0 }}
        className="result-card flex items-center justify-between"
        style={{ borderColor:'rgba(16,185,129,0.2)', background:'linear-gradient(135deg, rgba(16,185,129,0.06) 0%, rgba(13,28,53,0.9) 100%)' }}
      >
        <div className="flex items-center gap-4">
          <motion.div
            className="w-12 h-12 rounded-2xl flex items-center justify-center flex-shrink-0"
            style={{ background:'linear-gradient(135deg, #059669, #10b981)', boxShadow:'0 0 20px rgba(16,185,129,0.4)' }}
            animate={{ scale: [1, 1.1, 1] }} transition={{ duration: 0.5, times: [0, 0.5, 1], delay: 0.2 }}
          >
            <CheckCircle className="w-6 h-6 text-white" />
          </motion.div>
          <div>
            <h3 className="font-bold text-white text-[15px]">Analysis Complete</h3>
            <p className="text-sm text-slate-500 mt-0.5 truncate max-w-[200px]">{selectedFile?.name}</p>
            <div className="flex items-center gap-1.5 mt-1.5">
              <span className="badge badge-success"><Zap className="w-3 h-3" />AI Powered</span>
              <span className="badge badge-primary"><Brain className="w-3 h-3" />Ensemble Ready</span>
            </div>
          </div>
        </div>
        <motion.button
          onClick={handleClearWithCleanup}
          className="flex items-center gap-2 px-4 py-2 rounded-xl text-sm font-semibold text-slate-300 hover:text-white transition-all"
          style={{ background:'rgba(255,255,255,0.04)', border:'1px solid rgba(255,255,255,0.07)' }}
          whileHover={{ scale: 1.04, background: 'rgba(255,255,255,0.09)' }}
          whileTap={{ scale: 0.96 }}
        >
          <X className="w-4 h-4" /> New Scan
        </motion.button>
      </motion.div>
    )
  }

  return (
    <div className="space-y-4" id="upload">

      {/* ── Drop Zone ─────────────────────────────────────────────────────── */}
      <motion.div
        className={`upload-zone relative ${isDragging ? 'dragging' : ''}`}
        onDragEnter={handleDragIn} onDragLeave={handleDragOut}
        onDragOver={handleDrag} onDrop={handleDrop}
        onClick={() => !loading && inputRef.current?.click()}
        whileHover={!loading ? { scale: 1.004 } : {}}
        transition={{ duration: 0.25 }}
      >
        <input ref={inputRef} type="file" accept="image/png,image/jpeg,image/jpg" onChange={handleFileSelect} className="hidden" />

        {/* Animated corner accents */}
        {['top-0 left-0', 'top-0 right-0', 'bottom-0 left-0', 'bottom-0 right-0'].map((pos, i) => (
          <div key={i} className={`absolute ${pos} w-6 h-6`} style={{
            borderTop: i < 2 ? '2px solid rgba(34,211,238,0.4)' : 'none',
            borderBottom: i >= 2 ? '2px solid rgba(34,211,238,0.4)' : 'none',
            borderLeft: [0,2].includes(i) ? '2px solid rgba(34,211,238,0.4)' : 'none',
            borderRight: [1,3].includes(i) ? '2px solid rgba(34,211,238,0.4)' : 'none',
            borderRadius: i === 0 ? '8px 0 0 0' : i === 1 ? '0 8px 0 0' : i === 2 ? '0 0 0 8px' : '0 0 8px 0'
          }} />
        ))}

        <AnimatePresence mode="wait">
          {loading ? (
            /* ── Loading State ─────────────────────────────────────── */
            <motion.div
              key="loading"
              initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
              className="flex flex-col items-center gap-6"
            >
              {/* Multi-ring spinner */}
              <div className="relative w-24 h-24 flex items-center justify-center">
                <div className="absolute inset-0 rounded-full border-2 border-blue-500/10" />
                <div className="absolute inset-0 rounded-full border-2 border-transparent border-t-blue-500 border-r-cyan-400 animate-spin" />
                <div className="absolute inset-2 rounded-full border-2 border-transparent border-t-violet-500 animate-spin" style={{ animationDirection: 'reverse', animationDuration: '1.5s' }} />
                <Brain className="w-7 h-7 text-cyan-400 animate-pulse" />
              </div>

              {/* Step pipeline */}
              <div className="w-full max-w-sm space-y-2">
                {loadingSteps.map((step, i) => {
                  const Icon = STEP_ICONS[i]
                  const isDone    = loadingStep > step.id
                  const isCurrent = loadingStep === step.id
                  return (
                    <motion.div
                      key={step.id}
                      initial={{ opacity: 0, x: -12 }}
                      animate={{ opacity: isCurrent || isDone ? 1 : 0.3, x: 0 }}
                      transition={{ delay: i * 0.08 }}
                      className="flex items-center gap-3 px-4 py-2.5 rounded-xl transition-all"
                      style={{
                        background: isCurrent ? 'rgba(59,130,246,0.12)' : isDone ? 'rgba(16,185,129,0.06)' : 'transparent',
                        border: isCurrent ? '1px solid rgba(59,130,246,0.25)' : isDone ? '1px solid rgba(16,185,129,0.15)' : '1px solid transparent',
                      }}
                    >
                      <div className="w-7 h-7 rounded-lg flex items-center justify-center flex-shrink-0" style={{
                        background: isDone ? 'rgba(16,185,129,0.2)' : isCurrent ? 'rgba(59,130,246,0.2)' : 'rgba(255,255,255,0.04)'
                      }}>
                        {isDone
                          ? <CheckCircle className="w-4 h-4 text-emerald-400" />
                          : isCurrent
                          ? <Icon className="w-4 h-4 text-blue-400 animate-pulse" />
                          : <Icon className="w-4 h-4 text-slate-600" />
                        }
                      </div>
                      <span className="text-sm font-medium" style={{ color: isCurrent ? '#e2e8f0' : isDone ? '#6ee7b7' : '#475569' }}>
                        {step.label}
                      </span>
                      {isCurrent && (
                        <div className="ml-auto flex gap-1">
                          {[0,1,2].map(d => <span key={d} className="w-1.5 h-1.5 rounded-full bg-blue-400 dot-bounce" style={{ animationDelay:`${d*0.15}s` }} />)}
                        </div>
                      )}
                    </motion.div>
                  )
                })}
              </div>
            </motion.div>
          ) : (
            /* ── Idle / Ready State ────────────────────────────────── */
            <motion.div
              key="idle"
              initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
              className="flex flex-col items-center gap-5"
            >
              {/* Icon */}
              <motion.div
                className="relative"
                whileHover={{ scale: 1.08, rotate: 6 }}
                transition={{ type: 'spring', stiffness: 400, damping: 15 }}
              >
                <div className="absolute inset-0 rounded-full gradient-accent blur-2xl opacity-30 anim-float" />
                <div className="relative w-20 h-20 gradient-accent rounded-full flex items-center justify-center shadow-2xl">
                  <Upload className="w-9 h-9 text-white" strokeWidth={2} />
                </div>
              </motion.div>

              {/* Text */}
              <div className="text-center space-y-1">
                <p className="text-xl font-bold text-white tracking-tight">Drop MRI Scan Here</p>
                <p className="text-sm text-slate-500">or click to browse from your device</p>
              </div>

              {/* Format badges */}
              <div className="flex items-center gap-2">
                {['PNG', 'JPG', 'JPEG'].map(fmt => (
                  <span key={fmt} className="badge badge-primary">
                    <ImageIcon className="w-3 h-3" />{fmt}
                  </span>
                ))}
                <span className="badge" style={{ background:'rgba(139,92,246,0.1)', color:'#c4b5fd', border:'1px solid rgba(139,92,246,0.2)' }}>
                  Max 10 MB
                </span>
              </div>

              {/* Stats row */}
              <div className="flex items-center gap-5 text-xs text-slate-600">
                <span className="flex items-center gap-1.5"><Zap className="w-3 h-3 text-yellow-500/60" /> &lt;10s inference</span>
                <span className="flex items-center gap-1.5"><Brain className="w-3 h-3 text-blue-500/60" /> 98.67% accuracy</span>
                <span className="flex items-center gap-1.5"><Shield className="w-3 h-3 text-emerald-500/60" /> 100% local</span>
              </div>
            </motion.div>
          )}
        </AnimatePresence>
      </motion.div>

      {/* ── File Preview ─────────────────────────────────────────────────────── */}
      <AnimatePresence>
        {selectedFile && !loading && !hasPrediction && (
          <motion.div
            initial={{ opacity: 0, y: -12 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -12 }}
            className="flex items-center gap-4 rounded-2xl px-4 py-3.5"
            style={{ background:'rgba(13,28,53,0.7)', border:'1px solid rgba(59,130,246,0.12)', backdropFilter:'blur(12px)' }}
          >
            {previewUrl ? (
              <div className="relative w-14 h-14 rounded-xl overflow-hidden flex-shrink-0" style={{ border:'1px solid rgba(34,211,238,0.2)' }}>
                <img src={previewUrl} alt="Preview" className="w-full h-full object-cover" />
                <div className="absolute inset-0 bg-gradient-to-t from-black/30 to-transparent" />
              </div>
            ) : (
              <div className="w-14 h-14 gradient-accent rounded-xl flex items-center justify-center flex-shrink-0">
                <FileImage className="w-7 h-7 text-white" />
              </div>
            )}
            <div className="flex-1 min-w-0">
              <p className="font-semibold text-white text-sm truncate">{selectedFile.name}</p>
              <div className="flex items-center gap-2 mt-1">
                <span className="text-xs text-slate-500">{(selectedFile.size/1024/1024).toFixed(2)} MB</span>
                <span className="w-1 h-1 rounded-full bg-slate-700" />
                <span className="text-xs text-emerald-400 font-medium">Ready for analysis</span>
              </div>
            </div>
            <button
              onClick={handleClearWithCleanup}
              className="w-9 h-9 rounded-xl flex items-center justify-center transition-all group"
              style={{ background:'rgba(239,68,68,0.06)', border:'1px solid rgba(239,68,68,0.1)' }}
            >
              <X className="w-4 h-4 text-red-400/60 group-hover:text-red-400 transition-colors" />
            </button>
          </motion.div>
        )}
      </AnimatePresence>

      {/* ── Demo Panel ───────────────────────────────────────────────────────── */}
      {!loading && !hasPrediction && (
        <div className="text-center space-y-3">
          <button
            onClick={() => setShowDemoPanel(v => !v)}
            className="inline-flex items-center gap-2 text-sm text-slate-500 hover:text-slate-300 transition-colors py-1.5 px-4 rounded-xl hover:bg-white/4"
          >
            <FlaskConical className="w-4 h-4" />
            {showDemoPanel ? 'Hide demo scans' : 'Try a demo scan →'}
          </button>

          <AnimatePresence>
            {showDemoPanel && (
              <motion.div
                initial={{ opacity: 0, height: 0 }} animate={{ opacity: 1, height: 'auto' }} exit={{ opacity: 0, height: 0 }}
                className="overflow-hidden"
              >
                <p className="text-xs text-slate-600 mb-3">Select a pre-loaded sample scan from each Alzheimer's stage</p>
                <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                  {DEMO_SCANS.map((demo, i) => (
                    <motion.button
                      key={demo.key}
                      onClick={() => handleDemoScan(demo)}
                      initial={{ opacity: 0, y: 12 }}
                      animate={{ opacity: 1, y: 0 }}
                      transition={{ delay: i * 0.06 }}
                      className="group relative overflow-hidden rounded-2xl p-4 text-left transition-all duration-300"
                      style={{
                        background: `rgba(${demo.color === '#10b981' ? '16,185,129' : demo.color === '#f59e0b' ? '245,158,11' : demo.color === '#f97316' ? '249,115,22' : '239,68,68'},0.08)`,
                        border: `1px solid ${demo.color}30`,
                      }}
                      whileHover={{ scale: 1.04, boxShadow: `0 0 30px ${demo.glow}` }}
                      whileTap={{ scale: 0.96 }}
                    >
                      <div className="absolute inset-0 opacity-0 group-hover:opacity-100 transition-opacity" style={{ background: `radial-gradient(circle at 50% 0%, ${demo.glow} 0%, transparent 70%)` }} />
                      <Brain className="w-5 h-5 mb-2 relative" style={{ color: demo.color }} />
                      <p className="text-sm font-bold text-white relative">{demo.label}</p>
                      <p className="text-[11px] text-slate-500 mt-0.5 relative">{demo.sub}</p>
                    </motion.button>
                  ))}
                </div>
              </motion.div>
            )}
          </AnimatePresence>
        </div>
      )}
    </div>
  )
}
