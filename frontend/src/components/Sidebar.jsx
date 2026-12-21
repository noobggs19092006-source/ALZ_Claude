import { useState, useRef } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import {
  User, Activity, Pill, ChevronDown, Heart, Brain, Info,
  FileText, Loader2, CheckCircle, AlertTriangle, Dna
} from 'lucide-react'

const staggerChild = {
  hidden: { opacity: 0, x: -16 },
  visible: (i) => ({ opacity: 1, x: 0, transition: { delay: i * 0.07, duration: 0.4, ease: [0.16,1,0.3,1] } })
}

export default function Sidebar({ patientData, setPatientData }) {
  const [isExpanded, setIsExpanded] = useState(true)
  const [pdfLoading, setPdfLoading] = useState(false)
  const [pdfResult, setPdfResult]   = useState(null)
  const [pdfError, setPdfError]     = useState(null)
  const [autoFilled, setAutoFilled] = useState({})
  const pdfInputRef = useRef(null)

  const handleChange = (field, value) => {
    setPatientData(prev => ({ ...prev, [field]: value }))
    setAutoFilled(prev => ({ ...prev, [field]: false }))
  }

  const handlePdfUpload = async (e) => {
    const file = e.target.files?.[0]
    if (!file) return
    setPdfLoading(true); setPdfError(null); setPdfResult(null); setAutoFilled({})
    const formData = new FormData()
    formData.append('file', file)
    try {
      const resp = await fetch('http://localhost:8000/api/parse-patient-history', { method: 'POST', body: formData })
      if (!resp.ok) { const e = await resp.json(); throw new Error(e.detail || 'Could not parse PDF') }
      const data = await resp.json()
      setPdfResult(data)
      const filled = {}
      if (data.age != null) { setPatientData(p => ({ ...p, age: data.age })); filled.age = true }
      if (data.gender) {
        const g = data.gender.toLowerCase()
        const n = g.includes('female') ? 'Female' : g.includes('male') ? 'Male' : null
        if (n) { setPatientData(p => ({ ...p, gender: n })); filled.gender = true }
      }
      if (data.comorbidities) { setPatientData(p => ({ ...p, comorbidities: data.comorbidities })); filled.comorbidities = true }
      setAutoFilled(filled)
    } catch (err) { setPdfError(err.message) }
    finally { setPdfLoading(false); if (pdfInputRef.current) pdfInputRef.current.value = '' }
  }

  // Age group: neutral demographic bracket (not risk-framed)
  const ageGroup = patientData.age < 65 ? { label:'Under 65', cls:'text-emerald-400 bg-emerald-400/10 border-emerald-400/20' }
    : patientData.age <= 75 ? { label:'65-75', cls:'text-blue-400 bg-blue-400/10 border-blue-400/20' }
    : { label:'75+', cls:'text-violet-400 bg-violet-400/10 border-violet-400/20' }

  const comorbCount = patientData.comorbidities
    ? patientData.comorbidities.split(',').filter(c => c.trim()).length
    : 0

  return (
    <motion.aside
      initial={{ x: -320, opacity: 0 }}
      animate={{ x: 0, opacity: 1 }}
      transition={{ duration: 0.55, ease: [0.16, 1, 0.3, 1] }}
      className="w-80 gradient-sidebar flex flex-col"
      style={{ boxShadow: '4px 0 40px rgba(0,0,0,0.4)' }}
    >

      {/* ── Top Pattern ─────────────────────── */}
      <div className="relative h-1.5 flex-shrink-0">
        <div className="absolute inset-0 bg-gradient-to-r from-blue-600 via-cyan-500 to-violet-600" />
      </div>

      {/* ── Panel Header ────────────────────── */}
      <div className="px-5 py-5 flex-shrink-0" style={{ borderBottom: '1px solid rgba(59,130,246,0.08)' }}>
        <button
          onClick={() => setIsExpanded(!isExpanded)}
          className="flex items-center justify-between w-full group"
        >
          <div className="flex items-center gap-3">
            <div className="relative">
              <div className="w-10 h-10 gradient-accent rounded-xl flex items-center justify-center shadow-lg" style={{ boxShadow:'0 0 20px rgba(59,130,246,0.3)' }}>
                <User className="w-5 h-5 text-white" strokeWidth={2.5} />
              </div>
            </div>
            <div>
              <h2 className="text-sm font-bold text-white tracking-wide">Patient Profile</h2>
              <p className="text-[11px] text-slate-500 mt-0.5">Clinical Information</p>
            </div>
          </div>
          <motion.div
            animate={{ rotate: isExpanded ? 0 : -90 }}
            transition={{ duration: 0.25, ease: [0.16,1,0.3,1] }}
            className="w-7 h-7 rounded-lg flex items-center justify-center transition-colors group-hover:bg-white/5"
            style={{ border:'1px solid rgba(255,255,255,0.07)' }}
          >
            <ChevronDown className="w-4 h-4 text-slate-500" />
          </motion.div>
        </button>
      </div>

      {/* ── Form ────────────────────────────── */}
      <AnimatePresence>
        {isExpanded && (
          <motion.div
            initial={{ opacity: 0, height: 0 }}
            animate={{ opacity: 1, height: 'auto' }}
            exit={{ opacity: 0, height: 0 }}
            transition={{ duration: 0.3, ease: [0.16,1,0.3,1] }}
            className="flex-1 overflow-auto"
          >
            <div className="px-5 py-4 space-y-5">

              {/* PDF Auto-fill */}
              <motion.div custom={0} variants={staggerChild} initial="hidden" animate="visible">
                <div className="rounded-2xl p-3.5" style={{ background:'rgba(16,185,129,0.05)', border:'1px solid rgba(16,185,129,0.15)' }}>
                  <div className="flex items-center gap-2 mb-2.5">
                    <Dna className="w-3.5 h-3.5 text-emerald-400" />
                    <span className="text-[11px] font-bold text-emerald-400 uppercase tracking-wider">PDF Auto-fill</span>
                  </div>

                  <input ref={pdfInputRef} type="file" accept=".pdf" className="hidden" onChange={handlePdfUpload} />
                  <button
                    onClick={() => pdfInputRef.current?.click()}
                    disabled={pdfLoading}
                    className="w-full flex items-center justify-center gap-2 py-2.5 rounded-xl text-[13px] font-semibold transition-all duration-200 disabled:opacity-50"
                    style={{ background:'rgba(16,185,129,0.12)', border:'1px solid rgba(16,185,129,0.25)', color:'#6ee7b7' }}
                  >
                    {pdfLoading
                      ? <><Loader2 className="w-3.5 h-3.5 animate-spin" /> Meditron reading…</>
                      : <><FileText className="w-3.5 h-3.5" /> Upload Patient History PDF</>
                    }
                  </button>

                  {pdfResult && !pdfError && (
                    <motion.p
                      initial={{ opacity: 0, y: 4 }} animate={{ opacity: 1, y: 0 }}
                      className="flex items-center gap-1.5 text-[11px] text-emerald-400 mt-2.5 font-medium"
                    >
                      <CheckCircle className="w-3 h-3" />
                      {Object.values(autoFilled).filter(Boolean).length} field(s) filled · confidence: <strong>{pdfResult.confidence}</strong>
                    </motion.p>
                  )}
                  {pdfError && (
                    <p className="flex items-center gap-1 text-[11px] text-red-400 mt-2">
                      <AlertTriangle className="w-3 h-3" /> {pdfError}
                    </p>
                  )}
                </div>
              </motion.div>

              {/* Divider */}
              <div className="section-divider !my-1" />

              {/* Age */}
              <motion.div custom={1} variants={staggerChild} initial="hidden" animate="visible">
                <label className="flex items-center gap-2 text-[12px] font-bold text-slate-400 uppercase tracking-wider mb-2">
                  <Activity className="w-3.5 h-3.5 text-blue-400" />
                  Age
                  {autoFilled.age && (
                    <span className="ml-auto flex items-center gap-1 text-[10px] text-emerald-400 font-semibold normal-case tracking-normal">
                      <CheckCircle className="w-3 h-3" /> Auto-filled
                    </span>
                  )}
                </label>
                <input
                  type="number" value={patientData.age}
                  onChange={(e) => handleChange('age', parseInt(e.target.value) || 0)}
                  min="0" max="120"
                  className="input-field"
                  placeholder="Enter patient age"
                />
                <div className="flex items-center gap-1.5 mt-1.5">
                  <Info className="w-3 h-3 text-slate-600" />
                  <span className="text-[11px] text-slate-600">Valid range: 0–120 years</span>
                </div>
              </motion.div>

              {/* Gender */}
              <motion.div custom={2} variants={staggerChild} initial="hidden" animate="visible">
                <label className="flex items-center gap-2 text-[12px] font-bold text-slate-400 uppercase tracking-wider mb-2">
                  <User className="w-3.5 h-3.5 text-blue-400" />
                  Gender
                  {autoFilled.gender && (
                    <span className="ml-auto flex items-center gap-1 text-[10px] text-emerald-400 font-semibold normal-case tracking-normal">
                      <CheckCircle className="w-3 h-3" /> Auto-filled
                    </span>
                  )}
                </label>
                <select value={patientData.gender} onChange={(e) => handleChange('gender', e.target.value)} className="input-field">
                  <option value="Male">Male</option>
                  <option value="Female">Female</option>
                  <option value="Other">Other</option>
                  <option value="Prefer not to say">Prefer not to say</option>
                </select>
              </motion.div>

              {/* Comorbidities */}
              <motion.div custom={3} variants={staggerChild} initial="hidden" animate="visible">
                <label className="flex items-center gap-2 text-[12px] font-bold text-slate-400 uppercase tracking-wider mb-2">
                  <Pill className="w-3.5 h-3.5 text-blue-400" />
                  Comorbidities
                  {autoFilled.comorbidities && (
                    <span className="ml-auto flex items-center gap-1 text-[10px] text-emerald-400 font-semibold normal-case tracking-normal">
                      <CheckCircle className="w-3 h-3" /> Auto-filled
                    </span>
                  )}
                </label>
                <textarea
                  value={patientData.comorbidities}
                  onChange={(e) => handleChange('comorbidities', e.target.value)}
                  className="input-field min-h-[88px] resize-none"
                  placeholder="e.g., Hypertension, Diabetes, Heart Disease"
                  rows={3}
                />
                <p className="text-[11px] text-slate-600 mt-1.5">Separate conditions with commas</p>
              </motion.div>

              {/* Risk Indicators */}
              <motion.div custom={4} variants={staggerChild} initial="hidden" animate="visible">
                <div className="rounded-2xl p-4" style={{ background:'rgba(5,13,26,0.6)', border:'1px solid rgba(59,130,246,0.08)' }}>
                  <h3 className="flex items-center gap-2 text-[11px] font-bold text-slate-500 uppercase tracking-wider mb-3">
                    <Brain className="w-3 h-3" /> Risk Indicators
                  </h3>
                  <div className="space-y-2.5">
                    <div className="flex items-center justify-between">
                      <span className="text-[12px] text-slate-500">Age Group</span>
                      <span className={`text-[11px] font-bold px-2.5 py-1 rounded-lg border ${ageGroup.cls}`}>{ageGroup.label}</span>
                    </div>
                    <div className="flex items-center justify-between">
                      <span className="text-[12px] text-slate-500">Comorbidities</span>
                      <span className="text-[11px] font-bold px-2.5 py-1 rounded-lg bg-blue-400/10 text-blue-300 border border-blue-400/20">
                        {comorbCount} condition{comorbCount !== 1 ? 's' : ''}
                      </span>
                    </div>
                  </div>
                </div>
              </motion.div>

              {/* Privacy Notice */}
              <motion.div custom={5} variants={staggerChild} initial="hidden" animate="visible">
                <div className="rounded-2xl p-4 flex items-start gap-3" style={{ background:'rgba(59,130,246,0.04)', border:'1px solid rgba(59,130,246,0.08)' }}>
                  <Heart className="w-4 h-4 text-blue-400 flex-shrink-0 mt-0.5 anim-heartbeat" />
                  <p className="text-[11px] text-slate-500 leading-relaxed">
                    <strong className="text-slate-400">Privacy:</strong> Patient data is processed locally and never transmitted externally.
                  </p>
                </div>
              </motion.div>

            </div>
          </motion.div>
        )}
      </AnimatePresence>

      {/* ── Footer ──────────────────────────── */}
      <div className="flex-shrink-0 px-5 py-3" style={{ borderTop:'1px solid rgba(59,130,246,0.07)' }}>
        <div className="flex items-center justify-between">
          <span className="text-[11px] text-slate-600 font-mono">NeuroDetect AI</span>
          <span className="text-[11px] text-slate-700 font-mono">v3.0</span>
        </div>
      </div>
    </motion.aside>
  )
}
