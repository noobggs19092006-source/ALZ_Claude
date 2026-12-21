import { useState } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import {
  Brain, TrendingUp, Pill, AlertTriangle, Download, Shield,
  CheckCircle, Info, BarChart2, Activity, Dna, Layers, FlaskConical,
  BookOpen, ExternalLink, ChevronDown, Cpu, Zap
} from 'lucide-react'
import jsPDF from 'jspdf'

import { useTerminology } from '../context/TerminologyContext'
import { getTerm, getExplanation } from '../utils/medicalTerms'
import WorkflowDiagram from './WorkflowDiagram'

// ─── helpers ────────────────────────────────────────────────────────────────
const getPredictionColor  = (c) => {
  if (c === 'NonDemented')      return 'from-green-500 to-emerald-600'
  if (c === 'VeryMildDemented') return 'from-yellow-500 to-amber-500'
  if (c === 'MildDemented')     return 'from-orange-500 to-orange-600'
  if (c === 'ModerateDemented') return 'from-red-500 to-red-600'
  return 'from-blue-500 to-cyan-600'
}

const getStageLabel = (c) => {
  if (c === 'NonDemented')      return { text: 'No Dementia Detected', color: 'badge-success' }
  if (c === 'VeryMildDemented') return { text: 'Early Stage',          color: 'badge-warning' }
  if (c === 'MildDemented')     return { text: 'Moderate-Early Stage', color: 'badge-warning' }
  if (c === 'ModerateDemented') return { text: 'Moderate Stage',       color: 'badge-error'   }
  return { text: 'Unknown', color: 'badge-primary' }
}

const MODEL_LABELS = { ResNet50: 'ResNet-50', EfficientNet_B0: 'EfficientNet-B0', DenseNet121: 'DenseNet-121' }
const MODEL_COLORS = { ResNet50: '#0066CC', EfficientNet_B0: '#00BCD4', DenseNet121: '#10B981' }

// ─── Timing Stat Component ──────────────────────────────────────────────────
function TimingStat({ label, value, unit, color }) {
  return (
    <div className="bg-gradient-to-br from-slate-800/80 to-slate-900/80 rounded-xl p-3 border border-white/10 flex flex-col items-center justify-center">
      <span className="text-xs text-slate-400 font-medium uppercase tracking-wider">{label}</span>
      <span className={`text-lg font-bold bg-gradient-to-r ${color} bg-clip-text text-transparent`}>
        {value}{unit}
      </span>
    </div>
  )
}

// ─── Radar Chart (pure SVG, no extra libs) ──────────────────────────────────
function RiskRadar({ prediction, patientData }) {
  const mmse   = prediction.mmse_estimate
  const stage  = prediction.predicted_class
  const age    = patientData.age || 65

  // Age factor: neutral age group bracket (not risk-framed)
  const ageGroup = age < 65 ? { value: 20, label: '<65' }
    : age <= 75 ? { value: 50, label: '65-75' }
    : { value: 80, label: '75+' }

  const axes = [
    { label: 'AI Confidence', value: prediction.confidence * 100 },
    { label: 'Age Group',     value: ageGroup.value },
    { label: 'Comorbidities', value: Math.min(patientData.comorbidities.split(',').filter(s => s.trim()).length * 25, 95) },
    { label: 'Cognitive Impact', value: 100 - (mmse.score_min / 30 * 100) },
    { label: 'Urgency',       value: stage === 'ModerateDemented' ? 90 : stage === 'MildDemented' ? 65 : stage === 'VeryMildDemented' ? 40 : 15 },
  ]

  const N = axes.length
  const cx = 110, cy = 110, r = 85
  const levels = [0.25, 0.5, 0.75, 1]

  const toXY = (angle, dist) => ({
    x: cx + dist * Math.sin(angle),
    y: cy - dist * Math.cos(angle)
  })

  const angleStep = (2 * Math.PI) / N
  const polygonPoints = axes.map((a, i) => {
    const { x, y } = toXY(i * angleStep, (a.value / 100) * r)
    return `${x},${y}`
  }).join(' ')

  return (
    <svg width="220" height="220" viewBox="0 0 220 220" className="mx-auto">
      {/* Level rings */}
      {levels.map((l, li) => (
        <polygon
          key={li}
          points={axes.map((_, i) => {
            const { x, y } = toXY(i * angleStep, l * r)
            return `${x},${y}`
          }).join(' ')}
          fill="none"
          stroke="rgba(99,102,241,0.2)"
          strokeWidth="1"
        />
      ))}
      {/* Axis lines */}
      {axes.map((_, i) => {
        const { x, y } = toXY(i * angleStep, r)
        return <line key={i} x1={cx} y1={cy} x2={x} y2={y} stroke="rgba(99,102,241,0.3)" strokeWidth="1" />
      })}
      {/* Data polygon */}
      <polygon points={polygonPoints} fill="rgba(0,188,212,0.2)" stroke="#00BCD4" strokeWidth="2" />
      {/* Data dots */}
      {axes.map((a, i) => {
        const { x, y } = toXY(i * angleStep, (a.value / 100) * r)
        return <circle key={i} cx={x} cy={y} r={4} fill="#00BCD4" stroke="white" strokeWidth="1.5" />
      })}
      {/* Labels */}
      {axes.map((a, i) => {
        const { x, y } = toXY(i * angleStep, r + 18)
        return (
          <text key={i} x={x} y={y} textAnchor="middle" dominantBaseline="middle"
            className="text-xs" fill="rgba(186,230,253,0.8)" fontSize="9.5" fontFamily="Inter, sans-serif">
            {a.label}
          </text>
        )
      })}
    </svg>
  )
}

// ─── Per-Model Voting Panel ──────────────────────────────────────────────────
function ModelVotingPanel({ data }) {
  if (!data) return null
  const models = Object.entries(data)

  return (
    <motion.div
      id="model-voting"
      initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.35 }}
      className="result-card"
    >
      <div className="flex items-center justify-between mb-5">
        <h3 className="text-xl font-semibold text-white flex items-center gap-3">
          <div className="w-10 h-10 bg-gradient-to-br from-violet-500 to-purple-600 rounded-xl flex items-center justify-center">
            <BarChart2 className="w-5 h-5 text-white" />
          </div>
          Ensemble Transparency
        </h3>
        <span className="badge badge-primary"><Dna className="w-3 h-3" />3-Model Vote</span>
      </div>
      <p className="text-blue-200/70 text-sm mb-5 leading-relaxed">
        Each model in the ensemble votes independently. The final prediction is a <strong className="text-white">softmax-weighted average</strong> of all three, ensuring no single model dominates.
      </p>

      <div className="space-y-5">
        {models.map(([key, model]) => (
          <div key={key}>
            <div className="flex items-center justify-between mb-1">
              <div className="flex items-center gap-2">
                <span className="w-3 h-3 rounded-full" style={{ background: MODEL_COLORS[key] }} />
                <span className="text-white font-semibold text-sm">{MODEL_LABELS[key] || key}</span>
                <span className="text-blue-200/50 text-xs">→ {model.predicted}</span>
              </div>
              <div className="flex items-center gap-3">
                <span className="text-xs text-blue-200/60">weight {model.weight}%</span>
                <span className="text-white font-bold text-sm">{model.confidence}%</span>
              </div>
            </div>
            {/* Class probability mini-bars */}
            <div className="space-y-1 pl-5">
              {Object.entries(model.probabilities).map(([cls, prob]) => (
                <div key={cls} className="flex items-center gap-2">
                  <span className="text-blue-200/50 text-xs w-32 truncate">{cls}</span>
                  <div className="flex-1 h-1.5 bg-slate-800 rounded-full overflow-hidden">
                    <motion.div
                      className="h-full rounded-full"
                      style={{ background: MODEL_COLORS[key] }}
                      initial={{ width: 0 }}
                      animate={{ width: `${Math.min(prob, 100)}%` }}
                      transition={{ duration: 1, ease: 'easeOut' }}
                    />
                  </div>
                  <span className="text-blue-200/60 text-xs w-12 text-right">{prob}%</span>
                </div>
              ))}
            </div>
          </div>
        ))}
      </div>
    </motion.div>
  )
}

// ─── MMSE Panel ─────────────────────────────────────────────────────────────
function MMSEPanel({ mmse }) {
  if (!mmse) return null
  const pct = (mmse.score_min / mmse.scale_max) * 100
  const rangeWidth = ((mmse.score_max - mmse.score_min) / mmse.scale_max) * 100

  const colorMap = { green: '#10B981', yellow: '#F59E0B', orange: '#F97316', red: '#EF4444' }
  const color = colorMap[mmse.color] || '#0066CC'

  return (
    <motion.div
      id="mmse"
      initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.45 }}
      className="result-card border-l-4"
      style={{ borderLeftColor: color }}
    >
      <div className="flex items-center gap-3 mb-4">
        <div className="w-11 h-11 rounded-xl flex items-center justify-center shadow-lg" style={{ background: color }}>
          <Activity className="w-6 h-6 text-white" />
        </div>
        <div>
          <h3 className="text-lg font-semibold text-white">MMSE Score Estimate</h3>
          <p className="text-xs text-blue-200/60">Mini-Mental State Examination</p>
        </div>
      </div>

      {/* Score range display */}
      <div className="bg-slate-800/50 rounded-xl p-4 border border-white/10 mb-4">
        <div className="flex items-baseline justify-between mb-1">
          <span className="text-3xl font-bold text-white">{mmse.score_min}–{mmse.score_max}</span>
          <span className="text-blue-200/60 text-sm">/ {mmse.scale_max} points</span>
        </div>
        <p className="font-semibold mb-3" style={{ color }}>{mmse.label}</p>

        {/* Visual scale */}
        <div className="relative mt-2">
          <div className="h-4 rounded-full overflow-hidden" style={{ background: 'rgba(15,23,42,0.6)' }}>
            {/* Gradient background */}
            <div className="absolute inset-0 h-4 rounded-full" style={{
              background: 'linear-gradient(90deg, #EF4444 0%, #F97316 33%, #F59E0B 55%, #10B981 100%)'
            }} />
            {/* Range highlight */}
            <motion.div
              className="absolute top-0 h-4 rounded-sm border-2 border-white/60"
              style={{ left: `${pct}%`, width: `${rangeWidth}%`, background: 'rgba(255,255,255,0.3)' }}
              initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 0.8 }}
            />
          </div>
          {/* Scale labels */}
          <div className="flex justify-between text-xs text-blue-200/50 mt-1">
            <span>0 Severe</span><span>10</span><span>18</span><span>24</span><span>27</span><span>30 Normal</span>
          </div>
        </div>
      </div>

      <p className="text-blue-200/70 text-sm mb-3">{mmse.description}</p>

      <div className="bg-amber-500/10 rounded-lg p-3 border border-amber-500/20 flex items-start gap-2">
        <Info className="w-4 h-4 text-amber-400 flex-shrink-0 mt-0.5" />
        <div className="text-xs text-amber-200/80">
          <strong className="text-amber-100 block mb-0.5">Source:</strong> {mmse.source}<br />
          {mmse.disclaimer}
        </div>
      </div>
    </motion.div>
  )
}

// ─── Main ResultsView ────────────────────────────────────────────────────────
export default function ResultsView({ prediction, patientData }) {

  const [xaiTab, setXaiTab] = useState('gradcam')  // 'gradcam' | 'eigencam' | 'algorithm'
  const [showWorkflow, setShowWorkflow] = useState(false)
  const [showSources, setShowSources] = useState(false)
  const confidencePercent = parseFloat(prediction.confidence_percentage)
  const stageInfo = getStageLabel(prediction.predicted_class)
  const timing = prediction.timing  // Backend timing data
  const { patientMode } = useTerminology()

  // PDF export with embedded Grad-CAM
  const generatePDF = async () => {
    const pdf = new jsPDF({ orientation: 'portrait', unit: 'mm', format: 'a4' })
    const W = pdf.internal.pageSize.getWidth()
    let y = 15

    // Header
    pdf.setFillColor(15, 23, 42)
    pdf.rect(0, 0, W, 35, 'F')
    pdf.setTextColor(255, 255, 255)
    pdf.setFont('helvetica', 'bold')
    pdf.setFontSize(18)
    pdf.text('NeuroDetect AI — Clinical Decision Support Report', W / 2, 16, { align: 'center' })
    pdf.setFontSize(9)
    pdf.setFont('helvetica', 'normal')
    pdf.setTextColor(150, 200, 255)
    pdf.text(`Generated: ${new Date().toLocaleDateString()} | For Healthcare Professional Use Only`, W / 2, 26, { align: 'center' })
    y = 45

    // Patient info
    pdf.setFontSize(13); pdf.setFont('helvetica', 'bold'); pdf.setTextColor(30, 30, 50)
    pdf.text('Patient Information', 15, y); y += 7
    pdf.setFontSize(10); pdf.setFont('helvetica', 'normal'); pdf.setTextColor(60, 60, 80)
    pdf.text(`Age: ${patientData.age} years`, 15, y); y += 5
    pdf.text(`Gender: ${patientData.gender}`, 15, y); y += 5
    pdf.text(`Comorbidities: ${patientData.comorbidities || 'None reported'}`, 15, y); y += 10

    // Prediction
    pdf.setFontSize(13); pdf.setFont('helvetica', 'bold'); pdf.setTextColor(30, 30, 50)
    pdf.text('AI Analysis Result', 15, y); y += 7
    pdf.setFontSize(11); pdf.setFont('helvetica', 'bold')
    pdf.setTextColor(0, 102, 204)
    pdf.text(`Predicted Class: ${prediction.predicted_class}`, 15, y); y += 6
    pdf.setTextColor(60, 60, 80); pdf.setFont('helvetica', 'normal')
    pdf.text(`Confidence: ${prediction.confidence_percentage}`, 15, y); y += 6
    pdf.text(`Model: 3-Model Ensemble (ResNet-50 + EfficientNet-B0 + DenseNet-121)`, 15, y); y += 10

    // MMSE
    if (prediction.mmse_estimate) {
      const m = prediction.mmse_estimate
      pdf.setFontSize(13); pdf.setFont('helvetica', 'bold'); pdf.setTextColor(30, 30, 50)
      pdf.text('MMSE Estimate', 15, y); y += 7
      pdf.setFontSize(10); pdf.setFont('helvetica', 'normal'); pdf.setTextColor(60, 60, 80)
      pdf.text(`Estimated Score Range: ${m.score_min}–${m.score_max} / ${m.scale_max}`, 15, y); y += 5
      pdf.text(`Label: ${m.label}`, 15, y); y += 5
      pdf.text(`Description: ${m.description}`, 15, y); y += 10
    }

    // Medication
    const med = prediction.medication
    pdf.setFontSize(13); pdf.setFont('helvetica', 'bold'); pdf.setTextColor(30, 30, 50)
    pdf.text('Medication Recommendations', 15, y); y += 7
    pdf.setFontSize(10); pdf.setFont('helvetica', 'normal'); pdf.setTextColor(60, 60, 80)
    pdf.text(`Drug Class: ${med.drug_class}`, 15, y); y += 5
    pdf.text(`Dosage: ${med.dosage}`, 15, y); y += 5
    pdf.text(`Mechanism: ${med.mechanism}`, 15, y); y += 10

    // Progression
    const prog = prediction.progression
    pdf.setFontSize(13); pdf.setFont('helvetica', 'bold'); pdf.setTextColor(30, 30, 50)
    pdf.text('Progression Estimate', 15, y); y += 7
    pdf.setFontSize(10); pdf.setFont('helvetica', 'normal'); pdf.setTextColor(60, 60, 80)
    pdf.text(`Timeline: ${prog.estimated_timeline}`, 15, y); y += 5
    pdf.text(`Optimistic: ${prog.optimistic_range}  |  Conservative: ${prog.conservative_range}`, 15, y); y += 10

    // Performance timing (if available)
    if (prediction.timing) {
      const t = prediction.timing
      pdf.setFontSize(13); pdf.setFont('helvetica', 'bold'); pdf.setTextColor(30, 30, 50)
      pdf.text('Analysis Performance', 15, y); y += 7
      pdf.setFontSize(9); pdf.setFont('helvetica', 'normal'); pdf.setTextColor(60, 60, 80)
      pdf.text(`Upload: ${t.upload_ms}ms | Preprocess: ${t.preprocess_ms}ms | Inference: ${t.inference_ms}ms`, 15, y); y += 5
      pdf.text(`XAI Generation: ${t.gradcam_ms + t.eigencam_ms}ms | LLM: ${t.llm_ms}ms | Total: ${t.total_ms}ms`, 15, y); y += 10
    }

    // Grad-CAM images
    if (prediction.images) {
      pdf.addPage()
      pdf.setFontSize(13); pdf.setFont('helvetica', 'bold'); pdf.setTextColor(30, 30, 50)
      pdf.text('Grad-CAM Visualizations', 15, 20)
      const imgW = (W - 40) / 3
      const imgs = [
        { src: prediction.images.original, label: 'Original MRI' },
        { src: prediction.images.heatmap, label: 'AI Heatmap' },
        { src: prediction.images.superimposed, label: 'Focus Overlay' },
      ]
      imgs.forEach((img, i) => {
        pdf.addImage(img.src, 'PNG', 15 + i * (imgW + 5), 30, imgW, imgW)
        pdf.setFontSize(8); pdf.setTextColor(80, 80, 100)
        pdf.text(img.label, 15 + i * (imgW + 5) + imgW / 2, 33 + imgW, { align: 'center' })
      })
    }

    // Disclaimer
    pdf.addPage()
    pdf.setFillColor(245, 158, 11, 40)
    pdf.rect(10, 10, W - 20, 50, 'F')
    pdf.setFontSize(11); pdf.setFont('helvetica', 'bold'); pdf.setTextColor(120, 80, 0)
    pdf.text('IMPORTANT MEDICAL DISCLAIMER', W / 2, 22, { align: 'center' })
    pdf.setFontSize(9); pdf.setFont('helvetica', 'normal'); pdf.setTextColor(80, 60, 0)
    pdf.text('This report is generated by an AI Clinical Decision Support system and is NOT a diagnostic tool.', W / 2, 32, { align: 'center' })
    pdf.text('Results should be interpreted by qualified healthcare professionals alongside other clinical findings.', W / 2, 39, { align: 'center' })
    pdf.text('This system has not been FDA-approved for diagnostic use. For research and educational purposes only.', W / 2, 46, { align: 'center' })

    pdf.save(`NeuroDetect_Report_${patientData.age}y_${prediction.predicted_class}_${new Date().toISOString().split('T')[0]}.pdf`)
  }

  // Stagger container
  const container = {
    hidden: {},
    show: { transition: { staggerChildren: 0.15, delayChildren: 0.1 } }
  }
  const item = { hidden: { opacity: 0, y: 24 }, show: { opacity: 1, y: 0, transition: { duration: 0.5 } } }

  return (
    <motion.div id="results" variants={container} initial="hidden" animate="show" className="space-y-8">

      {/* ── Prediction Header ── */}
      <motion.div variants={item} className={`result-card bg-gradient-to-r ${getPredictionColor(prediction.predicted_class)} border-0`}>
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-6">
          <div className="flex items-center gap-5">
            <motion.div
              className="w-20 h-20 bg-white/20 rounded-2xl flex items-center justify-center backdrop-blur-sm shadow-xl"
              animate={{ rotate: [0, 5, -5, 0] }} transition={{ duration: 2, repeat: Infinity }}
            >
              <Brain className="w-10 h-10 text-white" />
            </motion.div>
            <div>
              <div className="flex items-center gap-3 mb-1">
                <p className="text-white/80 text-sm font-medium">Predicted Classification</p>
                <span className={`badge ${stageInfo.color} bg-white/20 border-white/30`}>
                  <CheckCircle className="w-3 h-3" /> {stageInfo.text}
                </span>
              </div>
              <h2 className="text-4xl font-bold text-white tracking-tight">{prediction.predicted_class}</h2>
              <div className="flex items-center gap-2 mt-2 text-white/70 text-sm">
                <Info className="w-4 h-4" />
                <span>Ensemble model inference complete</span>
              </div>
            </div>
          </div>
          <button
            onClick={generatePDF}
            className="bg-white/20 hover:bg-white/30 backdrop-blur-sm border border-white/30 text-white rounded-xl px-6 py-3 font-semibold transition-all flex items-center gap-2"
          >
            <Download className="w-5 h-5" /> Export PDF
          </button>
        </div>

        {/* Confidence bar */}
        <div className="mt-8 pt-6 border-t border-white/20">
          <div className="flex items-center justify-between mb-3">
            <div className="flex items-center gap-2">
              <span className="text-white/80 text-sm font-medium">AI Ensemble Confidence</span>
              <span className="badge badge-success bg-white/20 border-white/30">
                <CheckCircle className="w-3 h-3" /> Verified
              </span>
            </div>
            <span className="text-2xl font-bold text-white">{prediction.confidence_percentage}</span>
          </div>
          <div className="confidence-bar bg-white/20 h-4">
            <motion.div
              className="confidence-fill bg-gradient-to-r from-white via-cyan-300 to-cyan-400"
              initial={{ width: 0 }}
              animate={{ width: `${Math.min(confidencePercent, 100)}%` }}
              transition={{ duration: 1.5, ease: 'easeOut' }}
            />
          </div>
          <div className="flex justify-between mt-2 text-xs text-white/60">
            <span>0%</span><span>50%</span><span>100%</span>
          </div>
        </div>
      </motion.div>

      {/* ── Risk Radar + MMSE side by side ── */}
      <motion.div variants={item} className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Radar */}
        <div className="result-card flex flex-col">
          <div className="flex items-center gap-3 mb-4">
            <div className="w-10 h-10 bg-gradient-to-br from-indigo-500 to-purple-600 rounded-xl flex items-center justify-center">
              <Activity className="w-5 h-5 text-white" />
            </div>
            <div>
              <h3 className="text-lg font-semibold text-white">Risk Profile Radar</h3>
              <p className="text-xs text-blue-200/60">Multi-dimensional patient risk score</p>
            </div>
          </div>
          <div className="flex-1 flex items-center justify-center">
            <RiskRadar prediction={prediction} patientData={patientData} />
          </div>
        </div>

        {/* MMSE */}
        <div>
          <MMSEPanel mmse={prediction.mmse_estimate} />
        </div>
      </motion.div>

      {/* ── Performance Timing Card ── */}
      {timing && (
        <motion.div variants={item} className="result-card">
          <div className="flex items-center gap-3 mb-4">
            <div className="w-10 h-10 bg-gradient-to-br from-emerald-500 to-teal-600 rounded-xl flex items-center justify-center">
              <Activity className="w-5 h-5 text-white" />
            </div>
            <div>
              <h3 className="text-lg font-semibold text-white">Analysis Performance</h3>
              <p className="text-xs text-emerald-200/60">Completed in {timing.total_ms}ms</p>
            </div>
          </div>
          <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-3">
            <TimingStat label="Upload" value={timing.upload_ms} unit="ms" color="from-blue-500 to-cyan-400" />
            <TimingStat label="Preprocess" value={timing.preprocess_ms} unit="ms" color="from-violet-500 to-purple-400" />
            <TimingStat label="Inference" value={timing.inference_ms} unit="ms" color="from-amber-500 to-yellow-400" />
            <TimingStat label="XAI Gen" value={timing.gradcam_ms + timing.eigencam_ms} unit="ms" color="from-pink-500 to-rose-400" />
            <TimingStat label="LLM" value={timing.llm_ms} unit="ms" color="from-emerald-500 to-teal-400" />
            <div className="bg-gradient-to-br from-slate-800/80 to-slate-900/80 rounded-xl p-3 border border-white/10 flex flex-col items-center justify-center">
              <span className="text-xs text-slate-400 font-medium uppercase tracking-wider">Total</span>
              <span className="text-xl font-bold text-white">{timing.total_ms}ms</span>
            </div>
          </div>
          {/* Visual timeline bar */}
          <div className="mt-4 h-3 rounded-full bg-slate-800/50 overflow-hidden flex">
            <div className="h-full bg-gradient-to-r from-blue-500 to-cyan-400" style={{ width: `${(timing.upload_ms / timing.total_ms) * 100}%` }} />
            <div className="h-full bg-gradient-to-r from-violet-500 to-purple-400" style={{ width: `${(timing.preprocess_ms / timing.total_ms) * 100}%` }} />
            <div className="h-full bg-gradient-to-r from-amber-500 to-yellow-400" style={{ width: `${(timing.inference_ms / timing.total_ms) * 100}%` }} />
            <div className="h-full bg-gradient-to-r from-pink-500 to-rose-400" style={{ width: `${((timing.gradcam_ms + timing.eigencam_ms) / timing.total_ms) * 100}%` }} />
            <div className="h-full bg-gradient-to-r from-emerald-500 to-teal-400" style={{ width: `${(timing.llm_ms / timing.total_ms) * 100}%` }} />
          </div>
          <div className="flex justify-between mt-2 text-xs text-slate-500">
            <span>Upload</span><span>Preprocess</span><span>Inference</span><span>XAI</span><span>LLM</span>
          </div>
        </motion.div>
      )}

      {/* ── Glass-Box VLM Pipeline (Workflow Diagram — collapsible) ── */}
      <motion.div variants={item} className="result-card overflow-hidden">
        <button
          onClick={() => setShowWorkflow(v => !v)}
          className="w-full flex items-center justify-between group"
        >
          <div className="flex items-center gap-4">
            <div className="relative flex-shrink-0">
              <div className="absolute inset-0 rounded-2xl blur-md opacity-40" style={{ background: 'linear-gradient(135deg, #06b6d4, #6366f1)' }} />
              <div className="relative w-11 h-11 rounded-2xl flex items-center justify-center" style={{ background: 'linear-gradient(135deg, #0891b2, #4f46e5)', boxShadow: '0 0 20px rgba(6,182,212,0.25)' }}>
                <Cpu className="w-5 h-5 text-white" strokeWidth={2} />
              </div>
            </div>
            <div className="text-left">
              {/* Pill badge */}
              <div className="flex items-center gap-2 mb-1">
                <span className="inline-flex items-center gap-1.5 text-[10px] font-bold uppercase tracking-widest px-2.5 py-0.5 rounded-full" style={{ background: 'rgba(6,182,212,0.12)', border: '1px solid rgba(6,182,212,0.25)', color: '#67e8f9' }}>
                  <Zap className="w-2.5 h-2.5" />
                  Proprietary Workflow
                </span>
              </div>
              {/* Name with gradient */}
              <h3 className="text-lg font-extrabold tracking-tight leading-none" style={{ background: 'linear-gradient(90deg, #22d3ee 0%, #818cf8 60%, #a78bfa 100%)', WebkitBackgroundClip: 'text', WebkitTextFillColor: 'transparent' }}>
                Glass-Box VLM Pipeline
              </h3>
              <p className="text-[11px] text-slate-500 mt-1">6-stage Vision-to-Language Model · click any stage for details</p>
            </div>
          </div>
          <motion.div animate={{ rotate: showWorkflow ? 180 : 0 }} transition={{ duration: 0.25 }}>
            <ChevronDown className="w-5 h-5 text-slate-500 group-hover:text-white transition-colors" />
          </motion.div>
        </button>

        <AnimatePresence>
          {showWorkflow && (
            <motion.div
              initial={{ opacity: 0, height: 0 }}
              animate={{ opacity: 1, height: 'auto' }}
              exit={{ opacity: 0, height: 0 }}
              transition={{ duration: 0.3 }}
              className="mt-5 pt-5 border-t border-white/5"
            >
              <WorkflowDiagram timing={timing} showTitle={false} />
            </motion.div>
          )}
        </AnimatePresence>
      </motion.div>

      {/* ── Dual XAI Analysis (Grad-CAM / EigenCAM / Algorithm toggle) ── */}
      <motion.div variants={item} id="analysis" className="result-card">
        {/* Header + tab switcher */}
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 mb-6">
          <h3 className="text-xl font-semibold text-white flex items-center gap-3">
            <div className="w-10 h-10 gradient-accent rounded-xl flex items-center justify-center">
              <Brain className="w-5 h-5 text-white" />
            </div>
            AI Focus Analysis
          </h3>
          {/* XAI method tabs */}
          <div className="flex items-center gap-2 bg-slate-800/60 rounded-xl p-1 border border-white/10">
            <button
              onClick={() => setXaiTab('gradcam')}
              className={`flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-semibold transition-all ${
                xaiTab === 'gradcam'
                  ? 'bg-gradient-to-r from-blue-600 to-cyan-500 text-white shadow-lg'
                  : 'text-blue-200/60 hover:text-white'
              }`}
            >
              <Layers className="w-3.5 h-3.5" />
              Grad-CAM
            </button>
            <button
              onClick={() => setXaiTab('eigencam')}
              className={`flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-semibold transition-all ${
                xaiTab === 'eigencam'
                  ? 'bg-gradient-to-r from-violet-600 to-purple-500 text-white shadow-lg'
                  : 'text-blue-200/60 hover:text-white'
              }`}
            >
              <FlaskConical className="w-3.5 h-3.5" />
              EigenCAM
            </button>
            <button
              onClick={() => setXaiTab('algorithm')}
              className={`flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-semibold transition-all ${
                xaiTab === 'algorithm'
                  ? 'bg-gradient-to-r from-cyan-600 to-teal-500 text-white shadow-lg'
                  : 'text-blue-200/60 hover:text-white'
              }`}
            >
              <Zap className="w-3.5 h-3.5" />
              Algorithm
            </button>
          </div>
        </div>

        {/* Grad-CAM tab */}
        {xaiTab === 'gradcam' && (
          <>
            <div className="flex items-center gap-3 mb-4">
              <span className="badge badge-primary"><Layers className="w-3 h-3" />Gradient-Weighted CAM</span>
              <span className="text-xs text-blue-200/50">JET colormap · Backward-pass attribution</span>
            </div>
            <p className="text-blue-200/70 mb-6 leading-relaxed">
              Highlights regions whose gradient signal most influenced the ensemble's prediction.
              {' '}<span className="text-cyan-400 font-medium">Red/yellow areas</span> indicate strong gradient flow toward the predicted class.
            </p>
            <div className="image-grid">
              {[
                { src: prediction.gradcam_images?.original    ?? prediction.images?.original,    label: 'Original MRI',   badge: 'Input',      badgeClass: 'badge-primary' },
                { src: prediction.gradcam_images?.heatmap     ?? prediction.images?.heatmap,     label: 'Grad-CAM Heatmap', badge: 'Gradient',  badgeClass: 'badge-warning' },
                { src: prediction.gradcam_images?.superimposed ?? prediction.images?.superimposed, label: 'Focus Overlay', badge: 'Inference',  badgeClass: 'badge-success' },
              ].map((img, idx) => (
                <motion.div key={img.label} className="image-card group"
                  initial={{ opacity: 0, scale: 0.9 }} animate={{ opacity: 1, scale: 1 }} transition={{ delay: 0.1 * idx }}>
                  <div className="relative">
                    <img src={img.src} alt={img.label} className="w-full" />
                    <div className="absolute inset-0 bg-gradient-to-t from-black/80 via-transparent to-transparent opacity-0 group-hover:opacity-100 transition-opacity" />
                  </div>
                  <div className="p-4">
                    <div className="flex items-center justify-between">
                      <span className="text-white font-medium">{img.label}</span>
                      <span className={`badge ${img.badgeClass} text-xs`}>{img.badge}</span>
                    </div>
                  </div>
                </motion.div>
              ))}
            </div>
            <div className="mt-6 p-4 bg-blue-500/10 rounded-xl border border-blue-500/20 flex items-start gap-3">
              <Info className="w-5 h-5 text-blue-400 flex-shrink-0 mt-0.5" />
              <div className="text-sm text-blue-200/70">
                <p className="font-medium text-blue-100 mb-1">About Grad-CAM</p>
                <p>Gradient-weighted Class Activation Mapping computes gradient flow from the predicted class back through the final convolutional layer, weighting each activation map by its importance signal.</p>
              </div>
            </div>
          </>
        )}

        {/* EigenCAM tab */}
        {xaiTab === 'eigencam' && (
          <>
            <div className="flex items-center gap-3 mb-4">
              <span className="badge text-xs" style={{ background: 'rgba(139,92,246,0.2)', color: '#c4b5fd', border: '1px solid rgba(139,92,246,0.3)' }}>
                <FlaskConical className="w-3 h-3" />EigenCAM · IJCNN 2020
              </span>
              <span className="text-xs text-blue-200/50">INFERNO colormap · SVD principal component · No backward pass</span>
            </div>
            <p className="text-blue-200/70 mb-6 leading-relaxed">
              EigenCAM (Muhammad &amp; Yeasin, IJCNN 2020) computes the <strong className="text-white">top principal component</strong> of the target layer's activation tensor via SVD — no gradient required. The annotated overlay shows <strong className="text-violet-300">approximate anatomical brain regions</strong> relevant to Alzheimer's pathology.
            </p>
            <div className="image-grid">
              {[
                { src: prediction.eigencam_images?.original,  label: 'Original MRI',         badge: 'Input',         badgeClass: 'badge-primary' },
                { src: prediction.eigencam_images?.heatmap,   label: 'EigenCAM Heatmap',     badge: 'SVD-PCA',       badgeClass: 'text-violet-300 bg-violet-500/20 border-violet-500/30' },
                { src: prediction.eigencam_images?.annotated, label: 'Region Annotation',    badge: 'Anatomical',    badgeClass: 'badge-success' },
              ].map((img, idx) => (
                <motion.div key={img.label} className="image-card group"
                  initial={{ opacity: 0, scale: 0.9 }} animate={{ opacity: 1, scale: 1 }} transition={{ delay: 0.1 * idx }}>
                  <div className="relative">
                    <img src={img.src} alt={img.label} className="w-full" />
                    <div className="absolute inset-0 bg-gradient-to-t from-black/80 via-transparent to-transparent opacity-0 group-hover:opacity-100 transition-opacity" />
                  </div>
                  <div className="p-4">
                    <div className="flex items-center justify-between">
                      <span className="text-white font-medium">{img.label}</span>
                      <span className={`badge ${img.badgeClass} text-xs`}>{img.badge}</span>
                    </div>
                  </div>
                </motion.div>
              ))}
            </div>
            {/* Brain region legend */}
            <div className="mt-6 p-4 bg-violet-500/10 rounded-xl border border-violet-500/20">
              <p className="text-sm font-semibold text-violet-200 mb-3 flex items-center gap-2">
                <Brain className="w-4 h-4" />Annotated Brain Regions (Alzheimer's-Relevant)
              </p>
              <div className="grid grid-cols-2 md:grid-cols-5 gap-2 text-xs">
                {[
                  { name: 'Hippocampus',        color: '#FFD700' },
                  { name: 'Entorhinal Cortex',  color: '#FF8C00' },
                  { name: 'Temporal Lobe',      color: '#00C8FF' },
                  { name: 'Parietal Lobe',      color: '#B464FF' },
                  { name: 'Frontal Lobe',       color: '#64DC78' },
                ].map(r => (
                  <div key={r.name} className="flex items-center gap-2">
                    <span className="w-3 h-3 rounded-sm flex-shrink-0" style={{ background: r.color }} />
                    <span className="text-blue-200/70">{r.name}</span>
                  </div>
                ))}
              </div>
              <p className="text-xs text-blue-200/40 mt-3">
                ⚠️ Population-average approximations. Boxes are NOT atlas-registered to this specific MRI.
              </p>
            </div>
          </>
        )}

        {/* Algorithm tab — full interactive pipeline diagram */}
        {xaiTab === 'algorithm' && (
          <motion.div
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.3 }}
          >
            <div className="flex items-center gap-3 mb-4">
              <span className="badge badge-primary text-xs"><Zap className="w-3 h-3" />Full Pipeline · Interactive</span>
              <span className="text-xs text-blue-200/50">Click each stage for technical details</span>
            </div>
            <p className="text-blue-200/70 mb-6 leading-relaxed">
              The 6-stage inference pipeline runs end-to-end in under 10 seconds on GPU.
              Each stage is independently timed and logged. Click any block below for implementation details.
            </p>
            <WorkflowDiagram timing={prediction.timing} showTitle={false} />
          </motion.div>
        )}
      </motion.div>

      {/* ── Ensemble Transparency ── */}
      <motion.div variants={item}>
        <ModelVotingPanel data={prediction.per_model_predictions} />
      </motion.div>

      {/* ── Medication + Progression ── */}
      <motion.div variants={item} id="report" className="space-y-6">

        {/* —— Meditron LLM Summary banner —— */}
        {prediction.llm_powered && prediction.llm_summary && (
          <motion.div
            initial={{ opacity: 0, y: -12 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.4 }}
            className="relative overflow-hidden rounded-2xl border border-emerald-500/30 bg-gradient-to-br from-emerald-950/60 via-teal-950/40 to-slate-900/80 p-5"
          >
            {/* Subtle glow */}
            <div className="absolute -top-8 -right-8 w-32 h-32 bg-emerald-500/10 rounded-full blur-2xl pointer-events-none" />
            <div className="flex items-start gap-4">
              {/* Icon */}
              <div className="relative flex-shrink-0">
                <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-emerald-500 to-teal-600 flex items-center justify-center shadow-lg shadow-emerald-500/20">
                  <Brain className="w-5 h-5 text-white" />
                </div>
                {/* Pulsing ring */}
                <span className="absolute inset-0 rounded-xl border-2 border-emerald-400/50 animate-ping opacity-60" />
              </div>
              <div className="flex-1 min-w-0">
                <div className="flex items-center gap-2 mb-2">
                  <span className="text-xs font-bold text-emerald-300 uppercase tracking-widest">Meditron Clinical AI</span>
                  <span className="inline-flex items-center gap-1 bg-emerald-500/20 text-emerald-300 text-xs px-2 py-0.5 rounded-full border border-emerald-500/30">
                    <span className="w-1.5 h-1.5 bg-emerald-400 rounded-full animate-pulse" />
                    Personalized
                  </span>
                </div>
                <p className="text-sm text-slate-200 leading-relaxed">
                  {prediction.llm_summary}
                </p>
                <p className="text-xs text-slate-400 mt-2">
                  Personalized for: Age {patientData.age} · {patientData.gender} · {patientData.comorbidities || 'No comorbidities reported'}
                </p>
              </div>
            </div>
          </motion.div>
        )}

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">

        {/* Medication */}
        <div className="result-card border-l-4 border-l-blue-500">
          <div className="flex items-center gap-3 mb-5">
            <div className="w-11 h-11 bg-gradient-to-br from-blue-500 to-blue-600 rounded-xl flex items-center justify-center shadow-lg">
              <Pill className="w-6 h-6 text-white" />
            </div>
            <div>
              <h3 className="text-lg font-semibold text-white">Medication Recommendations</h3>
              <p className="text-xs text-blue-200/60">
                {prediction.llm_powered
                  ? <span className="text-emerald-400">✦ Personalized by Meditron AI</span>
                  : 'FDA-guideline based suggestions'
                }
              </p>
            </div>
          </div>

          <div className="space-y-4">
            <div className="bg-slate-800/50 rounded-xl p-4 border border-blue-500/20">
              <p className="text-xs text-blue-200/60 uppercase tracking-wider mb-1">Drug Class</p>
              <p className="text-white font-semibold">
                {getTerm(prediction.medication.drug_class, patientMode) || prediction.medication.drug_class}
              </p>
              {patientMode && getExplanation(prediction.medication.drug_class, patientMode) && (
                <p className="text-xs text-emerald-300/70 mt-1">
                  {getExplanation(prediction.medication.drug_class, patientMode)}
                </p>
              )}
            </div>

            {prediction.medication.agents.length > 0 && (
              <div className="bg-slate-800/50 rounded-xl p-4 border border-blue-500/20">
                <p className="text-xs text-blue-200/60 uppercase tracking-wider mb-2">Specific Agents</p>
                <ul className="space-y-2">
                  {prediction.medication.agents.map((agent, idx) => (
                    <li key={idx} className="flex items-center gap-2 text-white">
                      <div className="w-2 h-2 bg-cyan-400 rounded-full" />{agent}
                    </li>
                  ))}
                </ul>
              </div>
            )}

            <div className="grid grid-cols-2 gap-3">
              <div className="bg-slate-800/50 rounded-xl p-3 border border-blue-500/20">
                <p className="text-xs text-blue-200/60 mb-1">Dosage</p>
                <p className="text-white text-sm font-medium">{prediction.medication.dosage}</p>
              </div>
              <div className="bg-slate-800/50 rounded-xl p-3 border border-blue-500/20">
                <p className="text-xs text-blue-200/60 mb-1">Duration</p>
                <p className="text-white text-sm font-medium">{prediction.medication.duration}</p>
              </div>
            </div>

            <div className="bg-slate-800/50 rounded-xl p-4 border border-blue-500/20">
              <p className="text-xs text-blue-200/60 mb-2">{getTerm('Mechanism of Action', patientMode) || 'Mechanism of Action'}</p>
              <p className="text-white text-sm">{prediction.medication.mechanism}</p>
            </div>

            {prediction.medication.considerations?.length > 0 && (
              <div className="bg-blue-500/10 rounded-xl p-4 border border-blue-500/20">
                <p className="text-xs text-blue-200/60 mb-2 flex items-center gap-2">
                  <Info className="w-3 h-3" />Clinical Considerations
                </p>
                <ul className="space-y-1">
                  {prediction.medication.considerations.map((item, idx) => (
                    <li key={idx} className="text-blue-100 text-sm flex items-start gap-2">
                      <span className="w-1.5 h-1.5 bg-blue-400 rounded-full mt-1.5 flex-shrink-0" />{item}
                    </li>
                  ))}
                </ul>
              </div>
            )}

            {/* LLM Reasoning block */}
            {prediction.medication.reasoning && (
              <div className="bg-emerald-500/10 rounded-xl p-4 border border-emerald-500/20">
                <p className="text-xs text-emerald-300/80 mb-2 flex items-center gap-2">
                  <Brain className="w-3 h-3" />Meditron Reasoning
                </p>
                <blockquote className="text-sm text-emerald-100 leading-relaxed italic border-l-2 border-emerald-500/50 pl-3">
                  &ldquo;{prediction.medication.reasoning}&rdquo;
                </blockquote>
                <p className="text-[10px] text-emerald-500/60 mt-2">— Meditron-7B Clinical AI (personalized)</p>
              </div>
            )}

            {/* Evidence & Sources collapsible panel */}
            {prediction.medication.sources?.length > 0 && (
              <div className="rounded-xl border border-white/10 overflow-hidden">
                <button
                  onClick={() => setShowSources(v => !v)}
                  className="w-full flex items-center justify-between px-4 py-3 bg-slate-800/60 hover:bg-slate-800/80 transition-colors"
                >
                  <div className="flex items-center gap-2">
                    <BookOpen className="w-3.5 h-3.5 text-blue-400" />
                    <span className="text-xs font-semibold text-blue-300">Evidence &amp; Sources ({prediction.medication.sources.length})</span>
                  </div>
                  <motion.div animate={{ rotate: showSources ? 180 : 0 }} transition={{ duration: 0.2 }}>
                    <ChevronDown className="w-4 h-4 text-slate-500" />
                  </motion.div>
                </button>
                <AnimatePresence>
                  {showSources && (
                    <motion.div
                      initial={{ opacity: 0, height: 0 }}
                      animate={{ opacity: 1, height: 'auto' }}
                      exit={{ opacity: 0, height: 0 }}
                      transition={{ duration: 0.25 }}
                      className="px-4 py-3 bg-slate-900/60 space-y-2"
                    >
                      {/* Source type badge */}
                      <div className="flex items-center gap-2 mb-2">
                        <span className={`inline-flex items-center gap-1 text-[10px] px-2 py-0.5 rounded-full font-medium ${
                          prediction.llm_powered
                            ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/30'
                            : 'bg-blue-500/20 text-blue-300 border border-blue-500/30'
                        }`}>
                          {prediction.llm_powered ? '✦ Meditron LLM + Guideline Fallback' : '📋 FDA / NIA-AA Guidelines'}
                        </span>
                      </div>
                      {prediction.medication.sources.map((src, idx) => {
                        // Split on last occurrence of — to get label and URL
                        const dashIdx = src.lastIndexOf(' — ')
                        const label = dashIdx > -1 ? src.slice(0, dashIdx) : src
                        const url   = dashIdx > -1 ? src.slice(dashIdx + 3) : null
                        return (
                          <div key={idx} className="flex items-start gap-2">
                            <span className="text-blue-400/60 text-[10px] font-mono mt-0.5 flex-shrink-0">[{idx + 1}]</span>
                            <div>
                              <p className="text-xs text-slate-300 leading-snug">{label}</p>
                              {url && (
                                <a
                                  href={url}
                                  target="_blank"
                                  rel="noopener noreferrer"
                                  className="inline-flex items-center gap-1 text-[10px] text-blue-400 hover:text-blue-300 transition-colors mt-0.5"
                                >
                                  <ExternalLink className="w-2.5 h-2.5" />
                                  {url.replace('https://', '').slice(0, 60)}{url.length > 63 ? '…' : ''}
                                </a>
                              )}
                            </div>
                          </div>
                        )
                      })}
                    </motion.div>
                  )}
                </AnimatePresence>
              </div>
            )}

            <div className="alert-card warning flex items-start gap-3">
              <AlertTriangle className="w-5 h-5 text-amber-400 flex-shrink-0 mt-0.5" />
              <p className="text-xs text-amber-200 leading-relaxed">
                <strong className="text-amber-100 block mb-1">Clinical Decision Support Only</strong>
                This is NOT a prescription. Always consult prescribing guidelines.
              </p>
            </div>
          </div>
        </div>

        {/* Progression */}
        <div className="result-card border-l-4 border-l-cyan-500">
          <div className="flex items-center gap-3 mb-5">
            <div className="w-11 h-11 bg-gradient-to-br from-cyan-500 to-cyan-600 rounded-xl flex items-center justify-center shadow-lg">
              <TrendingUp className="w-6 h-6 text-white" />
            </div>
            <div>
              <h3 className="text-lg font-semibold text-white">{getTerm('Progression Estimate', patientMode) || 'Progression Estimate'}</h3>
              <p className="text-xs text-blue-200/60">
                {prediction.llm_powered
                  ? <span className="text-emerald-400">✦ Personalized by Meditron AI</span>
                  : getTerm('Population-based timeline', patientMode) || 'Population-based timeline'
                }
              </p>
            </div>
          </div>

          <div className="space-y-4">
            <div className="bg-slate-800/50 rounded-xl p-4 border border-cyan-500/20">
              <p className="text-xs text-blue-200/60 uppercase tracking-wider mb-1">Current Stage</p>
              <p className="text-white font-semibold text-lg">{prediction.progression.current_stage}</p>
            </div>

            {prediction.progression.next_stage ? (
              <div className="bg-gradient-to-br from-cyan-500/10 to-blue-500/10 rounded-xl p-5 border border-cyan-500/30">
                <div className="flex items-center justify-between mb-3">
                  <p className="text-xs text-blue-200/60 uppercase tracking-wider">Next Stage</p>
                  <TrendingUp className="w-4 h-4 text-cyan-400" />
                </div>
                <p className="text-white font-semibold text-lg mb-3">{prediction.progression.next_stage}</p>
                <div className="bg-slate-800/50 rounded-xl p-4 border border-cyan-500/20">
                  <p className="text-xs text-blue-200/60 mb-2">Estimated Timeline</p>
                  <p className="text-xl font-bold text-cyan-400">{prediction.progression.estimated_timeline}</p>
                  <div className="grid grid-cols-2 gap-3 mt-3">
                    <div>
                      <p className="text-xs text-green-400/80">Optimistic</p>
                      <p className="text-green-300 font-semibold">{prediction.progression.optimistic_range}</p>
                    </div>
                    <div>
                      <p className="text-xs text-orange-400/80">Conservative</p>
                      <p className="text-orange-300 font-semibold">{prediction.progression.conservative_range}</p>
                    </div>
                  </div>
                </div>
              </div>
            ) : (
              <div className="bg-gradient-to-br from-green-500/10 to-emerald-500/10 rounded-xl p-5 border border-green-500/30">
                <div className="flex items-center gap-3 mb-2">
                  <CheckCircle className="w-6 h-6 text-green-400" />
                  <p className="text-green-300 font-semibold">{prediction.progression.estimated_timeline}</p>
                </div>
                <p className="text-green-200/70 text-sm">Continue monitoring and risk reduction strategies</p>
              </div>
            )}

            <div className="bg-slate-800/50 rounded-xl p-4 border border-cyan-500/20">
              <p className="text-xs text-blue-200/60 mb-3 flex items-center gap-2">
                <Info className="w-3 h-3" />Modifying Factors
              </p>
              <ul className="space-y-2">
                {prediction.progression.modifying_factors.map((factor, idx) => (
                  <li key={idx} className="text-blue-100 text-sm flex items-start gap-2">
                    <div className="w-1.5 h-1.5 bg-cyan-400 rounded-full mt-1.5 flex-shrink-0" />{factor}
                  </li>
                ))}
              </ul>
            </div>

            <div className="bg-cyan-500/10 rounded-xl p-4 border border-cyan-500/20">
              <p className="text-xs text-cyan-200/80 mb-1">Confidence Level</p>
              <p className="text-cyan-300 font-semibold">{prediction.progression.confidence_level}</p>
            </div>

            <div className="alert-card warning flex items-start gap-3">
              <AlertTriangle className="w-5 h-5 text-amber-400 flex-shrink-0 mt-0.5" />
              <p className="text-xs text-amber-200 leading-relaxed">
                Population-based estimates only. Individual progression varies significantly.
              </p>
            </div>
          </div>
        </div>
        </div>{/* end inner grid */}
      </motion.div>

      {/* ── Medical Disclaimer ── */}
      <motion.div variants={item} className="medical-disclaimer">
        <div className="flex items-start gap-4">
          <div className="w-12 h-12 gradient-warning rounded-xl flex items-center justify-center flex-shrink-0 shadow-lg">
            <Shield className="w-6 h-6 text-white" />
          </div>
          <div className="flex-1">
            <h3 className="text-lg font-bold text-amber-200 mb-2 flex items-center gap-2">
              <AlertTriangle className="w-5 h-5" />IMPORTANT MEDICAL DISCLAIMER
            </h3>
            <div className="space-y-3 text-amber-100/90">
              <p className="leading-relaxed">
                <strong className="text-white">This is an AI heuristic tool for Clinical Decision Support only.</strong>{' '}
                It is <strong className="text-white underline decoration-amber-400">NOT</strong> a substitute for professional medical diagnosis, treatment, or advice.
              </p>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3 mt-4">
                <div className="bg-amber-500/10 rounded-lg p-3 border border-amber-500/20">
                  <p className="text-sm"><strong className="text-amber-200">For Healthcare Professionals:</strong> Always verify AI recommendations with clinical judgment and established guidelines.</p>
                </div>
                <div className="bg-amber-500/10 rounded-lg p-3 border border-amber-500/20">
                  <p className="text-sm"><strong className="text-amber-200">For Patients:</strong> Discuss these results with your healthcare provider before making any medical decisions.</p>
                </div>
              </div>
              <ul className="space-y-2 mt-4 text-sm">
                {[
                  'This system has not been FDA-approved for diagnostic use',
                  'AI predictions should be considered alongside other clinical findings',
                  'Individual patient factors may significantly affect accuracy',
                  'This tool is intended for research and educational purposes'
                ].map((item, i) => (
                  <li key={i} className="flex items-start gap-2">
                    <span className="text-amber-400 mt-0.5">•</span><span>{item}</span>
                  </li>
                ))}
              </ul>
            </div>
          </div>
        </div>
      </motion.div>

    </motion.div>
  )
}
