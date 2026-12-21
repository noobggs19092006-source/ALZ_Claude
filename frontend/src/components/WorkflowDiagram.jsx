import { useState } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import {
  Upload, Cpu, Brain, Layers, Stethoscope, FileCheck,
  ChevronDown, Zap, Eye, FlaskConical, Activity
} from 'lucide-react'

// ─── Stage definitions ────────────────────────────────────────────────────────
const STAGES = [
  {
    id: 'input',
    label: 'Input',
    sublabel: 'MRI Scan Upload',
    icon: Upload,
    color: '#3b82f6',
    gradient: 'from-blue-500 to-blue-600',
    detail: 'Accepts PNG / JPG / JPEG MRI axial slice images up to 10 MB. The patient clinical context (age, gender, comorbidities) is captured alongside for personalization.',
    tech: ['File validation', 'Size guard (10 MB)', 'MIME-type check'],
  },
  {
    id: 'preprocess',
    label: 'Preprocessing',
    sublabel: 'Resize · Normalize',
    icon: Cpu,
    color: '#8b5cf6',
    gradient: 'from-violet-500 to-purple-600',
    detail: 'Images are resized to 224×224 and normalized using ImageNet statistics (mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]) before conversion to a PyTorch float32 tensor.',
    tech: ['224×224 resize (LANCZOS)', 'ImageNet normalization', 'Float32 tensor'],
  },
  {
    id: 'ensemble',
    label: '3-Model Ensemble',
    sublabel: 'ResNet-50 · EfficientNet-B0 · DenseNet-121',
    icon: Brain,
    color: '#06b6d4',
    gradient: 'from-cyan-500 to-teal-600',
    detail: 'Three CNN backbones vote independently. Their softmax probability vectors are fused via learnable, softmax-normalized weights — so no single model can dominate. Final class = argmax of the weighted average.',
    tech: ['ResNet-50 (±33% weight)', 'EfficientNet-B0 (±33% weight)', 'DenseNet-121 (±33% weight)', 'Softmax-weighted fusion'],
  },
  {
    id: 'xai',
    label: 'XAI Analysis',
    sublabel: 'Grad-CAM · EigenCAM',
    icon: Eye,
    color: '#f59e0b',
    gradient: 'from-amber-500 to-yellow-500',
    detail: 'Two complementary explainability methods run in parallel. Grad-CAM uses backward-pass gradients (JET colormap). EigenCAM decomposes the activation tensor via SVD — no backward pass needed — and overlays anatomical brain region annotations.',
    tech: ['Grad-CAM (gradient · JET)', 'EigenCAM (SVD · INFERNO)', 'Anatomical ROI overlay', 'Hippocampus · Entorhinal · Temporal · Parietal · Frontal'],
  },
  {
    id: 'llm',
    label: 'Meditron LLM',
    sublabel: 'Clinical AI · Personalized',
    icon: Stethoscope,
    color: '#10b981',
    gradient: 'from-emerald-500 to-teal-500',
    detail: 'Meditron-7B (medical LLM) is called via Ollama using a ChatML prompt prefilled with {"summary": to force structured JSON output. The response is validated against a Pydantic schema. If Ollama is offline, the system falls back seamlessly to FDA/NIA-AA guideline heuristics.',
    tech: ['Meditron-7B via Ollama', 'ChatML + JSON pre-fill', 'Pydantic schema validation', 'FDA heuristic fallback'],
  },
  {
    id: 'output',
    label: 'Output',
    sublabel: 'Results · PDF Export',
    icon: FileCheck,
    color: '#6366f1',
    gradient: 'from-indigo-500 to-purple-500',
    detail: 'Full analysis result including: predicted class + confidence, per-model ensemble votes, Grad-CAM & EigenCAM images, MMSE estimate, medication recommendations (with FDA citations), disease progression timeline, and a downloadable PDF report.',
    tech: ['4-class prediction + confidence', 'Grad-CAM + EigenCAM images', 'MMSE estimate', 'Medication + progression', 'PDF export'],
  },
]

// ─── Animated flow dot ────────────────────────────────────────────────────────
function FlowDot({ color }) {
  return (
    <motion.div
      className="absolute top-1/2 -translate-y-1/2 w-2 h-2 rounded-full shadow-lg"
      style={{ background: color, boxShadow: `0 0 8px ${color}` }}
      animate={{ left: ['0%', '100%'] }}
      transition={{ duration: 1.6, repeat: Infinity, ease: 'linear', repeatDelay: 0.4 }}
    />
  )
}

// ─── Stage Card ───────────────────────────────────────────────────────────────
function StageCard({ stage, index, expanded, onToggle, timing, compact }) {
  const Icon = stage.icon
  const timingKey = ['upload_ms', 'preprocess_ms', 'inference_ms', 'gradcam_ms', 'llm_ms', 'total_ms'][index]
  const timingVal = timing?.[timingKey]

  return (
    <div className="flex flex-col items-center" style={{ minWidth: compact ? 90 : 130 }}>
      {/* Icon button */}
      <button
        onClick={() => onToggle(stage.id)}
        className="relative group flex flex-col items-center gap-2 focus:outline-none"
        title={`${stage.label} — click for details`}
      >
        <motion.div
          className={`relative w-14 h-14 bg-gradient-to-br ${stage.gradient} rounded-2xl flex items-center justify-center shadow-xl border border-white/10`}
          whileTap={{ scale: 0.96 }}
          animate={expanded === stage.id ? { scale: 1.1, boxShadow: `0 0 24px ${stage.color}80` } : {}}
        >
          <Icon className="w-6 h-6 text-white" strokeWidth={2} />
          {/* Active indicator */}
          {expanded === stage.id && (
            <motion.div
              className="absolute -inset-0.5 rounded-2xl border-2"
              style={{ borderColor: stage.color }}
              animate={{ opacity: [0.5, 1, 0.5] }}
              transition={{ duration: 1.5, repeat: Infinity }}
            />
          )}
        </motion.div>

        <div className="text-center relative z-10">
          <p className="text-white font-semibold text-xs leading-tight drop-shadow-md">{stage.label}</p>
          {!compact && (
            <p className="text-slate-400 text-[10px] leading-tight mt-0.5 max-w-[110px] drop-shadow-sm">{stage.sublabel}</p>
          )}
          {timingVal !== undefined && (
            <span
              className="inline-block text-[10px] font-mono px-1.5 py-0.5 rounded-md mt-1 bg-slate-900/80"
              style={{ color: stage.color, border: `1px solid ${stage.color}40` }}
            >
              {timingVal}ms
            </span>
          )}
        </div>
      </button>
    </div>
  )
}

// ─── Arrow between stages ─────────────────────────────────────────────────────
function Arrow({ color, animated }) {
  return (
    <div className="flex-1 relative flex items-center px-1" style={{ minWidth: 24, maxWidth: 48, height: 56 }}>
      <div className="relative w-full h-[2px] rounded-full" style={{ background: `${color}30` }}>
        {animated && <FlowDot color={color} />}
      </div>
      {/* Arrowhead */}
      <div
        className="absolute right-0 w-0 h-0"
        style={{
          borderTop: '4px solid transparent',
          borderBottom: '4px solid transparent',
          borderLeft: `6px solid ${color}60`,
        }}
      />
    </div>
  )
}

// ─── Detail Panel ─────────────────────────────────────────────────────────────
function DetailPanel({ stage }) {
  if (!stage) return null
  const Icon = stage.icon
  return (
    <motion.div
      key={stage.id}
      initial={{ opacity: 0, y: -8 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: -8 }}
      transition={{ duration: 0.25 }}
      className="mt-4 rounded-2xl p-4 border"
      style={{ background: `${stage.color}08`, borderColor: `${stage.color}25` }}
    >
      <div className="flex items-start gap-3">
        <div
          className="w-9 h-9 rounded-xl flex items-center justify-center flex-shrink-0"
          style={{ background: `${stage.color}20` }}
        >
          <Icon className="w-4 h-4" style={{ color: stage.color }} />
        </div>
        <div className="flex-1 min-w-0">
          <h4 className="text-sm font-bold text-white mb-1">{stage.label}</h4>
          <p className="text-xs text-slate-400 leading-relaxed mb-3">{stage.detail}</p>
          <div className="flex flex-wrap gap-1.5">
            {stage.tech.map(t => (
              <span
                key={t}
                className="inline-block text-[10px] px-2 py-0.5 rounded-lg font-medium"
                style={{ background: `${stage.color}15`, color: stage.color, border: `1px solid ${stage.color}25` }}
              >
                {t}
              </span>
            ))}
          </div>
        </div>
      </div>
    </motion.div>
  )
}

// ─── Main WorkflowDiagram ─────────────────────────────────────────────────────
export default function WorkflowDiagram({ timing, compact = false, showTitle = true }) {
  const [expanded, setExpanded] = useState(null)

  const handleToggle = (id) => setExpanded(prev => prev === id ? null : id)
  const activeStage = STAGES.find(s => s.id === expanded)

  // Color of the connecting arrows — use the color of the next stage
  const arrowColors = STAGES.slice(0, -1).map((_, i) => STAGES[i + 1].color)

  return (
    <div className="w-full">
      {showTitle && (
        <div className="flex items-center gap-2 mb-4">
          <div className="w-8 h-8 bg-gradient-to-br from-cyan-500 to-blue-600 rounded-lg flex items-center justify-center">
            <Zap className="w-4 h-4 text-white" />
          </div>
          <div>
            <h4 className="text-sm font-bold text-white">Analysis Pipeline</h4>
            <p className="text-[10px] text-slate-500">Click any stage to expand details</p>
          </div>
        </div>
      )}

      {/* Stage row */}
      <div className="flex items-start overflow-x-auto pb-2 gap-1">
        {STAGES.map((stage, idx) => (
          <div key={stage.id} className="flex items-center flex-shrink-0">
            <StageCard
              stage={stage}
              index={idx}
              expanded={expanded}
              onToggle={handleToggle}
              timing={timing}
              compact={compact}
            />
            {idx < STAGES.length - 1 && (
              <Arrow color={arrowColors[idx]} animated={!compact} />
            )}
          </div>
        ))}
      </div>

      {/* Detail panel */}
      <AnimatePresence mode="wait">
        {activeStage && <DetailPanel stage={activeStage} />}
      </AnimatePresence>

      {/* Legend row */}
      {!compact && (
        <div className="flex flex-wrap gap-3 mt-4 pt-3 border-t border-white/5">
          {[
            { label: 'PyTorch GPU inference', color: '#06b6d4' },
            { label: 'Pydantic-validated LLM', color: '#10b981' },
            { label: 'Real-time XAI', color: '#f59e0b' },
            { label: 'FDA guideline fallback', color: '#8b5cf6' },
          ].map(item => (
            <div key={item.label} className="flex items-center gap-1.5">
              <div className="w-2 h-2 rounded-full" style={{ background: item.color }} />
              <span className="text-[10px] text-slate-500">{item.label}</span>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
