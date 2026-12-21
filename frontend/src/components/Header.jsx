import { useState } from 'react'
import { Brain, Shield, Activity, Cpu, WifiOff, Loader2, Sparkles, Users, User, HelpCircle, X, Zap } from 'lucide-react'
import { motion, AnimatePresence } from 'framer-motion'
import { useTerminology } from '../context/TerminologyContext'
import WorkflowDiagram from './WorkflowDiagram'

export default function Header({ backendOnline }) {
  const { patientMode, toggleMode } = useTerminology()
  const [showModal, setShowModal] = useState(false)
  return (
    <>
    <header className="gradient-header sticky top-0 z-50 px-6 py-4">
      {/* Animated top border line */}
      <div className="absolute top-0 left-0 right-0 h-[1px] bg-gradient-to-r from-transparent via-blue-500/60 to-transparent" />

      <div className="flex items-center justify-between max-w-screen-2xl mx-auto">

        {/* ── Logo ─────────────────────────────────────── */}
        <motion.div
          className="flex items-center gap-4"
          initial={{ opacity: 0, x: -24 }}
          animate={{ opacity: 1, x: 0 }}
          transition={{ duration: 0.5, ease: [0.16, 1, 0.3, 1] }}
        >
          {/* Logo Icon with rings */}
          <div className="relative flex-shrink-0">
            {/* Outer glow ring */}
            <div className="absolute inset-0 rounded-2xl bg-blue-500/20 blur-lg anim-neon-pulse" />
            {/* Spinning accent ring */}
            <div className="absolute -inset-1.5 rounded-[18px] border border-blue-500/20 anim-spin-slow" />
            <div className="relative w-12 h-12 gradient-accent rounded-2xl flex items-center justify-center shadow-2xl">
              <Brain className="w-6 h-6 text-white" strokeWidth={2.5} />
            </div>
            {/* Activity ping */}
            <span className="absolute -top-0.5 -right-0.5 w-3 h-3">
              <span className="absolute inline-flex h-full w-full rounded-full bg-cyan-400 opacity-75 animate-ping" />
              <span className="relative inline-flex rounded-full h-3 w-3 bg-cyan-300" />
            </span>
          </div>

          {/* Brand text */}
          <div>
            <h1 className="text-xl font-display font-bold tracking-tight leading-none">
              <span className="text-white">Neuro</span>
              <span className="text-gradient">Detect</span>
              <span className="text-white"> AI</span>
            </h1>
            <div className="flex items-center gap-1.5 mt-0.5">
              <Cpu className="w-3 h-3 text-blue-400/70" />
              <span className="text-[11px] text-slate-400 tracking-wide">Ensemble · Grad-CAM · Meditron LLM</span>
            </div>
          </div>
        </motion.div>

        {/* ── Center Nav ───────────────────────────────── */}
        <motion.nav
          className="hidden lg:flex items-center gap-0.5 p-1 rounded-2xl"
          style={{ background: 'rgba(8,15,30,0.6)', border: '1px solid rgba(59,130,246,0.1)', backdropFilter: 'blur(12px)' }}
          initial={{ opacity: 0, y: -10 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.5, delay: 0.1, ease: [0.16, 1, 0.3, 1] }}
        >
          {[
            { label: 'Upload', href: '#upload' },
            { label: 'Analysis', href: '#analysis' },
            { label: 'Results', href: '#results' },
            { label: 'Report', href: '#report' },
          ].map((item) => (
            <a
              key={item.label}
              href={item.href}
              className="px-4 py-2 text-sm font-medium text-slate-400 hover:text-white rounded-xl transition-all duration-200 hover:bg-white/5 hover:shadow-sm"
            >
              {item.label}
            </a>
          ))}
          {/* How It Works button */}
          <button
            onClick={() => setShowModal(true)}
            className="flex items-center gap-1.5 px-4 py-2 text-sm font-medium rounded-xl transition-all duration-200 text-cyan-400/80 hover:text-cyan-300 hover:bg-cyan-500/10"
          >
            <HelpCircle className="w-3.5 h-3.5" />
            How It Works
          </button>
        </motion.nav>

        {/* ── Right Controls ───────────────────────────── */}
        <motion.div
          className="flex items-center gap-3"
          initial={{ opacity: 0, x: 24 }}
          animate={{ opacity: 1, x: 0 }}
          transition={{ duration: 0.5, delay: 0.15, ease: [0.16, 1, 0.3, 1] }}
        >

          {/* Backend Status Pill */}
          <AnimatePresence mode="wait">
            {backendOnline === null && (
              <motion.div key="checking"
                initial={{ opacity: 0, scale: 0.85 }} animate={{ opacity: 1, scale: 1 }} exit={{ opacity: 0, scale: 0.85 }}
                className="hidden md:flex items-center gap-2 px-3.5 py-2 rounded-xl"
                style={{ background: 'rgba(100,116,139,0.08)', border: '1px solid rgba(100,116,139,0.15)' }}
              >
                <Loader2 className="w-3 h-3 text-slate-400 animate-spin" />
                <span className="text-slate-400 text-xs font-medium">Connecting…</span>
              </motion.div>
            )}

            {backendOnline === true && (
              <motion.div key="online"
                initial={{ opacity: 0, scale: 0.85 }} animate={{ opacity: 1, scale: 1 }} exit={{ opacity: 0, scale: 0.85 }}
                className="hidden md:flex items-center gap-2 px-3.5 py-2 rounded-xl"
                style={{ background: 'rgba(16,185,129,0.08)', border: '1px solid rgba(16,185,129,0.2)' }}
              >
                <span className="relative flex h-2 w-2">
                  <span className="absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-75 animate-ping" />
                  <span className="relative inline-flex rounded-full h-2 w-2 bg-emerald-300" />
                </span>
                <span className="text-emerald-400 text-xs font-semibold tracking-wide">System Online</span>
              </motion.div>
            )}

            {backendOnline === false && (
              <motion.div key="offline"
                initial={{ opacity: 0, scale: 0.85 }} animate={{ opacity: 1, scale: 1 }} exit={{ opacity: 0, scale: 0.85 }}
                className="hidden md:flex items-center gap-2 px-3.5 py-2 rounded-xl"
                style={{ background: 'rgba(239,68,68,0.08)', border: '1px solid rgba(239,68,68,0.2)' }}
              >
                <WifiOff className="w-3 h-3 text-red-400" />
                <span className="text-red-400 text-xs font-semibold">Backend Offline</span>
              </motion.div>
            )}
          </AnimatePresence>

          {/* Clinical Badge */}
          <div
            className="hidden sm:flex items-center gap-2.5 px-3.5 py-2 rounded-xl cursor-default"
            style={{ background: 'rgba(59,130,246,0.06)', border: '1px solid rgba(59,130,246,0.12)', backdropFilter: 'blur(8px)' }}
          >
            <Shield className="w-4 h-4 text-blue-400" />
            <div>
              <p className="text-white text-xs font-semibold leading-tight">Clinical Use</p>
              <p className="text-blue-300/50 text-[10px] leading-tight">Decision Support Only</p>
            </div>
          </div>

          {/* Terminology Toggle */}
          <motion.button
            onClick={toggleMode}
            className="flex items-center gap-2 px-3.5 py-2 rounded-xl transition-all duration-200"
            style={{
              background: patientMode
                ? 'rgba(16,185,129,0.15)'
                : 'rgba(139,92,246,0.06)',
              border: patientMode
                ? '1px solid rgba(16,185,129,0.3)'
                : '1px solid rgba(139,92,246,0.12)'
            }}
            whileHover={{ scale: 1.02 }}
            whileTap={{ scale: 0.98 }}
            title={patientMode ? 'Switch to Professional mode' : 'Switch to Patient-Friendly mode'}
          >
            {patientMode ? (
              <>
                <Users className="w-4 h-4 text-emerald-400" />
                <span className="text-emerald-400 text-xs font-semibold">Patient</span>
              </>
            ) : (
              <>
                <User className="w-4 h-4 text-violet-400" />
                <span className="text-violet-400 text-xs font-semibold">Pro</span>
              </>
            )}
          </motion.button>

          {/* Version pill */}
          <div
            className="hidden xl:flex items-center gap-1.5 px-3 py-2 rounded-xl"
            style={{ background: 'rgba(139,92,246,0.06)', border: '1px solid rgba(139,92,246,0.12)' }}
          >
            <Sparkles className="w-3 h-3 text-violet-400" />
            <span className="font-mono text-[11px] text-violet-400/80">v3.0</span>
          </div>

        </motion.div>
      </div>

      {/* Animated bottom glow line */}
      <div className="absolute bottom-0 left-0 right-0 h-[1px] bg-gradient-to-r from-transparent via-blue-500/30 to-transparent" />
    </header>

    {/* ── How It Works Modal ─────────────────────────────── */}
    <AnimatePresence>
      {showModal && (
        <motion.div
          key="workflow-modal"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          className="fixed inset-0 z-[200] flex items-center justify-center p-4"
          style={{ background: 'rgba(2,9,23,0.85)', backdropFilter: 'blur(8px)' }}
          onClick={(e) => { if (e.target === e.currentTarget) setShowModal(false) }}
        >
          <motion.div
            initial={{ opacity: 0, scale: 0.93, y: 20 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            exit={{ opacity: 0, scale: 0.93, y: 20 }}
            transition={{ duration: 0.3, ease: [0.16, 1, 0.3, 1] }}
            className="relative w-full max-w-4xl max-h-[85vh] overflow-y-auto rounded-2xl"
            style={{
              background: 'linear-gradient(135deg, rgba(13,28,53,0.98) 0%, rgba(8,15,30,0.99) 100%)',
              border: '1px solid rgba(59,130,246,0.2)',
              boxShadow: '0 24px 80px rgba(0,0,0,0.6), 0 0 0 1px rgba(59,130,246,0.1)'
            }}
          >
            {/* Modal header */}
            <div className="sticky top-0 flex items-center justify-between px-6 py-4 border-b border-white/10"
              style={{ background: 'rgba(8,15,30,0.95)', backdropFilter: 'blur(12px)' }}
            >
              <div className="flex items-center gap-4">
                <div className="relative flex-shrink-0">
                  <div className="absolute inset-0 rounded-2xl blur-md opacity-40" style={{ background: 'linear-gradient(135deg, #06b6d4, #6366f1)' }} />
                  <div className="relative w-11 h-11 rounded-2xl flex items-center justify-center" style={{ background: 'linear-gradient(135deg, #0891b2, #4f46e5)', boxShadow: '0 0 20px rgba(6,182,212,0.25)' }}>
                    <Cpu className="w-5 h-5 text-white" strokeWidth={2} />
                  </div>
                </div>
                <div>
                  {/* Pill badge */}
                  <div className="flex items-center gap-2 mb-1">
                    <span className="inline-flex items-center gap-1.5 text-[10px] font-bold uppercase tracking-widest px-2.5 py-0.5 rounded-full" style={{ background: 'rgba(6,182,212,0.12)', border: '1px solid rgba(6,182,212,0.25)', color: '#67e8f9' }}>
                      <Zap className="w-2.5 h-2.5" />
                      Proprietary Workflow
                    </span>
                  </div>
                  {/* Name with gradient */}
                  <h2 className="text-lg font-extrabold tracking-tight leading-none" style={{ background: 'linear-gradient(90deg, #22d3ee 0%, #818cf8 60%, #a78bfa 100%)', WebkitBackgroundClip: 'text', WebkitTextFillColor: 'transparent' }}>
                    Glass-Box VLM Pipeline
                  </h2>
                  <p className="text-[11px] text-slate-500 mt-0.5">6-stage Vision-to-Language Model · click any stage for details</p>
                </div>
              </div>
              <button
                onClick={() => setShowModal(false)}
                className="p-2 rounded-xl hover:bg-white/10 transition-colors text-slate-400 hover:text-white"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            {/* Modal body */}
            <div className="p-6">
              <WorkflowDiagram showTitle={false} />

              {/* Architecture details */}
              <div className="mt-6 grid grid-cols-1 md:grid-cols-2 gap-4">
                <div className="rounded-xl p-4 border border-blue-500/20" style={{ background: 'rgba(59,130,246,0.06)' }}>
                  <h4 className="text-sm font-bold text-blue-300 mb-2">Model Architecture</h4>
                  <ul className="space-y-1.5 text-xs text-slate-400">
                    <li className="flex items-center gap-2"><span className="w-2 h-2 bg-blue-400 rounded-full" />ResNet-50 (26M params · ImageNet pretrained)</li>
                    <li className="flex items-center gap-2"><span className="w-2 h-2 bg-cyan-400 rounded-full" />EfficientNet-B0 (5.3M params · compound scaling)</li>
                    <li className="flex items-center gap-2"><span className="w-2 h-2 bg-teal-400 rounded-full" />DenseNet-121 (8M params · dense connections)</li>
                    <li className="flex items-center gap-2"><span className="w-2 h-2 bg-violet-400 rounded-full" />Softmax-normalized learnable ensemble weights</li>
                  </ul>
                </div>
                <div className="rounded-xl p-4 border border-emerald-500/20" style={{ background: 'rgba(16,185,129,0.06)' }}>
                  <h4 className="text-sm font-bold text-emerald-300 mb-2">Clinical AI Stack</h4>
                  <ul className="space-y-1.5 text-xs text-slate-400">
                    <li className="flex items-center gap-2"><span className="w-2 h-2 bg-emerald-400 rounded-full" />Meditron-7B via Ollama (personalized assessment)</li>
                    <li className="flex items-center gap-2"><span className="w-2 h-2 bg-green-400 rounded-full" />Pydantic v2 schema validation</li>
                    <li className="flex items-center gap-2"><span className="w-2 h-2 bg-lime-400 rounded-full" />FDA/NIA-AA heuristic fallback (always available)</li>
                    <li className="flex items-center gap-2"><span className="w-2 h-2 bg-yellow-400 rounded-full" />ChatML prompt + JSON pre-fill technique</li>
                  </ul>
                </div>
              </div>

              <p className="text-xs text-slate-600 mt-4 text-center">
                NeuroDetect AI v3.0 · Clinical Decision Support Only · Not FDA-Approved for Diagnostic Use
              </p>
            </div>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
    </>
  )
}
