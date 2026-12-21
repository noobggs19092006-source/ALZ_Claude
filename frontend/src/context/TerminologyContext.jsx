// ─── Terminology Context ─────────────────────────────────────────────────────
// Provides patient-friendly vs professional terminology toggle across the app
// Preference persists in localStorage

import { createContext, useContext, useState, useEffect } from 'react'

const TerminologyContext = createContext()

export function TerminologyProvider({ children }) {
  const [patientMode, setPatientMode] = useState(() => {
    // Load from localStorage on mount
    if (typeof window !== 'undefined') {
      const saved = localStorage.getItem('neurodetect-terminology-mode')
      return saved === 'patient'
    }
    return false
  })

  useEffect(() => {
    // Persist to localStorage whenever mode changes
    localStorage.setItem('neurodetect-terminology-mode', patientMode ? 'patient' : 'professional')
  }, [patientMode])

  const toggleMode = () => setPatientMode(prev => !prev)

  return (
    <TerminologyContext.Provider value={{ patientMode, toggleMode }}>
      {children}
    </TerminologyContext.Provider>
  )
}

export function useTerminology() {
  const context = useContext(TerminologyContext)
  if (!context) {
    throw new Error('useTerminology must be used within a TerminologyProvider')
  }
  return context
}
