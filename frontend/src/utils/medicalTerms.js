// ─── Medical Terminology Mapping ─────────────────────────────────────────────
// Dual-mode terminology: Professional (default) vs Patient-Friendly
// Used throughout the app to simplify medical jargon for patient-facing views

export const medicalTerms = {
  // Medication terms
  "Cholinesterase Inhibitors": {
    professional: "Cholinesterase Inhibitors",
    patient: "Memory Medicines",
    explanation: "Drugs that help increase levels of acetylcholine, a chemical important for memory and thinking"
  },
  "ChEI": {
    professional: "ChEI",
    patient: "Memory Medicines",
    explanation: "Short for Cholinesterase Inhibitors"
  },
  "NMDA Antagonist": {
    professional: "NMDA Receptor Antagonist",
    patient: "Brain Signal Regulator",
    explanation: "Medication that helps regulate glutamate, a brain chemical involved in learning"
  },
  "NMDA Receptor Antagonist": {
    professional: "NMDA Receptor Antagonist",
    patient: "Brain Signal Regulator",
    explanation: "Medication that helps regulate glutamate, a brain chemical involved in learning"
  },
  "Memantine": {
    professional: "Memantine",
    patient: "Memory Regulator",
    explanation: "A medication that regulates brain chemicals involved in memory"
  },
  "Donepezil": {
    professional: "Donepezil (Aricept)",
    patient: "Donepezil",
    explanation: "A common medicine to help with memory and thinking"
  },
  "Rivastigmine": {
    professional: "Rivastigmine (Exelon)",
    patient: "Rivastigmine",
    explanation: "A medicine to help with memory and thinking"
  },
  "Galantamine": {
    professional: "Galantamine (Razadyne)",
    patient: "Galantamine",
    explanation: "A medicine to help with memory and thinking"
  },

  // Assessment terms
  "MMSE": {
    professional: "MMSE (Mini-Mental State Examination)",
    patient: "Memory Test Score",
    explanation: "A standard test doctors use to check memory and thinking skills (score out of 30)"
  },
  "Mini-Mental State Examination": {
    professional: "Mini-Mental State Examination",
    patient: "Memory Test",
    explanation: "A standard test doctors use to check memory and thinking skills"
  },

  // General medical terms
  "Comorbidities": {
    professional: "Comorbidities",
    patient: "Other Health Conditions",
    explanation: "Additional medical conditions you may have"
  },
  "pharmacological intervention": {
    professional: "pharmacological intervention",
    patient: "medication treatment",
    explanation: "Treatment using medicines"
  },
  "lifestyle modifications": {
    professional: "lifestyle modifications",
    patient: "healthy habit changes",
    explanation: "Changes to daily habits like diet, exercise, and sleep"
  },
  "cardiovascular risk factors": {
    professional: "cardiovascular risk factors",
    patient: "heart health risks",
    explanation: "Conditions that affect heart and blood vessel health"
  },
  "cognitive monitoring": {
    professional: "cognitive monitoring",
    patient: "memory check-ups",
    explanation: "Regular testing of memory and thinking skills"
  },
  "GI side effects": {
    professional: "GI side effects",
    patient: "stomach side effects",
    explanation: "Uncomfortable feelings in the stomach or digestive system"
  },
  "bradycardia": {
    professional: "bradycardia",
    patient: "slow heartbeat",
    explanation: "A slower than normal heart rate"
  },
  "renal dosing": {
    professional: "renal dosing",
    patient: "kidney-adjusted dose",
    explanation: "Medicine dose adjusted for kidney function"
  },

  // Disease stage terms
  "NonDemented": {
    professional: "No Alzheimer Dementia (normal MRI)",
    patient: "Healthy Brain",
    explanation: "No signs of Alzheimer's disease detected"
  },
  "VeryMildDemented": {
    professional: "Very Mild Alzheimer Dementia",
    patient: "Very Early Memory Changes",
    explanation: "Slight memory changes that may not affect daily life much"
  },
  "MildDemented": {
    professional: "Mild Alzheimer Dementia",
    patient: "Early-Stage Dementia",
    explanation: "Memory problems that start to affect daily activities"
  },
  "ModerateDemented": {
    professional: "Moderate Alzheimer Dementia",
    patient: "Mid-Stage Dementia",
    explanation: "Memory problems that require help with daily activities"
  },

  // Progression terms
  "estimated_timeline": {
    professional: "Estimated Timeline",
    patient: "Expected Timing",
    explanation: "When doctors expect changes to happen"
  },
  "optimistic_range": {
    professional: "Optimistic Range",
    patient: "Best-Case Scenario",
    explanation: "The most hopeful timing for changes"
  },
  "conservative_range": {
    professional: "Conservative Range",
    patient: "Worst-Case Scenario",
    explanation: "The longest timing for changes"
  },
  "confidence_level": {
    professional: "Confidence Level",
    patient: "How Sure We Are",
    explanation: "How confident doctors are in this estimate"
  },
  "modifying_factors": {
    professional: "Modifying Factors",
    patient: "Things That Can Change This",
    explanation: "Factors that might speed up or slow down progression"
  },
  "key_risks": {
    professional: "Key Risks",
    patient: "Important Risk Factors",
    explanation: "Things that might make the condition progress faster"
  }
}

// Helper function to get term based on mode
export function getTerm(term, patientMode = false) {
  const mapping = medicalTerms[term]
  if (!mapping) return term
  return patientMode ? mapping.patient : mapping.professional
}

// Helper to get explanation for a term
export function getExplanation(term, patientMode = false) {
  const mapping = medicalTerms[term]
  if (!mapping) return null
  return patientMode ? mapping.explanation : null
}

// Transform an object's values to use patient-friendly terms
export function transformMedicalTerms(obj, patientMode = false) {
  if (!obj || typeof obj !== 'object') return obj

  const result = {}
  for (const [key, value] of Object.entries(obj)) {
    if (typeof value === 'string') {
      // Check if the value matches any medical term
      let transformed = value
      for (const [medicalTerm, mapping] of Object.entries(medicalTerms)) {
        if (value.includes(medicalTerm)) {
          transformed = value.replace(
            medicalTerm,
            patientMode ? mapping.patient : mapping.professional
          )
          break
        }
      }
      result[key] = transformed
    } else if (Array.isArray(value)) {
      result[key] = value.map(item => transformMedicalTerms(item, patientMode))
    } else if (typeof value === 'object') {
      result[key] = transformMedicalTerms(value, patientMode)
    } else {
      result[key] = value
    }
  }
  return result
}
