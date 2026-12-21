"""
Clinical Heuristics Module - Backend Utility
Evidence-based clinical decision support heuristics

IMPORTANT: This is Clinical Decision Support ONLY, not medical advice.
"""

from typing import Dict, List, Optional
from dataclasses import dataclass, asdict


@dataclass
class MedicationRecommendation:
    drug_class: str
    agents: List[str]
    dosage: str
    duration: str
    mechanism: str
    considerations: List[str]
    disclaimer: str


@dataclass
class ProgressionEstimate:
    current_stage: str
    next_stage: Optional[str]
    estimated_timeline: str
    optimistic_range: str
    conservative_range: str
    confidence_level: str
    modifying_factors: List[str]
    disclaimer: str


# FDA-based medication guidelines
MEDICATION_GUIDELINES: Dict[str, MedicationRecommendation] = {
    'NonDemented': MedicationRecommendation(
        drug_class="No pharmacological intervention indicated",
        agents=[],
        dosage="N/A",
        duration="N/A",
        mechanism="N/A",
        considerations=[
            "Focus on lifestyle modifications (diet, exercise, cognitive stimulation)",
            "Manage cardiovascular risk factors (hypertension, diabetes)",
            "Regular cognitive monitoring for high-risk patients",
            "Consider baseline neuropsychological assessment"
        ],
        disclaimer="No medication recommended. Focus on prevention and risk reduction."
    ),
    'VeryMildDemented': MedicationRecommendation(
        drug_class="Cholinesterase Inhibitors (consider based on clinical assessment)",
        agents=["Donepezil (Aricept)", "Rivastigmine (Exelon)", "Galantamine (Razadyne)"],
        dosage="Donepezil: 5-10 mg daily; Rivastigmine: 1.5-6 mg BID",
        duration="Long-term; reassess every 6-12 months",
        mechanism="Reversible inhibition of acetylcholinesterase",
        considerations=[
            "Initiate at lowest dose and titrate slowly",
            "Monitor for GI side effects (nausea, diarrhea)",
            "Assess cognitive response after 3-6 months",
            "Consider cardiac history (bradycardia risk)"
        ],
        disclaimer="Medication decision should be individualized. Benefits in very mild stage are modest."
    ),
    'MildDemented': MedicationRecommendation(
        drug_class="Cholinesterase Inhibitors (first-line)",
        agents=["Donepezil (Aricept)", "Rivastigmine (Exelon)", "Galantamine (Razadyne)"],
        dosage="Donepezil: 5-10 mg daily (max 23 mg); Rivastigmine: 3-6 mg BID",
        duration="Long-term; continue while cognitive benefits observed",
        mechanism="Increases synaptic acetylcholine availability",
        considerations=[
            "Strongest evidence base for donepezil",
            "Titrate over 4-6 weeks to minimize side effects",
            "Monitor for bradycardia, especially with cardiac history",
            "GI side effects most common (take with food)"
        ],
        disclaimer="First-line treatment for mild Alzheimer's. Discuss realistic expectations."
    ),
    'ModerateDemented': MedicationRecommendation(
        drug_class="Combination: Cholinesterase Inhibitor + NMDA Receptor Antagonist",
        agents=["Donepezil + Memantine (Namenda)", "Rivastigmine + Memantine"],
        dosage="Memantine: 5-10 mg BID; Continue ChEI at maximally tolerated dose",
        duration="Long-term combination therapy; reassess every 6 months",
        mechanism="NMDA antagonist regulating glutamate + acetylcholinesterase inhibition",
        considerations=[
            "Combination therapy shows modest benefit over monotherapy",
            "Memantine titration: 5 mg weekly to reach 10 mg BID",
            "Monitor for confusion, dizziness, headache",
            "Renal dosing required for memantine (CrCl < 30 mL/min)"
        ],
        disclaimer="Combination therapy is standard for moderate stage. Individual response varies."
    )
}

# Progression timeline heuristics (population averages)
PROGRESSION_DATA: Dict[str, dict] = {
    'NonDemented': {
        'next_stage': None,
        'timeline': 'No current evidence of dementia. Focus on risk reduction.',
        'range': ('N/A', 'N/A'),
        'confidence': 'N/A'
    },
    'VeryMildDemented': {
        'next_stage': 'MildDemented',
        'timeline': 'Average progression: 2-4 years',
        'range': ('1-2 years', '5-7 years'),
        'confidence': 'Low-Moderate (high individual variability)'
    },
    'MildDemented': {
        'next_stage': 'ModerateDemented',
        'timeline': 'Average progression: 2-4 years',
        'range': ('1-3 years', '4-8 years'),
        'confidence': 'Moderate (moderate individual variability)'
    },
    'ModerateDemented': {
        'next_stage': 'SevereDemented',
        'timeline': 'Average progression: 1-3 years',
        'range': ('6 months - 2 years', '3-5 years'),
        'confidence': 'Moderate (depends on care quality and comorbidities)'
    }
}


def get_medication_recommendation(stage: str) -> dict:
    """Get medication recommendation for predicted stage"""
    if stage not in MEDICATION_GUIDELINES:
        stage = 'NonDemented'

    rec = MEDICATION_GUIDELINES[stage]
    return asdict(rec)


def estimate_progression(stage: str, age: int, comorbidities: str) -> dict:
    """Estimate disease progression timeline"""
    if stage not in PROGRESSION_DATA:
        stage = 'NonDemented'

    data = PROGRESSION_DATA[stage]

    # Build modifying factors
    factors = []

    if age < 65:
        factors.append(f"Early-onset ({age} years): May have different progression pattern")
    elif age <= 75:
        factors.append(f"Age {age}: Typical progression expected")
    else:
        factors.append(f"Age {age}: May progress more rapidly")

    comorbidity_count = len([c for c in comorbidities.split(',') if c.strip()]) if comorbidities else 0

    if comorbidity_count == 0:
        factors.append("No reported comorbidities: Potentially slower progression")
    elif comorbidity_count <= 2:
        factors.append(f"{comorbidity_count} comorbidity(ies): May influence progression")
    else:
        factors.append(f"Multiple comorbidities ({comorbidity_count}): Higher risk of accelerated progression")

    # Check for high-risk conditions
    high_risk = ['diabetes', 'hypertension', 'cardiovascular', 'stroke', 'heart disease']
    if any(cond.lower() in comorbidities.lower() for cond in high_risk):
        factors.append("Cardiovascular/metabolic comorbidities: Optimize management")

    return asdict(ProgressionEstimate(
        current_stage=stage,
        next_stage=data['next_stage'],
        estimated_timeline=data['timeline'],
        optimistic_range=data['range'][0],
        conservative_range=data['range'][1],
        confidence_level=data['confidence'],
        modifying_factors=factors,
        disclaimer="Population-based estimates. Individual progression varies significantly and cannot be accurately predicted."
    ))


def generate_clinical_summary(
    predicted_stage: str,
    confidence: float,
    age: int,
    gender: str,
    comorbidities: str
) -> dict:
    """Generate comprehensive clinical summary"""
    return {
        'prediction': {
            'stage': predicted_stage,
            'confidence': f"{confidence:.1f}%"
        },
        'patient': {
            'age': age,
            'gender': gender,
            'comorbidities': comorbidities or 'None reported'
        },
        'medication': get_medication_recommendation(predicted_stage),
        'progression': estimate_progression(predicted_stage, age, comorbidities),
        'overall_disclaimer': "AI Clinical Decision Support only. All recommendations must be reviewed by qualified healthcare professionals."
    }
