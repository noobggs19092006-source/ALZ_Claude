"""
Clinical Heuristics Module for Alzheimer's Disease Decision Support

This module provides evidence-based clinical decision support heuristics including:
- Medication recommendations based on FDA guidelines
- Progression timeline estimates based on patient factors

IMPORTANT: These are heuristic estimates for Clinical Decision Support ONLY.
They are NOT prescriptions and should NOT replace professional medical judgment.
"""

from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import warnings


# ============================================================================
# DATA CLASSES
# ============================================================================

@dataclass
class MedicationRecommendation:
    """Structure for medication recommendation output"""
    drug_class: str
    specific_agents: List[str]
    typical_dosage: str
    duration: str
    mechanism: str
    considerations: List[str]
    disclaimer: str


@dataclass
class ProgressionEstimate:
    """Structure for progression timeline estimate"""
    current_stage: str
    next_stage: Optional[str]
    estimated_timeline: str
    timeline_range: Tuple[str, str]
    confidence_level: str
    modifying_factors: List[str]
    disclaimer: str


# ============================================================================
# CLINICAL KNOWLEDGE BASE
# ============================================================================

# FDA-approved medication guidelines by stage
# Sources: FDA labeling, NIA-AA guidelines, UpToDate clinical resources
MEDICATION_GUIDELINES = {
    'NonDemented': MedicationRecommendation(
        drug_class="No pharmacological intervention indicated",
        specific_agents=[],
        typical_dosage="N/A",
        duration="N/A",
        mechanism="N/A",
        considerations=[
            "Focus on lifestyle modifications (diet, exercise, cognitive stimulation)",
            "Manage cardiovascular risk factors (hypertension, diabetes)",
            "Regular cognitive monitoring recommended for high-risk patients",
            "Consider baseline neuropsychological assessment"
        ],
        disclaimer="No medication recommended at this stage. Focus on prevention and risk reduction."
    ),

    'VeryMildDemented': MedicationRecommendation(
        drug_class="Cholinesterase Inhibitors (consider based on clinical assessment)",
        specific_agents=[
            "Donepezil (Aricept)",
            "Rivastigmine (Exelon)",
            "Galantamine (Razadyne)"
        ],
        typical_dosage="Donepezil: 5-10 mg daily; Rivastigmine: 1.5-6 mg BID; Galantamine: 4-12 mg BID",
        duration="Long-term; reassess every 6-12 months",
        mechanism="Reversible inhibition of acetylcholinesterase, increasing synaptic acetylcholine",
        considerations=[
            "Initiate at lowest dose and titrate slowly",
            "Monitor for GI side effects (nausea, diarrhea)",
            "Assess cognitive response after 3-6 months",
            "Consider cardiac history (bradycardia risk)",
            "Shared decision-making with patient and family essential"
        ],
        disclaimer="Medication decision should be individualized. Benefits in very mild stage are modest."
    ),

    'MildDemented': MedicationRecommendation(
        drug_class="Cholinesterase Inhibitors (first-line)",
        specific_agents=[
            "Donepezil (Aricept)",
            "Rivastigmine (Exelon)",
            "Galantamine (Razadyne)"
        ],
        typical_dosage="Donepezil: 5-10 mg daily (max 23 mg for moderate-severe); "
                       "Rivastigmine: 3-6 mg BID or 9.5-13.3 mg/24hr patch; "
                       "Galantamine: 8-12 mg BID",
        duration="Long-term; continue while cognitive benefits observed",
        mechanism="Reversible inhibition of acetylcholinesterase, increasing synaptic acetylcholine levels",
        considerations=[
            "Strongest evidence base for donepezil",
            "Titrate over 4-6 weeks to minimize side effects",
            "Monitor for bradycardia, especially with cardiac history",
            "GI side effects most common (take with food)",
            "Consider switching agents if one is not tolerated",
            "Memantine may be added as disease progresses"
        ],
        disclaimer="First-line treatment for mild Alzheimer's. Discuss realistic expectations with family."
    ),

    'ModerateDemented': MedicationRecommendation(
        drug_class="Combination Therapy: Cholinesterase Inhibitor + NMDA Receptor Antagonist",
        specific_agents=[
            "Donepezil (Aricept) + Memantine (Namenda)",
            "Rivastigmine (Exelon) + Memantine (Namenda)",
            "Galantamine (Razadyne) + Memantine (Namenda)"
        ],
        typical_dosage="Memantine: 5-10 mg BID (target 10 mg BID); "
                       "Continue ChEI at maximally tolerated dose",
        duration="Long-term combination therapy; reassess every 6 months",
        mechanism="Memantine: NMDA receptor antagonist regulating glutamate activity; "
                  "ChEI: Increases acetylcholine availability",
        considerations=[
            "Combination therapy shows modest benefit over monotherapy",
            "Memantine titration: 5 mg weekly to reach 10 mg BID",
            "Monitor for confusion, dizziness, headache (memantine side effects)",
            "Renal dosing required for memantine (CrCl < 30 mL/min)",
            "Continue ChEI even when adding memantine",
            "Consider behavioral symptoms management"
        ],
        disclaimer="Combination therapy is standard for moderate stage. Individual response varies significantly."
    )
}

# Progression timeline heuristics based on longitudinal studies
# IMPORTANT: These are population averages with wide individual variation
# Sources: NIA-AA, Alzheimer's Association, longitudinal cohort studies
PROGRESSION_DATA = {
    'NonDemented': {
        'next_stage': None,
        'baseline_risk': 'Age-dependent; ~10% at 65, doubles every 5 years',
        'timeline': 'N/A - No disease to progress',
        'timeline_range': (None, None),
        'confidence': 'N/A'
    },

    'VeryMildDemented': {
        'next_stage': 'MildDemented',
        'baseline_years': '2-4',
        'timeline_range': ('1-2 years', '5-7 years'),
        'confidence': 'Low-Moderate (high individual variability)',
        'modifiers': {
            'age_65_75': 'Slower progression typical',
            'age_75_plus': 'May progress more rapidly',
            'comorbidities_high': 'Accelerated progression risk',
            'comorbidities_low': 'May have slower progression',
            'on_medication': 'May modestly slow progression'
        }
    },

    'MildDemented': {
        'next_stage': 'ModerateDemented',
        'baseline_years': '2-4',
        'timeline_range': ('1-3 years', '4-8 years'),
        'confidence': 'Moderate (moderate individual variability)',
        'modifiers': {
            'age_65_75': 'Typically slower progression',
            'age_75_plus': 'Often faster progression',
            'comorbidities_high': 'Significantly accelerated risk',
            'comorbidities_low': 'May slow progression',
            'on_medication': 'May delay progression by 6-12 months on average'
        }
    },

    'ModerateDemented': {
        'next_stage': 'SevereDemented (not detected by this model)',
        'baseline_years': '1-3',
        'timeline_range': ('6 months - 2 years', '3-5 years'),
        'confidence': 'Moderate (depends on care quality and comorbidities)',
        'modifiers': {
            'age_65_75': 'May have slower progression with good care',
            'age_75_plus': 'Often more rapid decline',
            'comorbidities_high': 'Significantly increased risk of rapid decline',
            'comorbidities_low': 'Better prognosis with fewer complications',
            'on_medication': 'Combination therapy may delay progression'
        }
    }
}


# ============================================================================
# CLINICAL HEURISTIC FUNCTIONS
# ============================================================================

def get_medication_recommendation(predicted_stage: str) -> MedicationRecommendation:
    """
    Get medication recommendation based on predicted Alzheimer's stage.

    Args:
        predicted_stage: One of ['NonDemented', 'VeryMildDemented', 'MildDemented', 'ModerateDemented']

    Returns:
        MedicationRecommendation dataclass with FDA-guideline-based suggestions

    Note:
        This is Clinical Decision Support, NOT a prescription.
        Always consult current prescribing information and clinical guidelines.
    """
    if predicted_stage not in MEDICATION_GUIDELINES:
        raise ValueError(f"Unknown stage: {predicted_stage}")

    return MEDICATION_GUIDELINES[predicted_stage]


def estimate_progression(
    predicted_stage: str,
    patient_age: int,
    comorbidities: str = ""
) -> ProgressionEstimate:
    """
    Estimate disease progression timeline based on stage and patient factors.

    This is a HEURISTIC estimate based on population averages. Individual
    progression varies significantly based on numerous factors not captured
    by this simple model.

    Args:
        predicted_stage: Current predicted Alzheimer's stage
        patient_age: Patient's age in years
        comorbidities: Comma-separated list of comorbidities (optional)

    Returns:
        ProgressionEstimate dataclass with timeline estimate

    Note:
        These estimates are for informational purposes only.
        Actual progression is highly individual and unpredictable.
    """
    if predicted_stage not in PROGRESSION_DATA:
        raise ValueError(f"Unknown stage: {predicted_stage}")

    data = PROGRESSION_DATA[predicted_stage]

    # Build list of modifying factors
    modifying_factors = []

    # Age modifier
    if patient_age < 65:
        modifying_factors.append("Early-onset: May have different progression pattern")
    elif patient_age <= 75:
        modifying_factors.append(f"Age {patient_age}: Typical progression expected")
    else:
        modifying_factors.append(f"Age {patient_age}: May progress more rapidly")

    # Comorbidity modifier
    comorbidity_count = len([c for c in comorbidities.split(',') if c.strip()]) if comorbidities else 0

    if comorbidity_count == 0:
        modifying_factors.append("No reported comorbidities: Potentially slower progression")
    elif comorbidity_count <= 2:
        modifying_factors.append(f"{comorbidity_count} comorbidity(ies): May influence progression")
    else:
        modifying_factors.append(f"Multiple comorbidities ({comorbidity_count}): Higher risk of accelerated progression")

    # Specific high-risk comorbidities
    high_risk_conditions = ['diabetes', 'hypertension', 'cardiovascular', 'stroke', 'heart disease']
    if any(condition.lower() in comorbidities.lower() for condition in high_risk_conditions):
        modifying_factors.append("Cardiovascular/metabolic comorbidities present: Optimize management")

    # Format timeline
    if data['next_stage'] is None:
        timeline = "No current evidence of dementia. Focus on risk reduction."
        timeline_range = ("N/A", "N/A")
        confidence = "N/A"
    else:
        timeline = f"Average progression to {data['next_stage'].replace('Demented', ' Demented')}: {data['baseline_years']} years"
        timeline_range = (
            f"Optimistic: {data['timeline_range'][0]}",
            f"Conservative: {data['timeline_range'][1]}"
        )
        confidence = data['confidence']

    return ProgressionEstimate(
        current_stage=predicted_stage.replace('Demented', ' Demented'),
        next_stage=data['next_stage'].replace('Demented', ' Demented') if data['next_stage'] else None,
        estimated_timeline=timeline,
        timeline_range=timeline_range,
        confidence_level=confidence,
        modifying_factors=modifying_factors,
        disclaimer="These are population-based estimates. Individual progression varies significantly "
                   "and cannot be accurately predicted. Many patients deviate substantially from averages."
    )


def generate_clinical_summary(
    predicted_stage: str,
    confidence: float,
    patient_age: int,
    patient_gender: str,
    comorbidities: str = ""
) -> Dict:
    """
    Generate comprehensive clinical summary for a patient.

    Args:
        predicted_stage: AI-predicted Alzheimer's stage
        confidence: Prediction confidence percentage
        patient_age: Patient age
        patient_gender: Patient gender
        comorbidities: Comma-separated comorbidities

    Returns:
        Dictionary with complete clinical summary
    """
    medication = get_medication_recommendation(predicted_stage)
    progression = estimate_progression(predicted_stage, patient_age, comorbidities)

    return {
        'prediction': {
            'stage': predicted_stage.replace('Demented', ' Demented'),
            'confidence': f"{confidence:.1f}%"
        },
        'patient': {
            'age': patient_age,
            'gender': patient_gender,
            'comorbidities': comorbidities if comorbidities else 'None reported'
        },
        'medication': {
            'drug_class': medication.drug_class,
            'agents': medication.specific_agents,
            'dosage': medication.typical_dosage,
            'mechanism': medication.mechanism,
            'considerations': medication.considerations,
            'disclaimer': medication.disclaimer
        },
        'progression': {
            'current_stage': progression.current_stage,
            'next_stage': progression.next_stage,
            'timeline': progression.estimated_timeline,
            'range_optimistic': progression.timeline_range[0],
            'range_conservative': progression.timeline_range[1],
            'confidence': progression.confidence_level,
            'modifying_factors': progression.modifying_factors,
            'disclaimer': progression.disclaimer
        },
        'overall_disclaimer': "This report is generated by an AI Clinical Decision Support system. "
                             "All recommendations are heuristic and should be reviewed by qualified "
                             "healthcare professionals. This does not constitute medical advice or "
                             "prescription."
    }


# ============================================================================
# STREAMLIT DISPLAY HELPERS
# ============================================================================

def format_medication_for_display(medication: MedicationRecommendation) -> str:
    """Format medication recommendation for Streamlit display"""
    output = []
    output.append(f"**Drug Class:** {medication.drug_class}")

    if medication.specific_agents:
        output.append(f"\n**Specific Agents:**")
        for agent in medication.specific_agents:
            output.append(f"- {agent}")

    output.append(f"\n**Typical Dosage:** {medication.typical_dosage}")
    output.append(f"\n**Duration:** {medication.duration}")
    output.append(f"\n**Mechanism:** {medication.mechanism}")

    if medication.considerations:
        output.append(f"\n**Clinical Considerations:**")
        for consideration in medication.considerations:
            output.append(f"- {consideration}")

    return "\n".join(output)


def format_progression_for_display(progression: ProgressionEstimate) -> str:
    """Format progression estimate for Streamlit display"""
    output = []
    output.append(f"**Current Stage:** {progression.current_stage}")

    if progression.next_stage:
        output.append(f"\n**Next Stage:** {progression.next_stage}")
        output.append(f"\n**Estimated Timeline:** {progression.estimated_timeline}")
        output.append(f"- {progression.timeline_range[0]}")
        output.append(f"- {progression.timeline_range[1]}")
        output.append(f"\n**Confidence Level:** {progression.confidence_level}")
    else:
        output.append(f"\n{progression.estimated_timeline}")

    output.append(f"\n**Modifying Factors:**")
    for factor in progression.modifying_factors:
        output.append(f"- {factor}")

    return "\n".join(output)


# ============================================================================
# MAIN (Testing)
# ============================================================================

if __name__ == "__main__":
    # Test the clinical heuristics
    print("=" * 80)
    print("CLINICAL HEURISTICS MODULE - TEST")
    print("=" * 80)

    # Test each stage
    test_stages = ['NonDemented', 'VeryMildDemented', 'MildDemented', 'ModerateDemented']

    for stage in test_stages:
        print(f"\n{'=' * 40}")
        print(f"STAGE: {stage}")
        print(f"{'=' * 40}")

        med = get_medication_recommendation(stage)
        print(f"\nMEDICATION RECOMMENDATION:")
        print(format_medication_for_display(med))

        prog = estimate_progression(stage, patient_age=72, comorbidities="Hypertension, Diabetes")
        print(f"\nPROGRESSION ESTIMATE:")
        print(format_progression_for_display(prog))

    print(f"\n{'=' * 80}")
    print("TEST COMPLETE")
    print(f"{'=' * 80}")
