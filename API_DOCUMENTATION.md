# NeuroDetect AI — Complete API Documentation

All API endpoints run locally on `http://localhost:8000`.
No cloud services. No data leaves your machine.

---

## Endpoints Overview

| Method | Endpoint | Description | Rate Limit |
|---|---|---|---|
| `GET` | `/` | Root health check | None |
| `GET` | `/api/health` | Detailed status — model, device, classes | None |
| `POST` | `/api/predict` | Single MRI scan — full analysis | 20 / minute |
| `POST` | `/api/predict/batch` | Batch of up to 10 MRI scans — triage mode | 5 / minute |
| `POST` | `/api/parse-patient-history` | Extract patient info from a PDF using Meditron | 10 / minute |

All rate limits are **per IP address**. Exceeding a limit returns **HTTP 429 Too Many Requests**.

---

## GET `/api/health`

Returns backend status. Polled every 5 seconds by the frontend.

**Response `200 OK`:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "device": "cuda",
  "classes": ["NonDemented", "VeryMildDemented", "MildDemented", "ModerateDemented"]
}
```

---

## POST `/api/predict`

Single-scan inference. Returns full clinical analysis including dual XAI images,
Meditron LLM clinical summary, medication recommendations, and progression timeline.

**Content-Type:** `multipart/form-data`

### Request Parameters

| Field | Type | Required | Constraints | Default |
|---|---|---|---|---|
| `file` | `UploadFile` | ✅ Yes | PNG/JPG/JPEG · max 10 MB | — |
| `age` | `Integer` | No | 0–120 | `65` |
| `gender` | `String` | No | max 30 chars | `"Not specified"` |
| `comorbidities` | `String` | No | max 200 chars · HTML/injection stripped | `""` |

### Error Responses

| Code | Condition |
|---|---|
| `400` | Invalid file type / age out of range / oversized field |
| `413` | File larger than 10 MB |
| `429` | Rate limit exceeded (>20 req/min per IP) |
| `503` | Model not yet loaded — wait and retry |

### Response `200 OK` — v3 Schema

```json
{
  "success": true,
  "predicted_class": "MildDemented",
  "confidence": 0.9867,
  "confidence_percentage": "98.7%",

  "per_model_predictions": {
    "ResNet50": {
      "probabilities": {
        "NonDemented": 0.05,
        "VeryMildDemented": 0.25,
        "MildDemented": 98.7,
        "ModerateDemented": 0.0
      },
      "predicted": "MildDemented",
      "confidence": 98.7,
      "weight": 35.2
    },
    "EfficientNet_B0": { "...": "..." },
    "DenseNet121": { "...": "..." }
  },

  "ensemble_weights": [35.2, 32.8, 32.0],

  "llm_powered": true,
  "llm_summary": "For this 72-year-old male patient with Hypertension and Diabetes, mild Alzheimer's...",

  "medication": {
    "drug_class": "Cholinesterase Inhibitors (first-line)",
    "agents": ["donepezil", "galantamine", "rivastigmine"],
    "dosage": "5 mg orally twice daily",
    "duration": "Long-term; reassess regularly",
    "mechanism": "acetylcholinesterase inhibitor",
    "considerations": ["Monitor for bradycardia", "Take with food"],
    "reasoning": "Given the patient's early stage and lack of renal impairment, donepezil is the optimal first-line choice.",
    "sources": [
      "FDA Label: Donepezil (Aricept) — https://www.accessdata.fda.gov/..."
    ],
    "disclaimer": "Clinical Decision Support only, NOT a prescription."
  },

  "progression": {
    "current_stage": "MildDemented",
    "next_stage": "ModerateDemented",
    "estimated_timeline": "10 years",
    "optimistic_range": "5-20 years",
    "conservative_range": "3-10 years",
    "confidence_level": "Moderate",
    "modifying_factors": ["Typical progression expected", "2 comorbidity(ies) may influence progression"],
    "disclaimer": "Population-based estimates. Individual progression varies significantly."
  },

  "mmse_estimate": {
    "score_min": 18,
    "score_max": 23,
    "label": "Mild Dementia",
    "description": "Noticeable memory loss; difficulty with complex tasks.",
    "color": "orange",
    "percentile": 43,
    "scale_max": 30,
    "source": "Folstein et al. Mini-Mental State Examination (1975)",
    "disclaimer": "Estimated from AI classification. Not a substitute for clinical MMSE."
  },

  "gradcam_images": {
    "original":     "data:image/png;base64,...",
    "heatmap":      "data:image/png;base64,...",
    "superimposed": "data:image/png;base64,..."
  },

  "eigencam_images": {
    "original":   "data:image/png;base64,...",
    "heatmap":    "data:image/png;base64,...",
    "annotated":  "data:image/png;base64,..."
  },

  "images": { "...": "same as gradcam_images — backwards compat alias" },

  "timing": {
    "upload_ms": 12.4,
    "preprocess_ms": 4.1,
    "inference_ms": 86.2,
    "gradcam_ms": 124.5,
    "eigencam_ms": 89.3,
    "llm_ms": 4120.5,
    "total_ms": 4437.0
  }
}
```

**Key fields:**

| Field | Description |
|---|---|
| `llm_powered` | `true` = Meditron LLM generated the clinical data. `false` = FDA hardcoded fallback. |
| `llm_summary` | Personalized clinical narrative (null if fallback) |
| `eigencam_images.annotated` | EigenCAM heatmap with brain region bounding boxes overlaid |

---

## POST `/api/predict/batch`

Accepts up to 10 MRI scans and processes them sequentially.
Returns results sorted by severity (ModerateDemented → NonDemented).
**Does NOT return XAI images** (skipped for speed — use single scan mode for XAI).

**Content-Type:** `multipart/form-data`

### Request Parameters

| Field | Type | Required | Constraints |
|---|---|---|---|
| `files` | `List[UploadFile]` | ✅ Yes | 1–10 files · PNG/JPG/JPEG · max 10 MB each |
| `age` | `Integer` | No | 0–120 · shared across all scans |
| `gender` | `String` | No | max 30 chars |
| `comorbidities` | `String` | No | max 200 chars |

### Response `200 OK`

```json
{
  "success": true,
  "total_files": 3,
  "successful": 3,
  "failed": 0,
  "processing_time_seconds": 24.5,
  "highest_risk_stage": "ModerateDemented",
  "stage_counts": {
    "ModerateDemented": 1,
    "MildDemented": 1,
    "NonDemented": 1
  },
  "results": [
    {
      "filename": "scan_03.jpg",
      "index": 2,
      "success": true,
      "predicted_class": "ModerateDemented",
      "confidence": 0.9734,
      "confidence_percentage": "97.3%",
      "severity_rank": 0,
      "risk_color": "red",
      "mmse_label": "Moderate Dementia",
      "mmse_range": "10–17"
    },
    { "...": "sorted by severity_rank ascending (0 = highest risk)" }
  ]
}
```

---

## POST `/api/parse-patient-history`

Accepts a patient history PDF. Uses PyMuPDF to extract text, then uses Meditron 7B
to identify and structure patient demographics and comorbidities.

**Content-Type:** `multipart/form-data`

### Request Parameters

| Field | Type | Required | Constraints |
|---|---|---|---|
| `file` | `UploadFile` | ✅ Yes | .pdf only · max 5 MB · typed text (not scanned images) |

### Response `200 OK`

```json
{
  "age": 72,
  "gender": "Male",
  "comorbidities": "Hypertension, Type 2 Diabetes, Atrial Fibrillation",
  "confidence": "high",
  "raw_snippet": "Patient: John D. Age 72. Admitted with...",
  "filename": "discharge_summary.pdf"
}
```

**Confidence levels:**

| Level | Meaning |
|---|---|
| `high` | All 3 fields (age, gender, comorbidities) were extracted |
| `medium` | At least 1 field was extracted |
| `low` | Nothing could be extracted — fields will be `null` |

### Notes

- Works best with **typed/digital PDFs** (discharge summaries, GP letters, clinical notes)
- **Does NOT support scanned image PDFs** — OCR is not implemented
- If Meditron is offline, all fields return `null` (no crash)
- All extracted comorbidities are sanitized before touching the LLM for the main analysis

---

## Security Properties

| Property | Implementation |
|---|---|
| Rate limiting | SlowAPI · per-IP · limits shown in endpoint table above |
| OOM Protection | Bounded memory file-reading caps payload sizes *before* full RAM allocation |
| File size cap | 10 MB for MRI scans · 5 MB for PDFs |
| CORS | Environment-restricted `ALLOWED_ORIGINS` (defaulting to safe local dev addresses) |
| Input sanitization | HTML tags + prompt injection patterns stripped from `gender` and `comorbidities` |
| Age validation | Must be integer in range 0–120 |
| Config isolation | All URLs, model names, and limits loaded from `backend/.env` |
| No secrets in code | Verified by automated scan — zero hardcoded keys or tokens |
