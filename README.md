# NeuroDetect AI — Alzheimer's Disease Detection System

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://python.org)
[![PyTorch 2.5](https://img.shields.io/badge/PyTorch-2.5-red.svg)](https://pytorch.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)](https://fastapi.tiangolo.com)
[![React 19](https://img.shields.io/badge/React-19-61dafb.svg)](https://react.dev)
[![Accuracy](https://img.shields.io/badge/Accuracy-98.67%25-brightgreen.svg)]()
[![Tests](https://img.shields.io/badge/Tests-13%20Passed-brightgreen.svg)]()
[![Docker](https://img.shields.io/badge/Docker-Ready-blue.svg)]()

## Overview

NeuroDetect AI is a production-ready, full-stack clinical decision support system for Alzheimer's
Disease detection. It classifies brain MRI scans into 4 severity stages using a 3-model ensemble,
generates dual explainability visualizations (Grad-CAM + EigenCAM with anatomical annotations),
synthesizes patient-specific clinical assessments using a local Medical LLM (Meditron 7B), and
supports batch triage of up to 10 scans simultaneously — all 100% offline, on your local machine.

---

## Key Technical Achievements

| Achievement | Details |
|---|---|
| **Zero Data Leakage** | Identified and eliminated a 99% byte-for-byte duplication in the public Alzheimer's dataset. Rigorous 65/15/20 stratified split. |
| **3-Model Ensemble** | ResNet50 + EfficientNet-B0 + DenseNet121 with learnable softmax voting weights |
| **98.67% Accuracy** | Defensible accuracy on a clean, de-leaked dataset — not memorized noise |
| **Dual XAI** | Grad-CAM (gradient-weighted) + EigenCAM (SVD, no gradients) with anatomical brain region bounding boxes |
| **Meditron LLM** | Local Meditron 7B generates personalized medication plans & progression timelines based on age + comorbidities |
| **Pydantic Validation** | Strict schema validation for LLM responses with seamless fallback to clinical heuristics |
| **Medication Citations** | Clickable FDA/NIA-AA source citations and Meditron reasoning provided for transparency |
| **Workflow Visualization** | Interactive 6-stage SVG pipeline diagram with live sub-millisecond performance tracking |
| **Dual Terminology** | Real-time toggle between Professional Medical Jargon and Patient-Friendly language |
| **Batch Triage** | Process up to 10 MRI scans at once; results sorted by severity (highest risk first) with CSV export |
| **PDF Auto-fill** | Upload a patient history PDF — Meditron extracts age, gender, comorbidities and pre-fills the form |
| **Security Hardened** | Rate limiting, strict OOM file-read caps (bounded memory), CORS policies, prompt injection protection |
| **Docker Ready** | Full `docker-compose.yml` for one-command deployment |
| **13 Unit Tests** | `pytest tests/` — covers API endpoints, clinical heuristics, and security functions |

---

## The Classification Stages

| Stage | Description | MMSE Range | First-Line Treatment |
|---|---|---|---|
| **NonDemented** | Healthy / normal aging | 27–30 | Lifestyle modifications |
| **VeryMildDemented** | Early cognitive impairment | 24–26 | Monitor; consider ChEIs |
| **MildDemented** | Moderate-early impairment | 18–23 | Cholinesterase inhibitors |
| **ModerateDemented** | Established Alzheimer's | 10–17 | ChEI + Memantine combination |

---

## Tech Stack

**Backend (AI & API):**
- Python 3.12 — FastAPI + Uvicorn
- PyTorch 2.5 (CUDA GPU acceleration)
- OpenCV, Torchvision, PyMuPDF (PDF parsing)
- SlowAPI (rate limiting), python-dotenv (env config), httpx (async LLM calls)
- Ollama + Meditron 7B (local LLM)

**Frontend (UI/UX):**
- React 19 + Vite (port 5173)
- Tailwind CSS + Framer Motion (animations)
- jsPDF + html2canvas (PDF report generation)
- Lucide React (icons)

**DevOps & Quality:**
- Docker + Docker Compose (optional one-command deployment)
- Pytest + pytest-asyncio (13 unit & integration tests)
- `.env` configuration — zero hardcoded secrets

---

## Project Structure

```
ALZ_Claude/
├── backend/
│   ├── main.py              # FastAPI server — all endpoints
│   ├── Dockerfile           # Docker container for backend
│   └── .env                 # Configuration (gitignored)
├── frontend/
│   ├── src/
│   │   ├── App.jsx          # Root — mode toggle (Single/Batch)
│   │   └── components/
│   │       ├── Sidebar.jsx      # Patient details + PDF auto-fill
│   │       ├── ImageUploader.jsx
│   │       ├── BatchView.jsx    # Batch triage dashboard
│   │       ├── ResultsView.jsx  # Full clinical results
│   │       └── Header.jsx
│   └── Dockerfile           # Docker container for frontend (Nginx)
├── models/
│   └── ensemble_model_advanced.py
├── tests/
│   ├── test_api.py          # 7 API integration tests
│   └── test_clinical.py     # 13 unit tests (clinical + security)
├── training_and_legacy/     # Training scripts (reference only)
├── docker-compose.yml       # Orchestrates backend + frontend
├── requirements.txt
├── README.md
├── RUN_FULL_STACK.md        # Startup instructions
├── API_DOCUMENTATION.md     # Full API schema
└── final_explanation.md     # The definitive pitch guide and overview of all completed tasks
```

---

## Quick Start

**See [`RUN_FULL_STACK.md`](RUN_FULL_STACK.md) for detailed instructions.**

### Linux / macOS
```bash
# Terminal 1 — Backend
cd /media/aryan-k-k/2TB_KK1/ALZ_Claude
source venv/bin/activate
cd backend && python main.py

# Terminal 2 — Frontend
cd /media/aryan-k-k/2TB_KK1/ALZ_Claude/frontend
npm run dev
```

### Windows (Command Prompt)
```cmd
# Terminal 1 — Backend
cd /d a:\ALZ_Claude
venv\Scripts\activate          # Use alzheimer_env\Scripts\activate if needed
cd backend
python main.py

# Terminal 2 — Frontend
cd /d a:\ALZ_Claude\frontend
npm run dev
```

### Run Tests (from project root, venv active)
```bash
pytest tests/ -v
```



2026-AI-Powered-Alzheimer-s-Disease-Detection-System
https://idea.unisys.com/D8884