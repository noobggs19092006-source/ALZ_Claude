# NeuroDetect AI — Full Stack Setup & Verification Guide

A production-ready, decoupled React + FastAPI clinical decision support system for Alzheimer's detection.
Features: 3-model ensemble AI, dual XAI (Grad-CAM + EigenCAM), Meditron LLM personalization,
batch triage, PDF patient history parsing, and Docker support.

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        NeuroDetect AI v3.0                           │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  ┌──────────────────────┐  HTTP   ┌────────────────────────────┐    │
│  │    React Frontend     │◄──────►│       FastAPI Backend       │    │
│  │  (Vite · port 5173)  │  :8000  │                            │    │
│  │                      │         │  POST /api/predict          │    │
│  │  • Single Scan mode  │         │  POST /api/predict/batch   │    │
│  │  • Batch Triage mode │         │  POST /api/parse-patient-  │    │
│  │  • PDF auto-fill     │         │       history              │    │
│  │  • Meditron banner   │         │  GET  /api/health          │    │
│  │  • PDF report export │         │                            │    │
│  └──────────────────────┘         └────────────────────────────┘    │
│                                            │                         │
│                              ┌─────────────▼─────────────┐          │
│                              │  3-Model Ensemble · GPU   │          │
│                              │  ResNet50 + EfficientNet- │          │
│                              │  B0 + DenseNet121         │          │
│                              │  98.67% Accuracy          │          │
│                              └─────────────┬─────────────┘          │
│                                            │                        │
│                              ┌─────────────▼─────────────┐          │
│                              │  Ollama · Meditron 7B LLM │          │
│                              │  localhost:11434 (local)  │          │
│                              └───────────────────────────┘          │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 📋 Prerequisites

| Requirement | Version | Notes |
|---|---|---|
| **Python** | 3.10+ | Tested with 3.12 |
| **Node.js** | 18+ | For frontend dev server |
| **NVIDIA GPU** | 6 GB+ VRAM | Recommended; CPU fallback works |
| **Ollama** | Latest | Install from [ollama.ai](https://ollama.ai) |
| **Meditron model** | 7B | Pull with: `ollama pull meditron` |
| **Docker** | 27+ | Optional — only for Docker deployment |

---

## 🚀 Method 1: Local Development (Recommended)

This is the standard way to run the app during development and demos.
You need **two terminal windows**.

> ⚠️ The Python virtual environment (`venv`) lives in the **ROOT** directory, NOT inside `backend/`.
> Always activate from project root.

### Terminal 1 — Start the Backend

```bash
# Navigate to project root
cd /media/aryan-k-k/2TB_KK2/ALZ_Claude

# Activate virtual environment
source venv/bin/activate

# Move into backend folder
cd backend

# Start the FastAPI server
python main.py
```

✅ You should see: `Uvicorn running on http://0.0.0.0:8000`
✅ You should see: `Model loaded successfully. Classes: [...]`

---

### Terminal 2 — Start the Frontend

```bash
cd /media/aryan-k-k/2TB_KK2/ALZ_Claude/frontend
npm run dev
```

✅ You should see: `Local: http://localhost:5173/`

Open `http://localhost:5173` in your browser.

---

### (Optional) Terminal 3 — Start Ollama (for Meditron LLM)

If Ollama is not running as a background service:

```bash
ollama serve
```

Meditron will be called automatically when you run an analysis. If Ollama is offline, the system
falls back gracefully to FDA-guideline heuristics — **it will not crash**.

---

## 🐳 Method 2: Docker (One-Command Deployment)

This builds and runs the entire frontend + backend stack in isolated containers.

> ⚠️ Docker uses CPU by default. To enable GPU inside Docker, uncomment the `deploy:` block
> in `docker-compose.yml` (requires NVIDIA Container Toolkit on your host).

```bash
# From project root
cd /media/aryan-k-k/2TB_KK2/ALZ_Claude

# Build both images (takes ~2-5 minutes first time)
docker compose build

# Run both containers
docker compose up

# Stop when done
docker compose down
```

✅ Frontend will be accessible at: `http://localhost:5173`
✅ Backend API will be accessible at: `http://localhost:8000`

> Note: Docker cannot reach your host Ollama by default. The `docker-compose.yml` already includes
> the `host.docker.internal` fix for Linux. If Meditron calls fail inside Docker, that is expected —
> the clinical fallback heuristics will still work perfectly.

---

## ✅ Verification Checklist — Run These Before Demo Day

### Step 1: Run Clinical Unit Tests (No server needed)

```bash
cd /media/aryan-k-k/2TB_KK2/ALZ_Claude
source venv/bin/activate
pytest tests/test_clinical.py -v
```

**Expected:** `13 passed` ✅

---

### Step 2: Run Full API Integration Tests (Backend must be running)

```bash
# In Terminal 1: Start backend first (see above)

# In Terminal 2: Run tests
cd /media/aryan-k-k/2TB_KK2/ALZ_Claude
source venv/bin/activate
pytest tests/test_api.py -v
```

**Expected:** `7 passed` ✅  
*(test_predict_valid_scan takes ~20s — the model needs to run inference)*

---

### Step 3: Manual Browser Verification

Open `http://localhost:5173` and check:

| Check | What to look for |
|---|---|
| ✅ Header buttons | Pulsing green **"System Online"** dot, **"How It Works"** button |
| ✅ Terminology Toggle | Top right toggle switches between **Professional / Patient-Friendly** language |
| ✅ PDF Auto-fill | Sidebar has green "Upload PDF & Auto-fill" button |
| ✅ Mode toggle | Blue **"Single Scan"** / Purple **"Batch Triage"** pill tabs visible |
| ✅ Demo mode | Click "Try a demo scan →" and pick **Mild** |
| ✅ Run analysis | Click **Run Analysis** — results appear in ~5-10 seconds |
| ✅ Workflow Diagram | "How This Analysis Worked" interactive pipeline card appears with ms timing |
| ✅ Algorithm tab | In AI Focus section, 3rd tab shows pipeline alongside Grad-CAM and EigenCAM |
| ✅ Meditron reasoning | Medication section shows FDA links + blockquote with Meditron's reasoning |
| ✅ Batch mode | Switch to Batch Triage tab, drag 2-3 scans, run batch |
| ✅ CSV & PDF exports | Verify Export CSV (batch) and Export PDF (single) |

---

### Step 4: Security Verification

```bash
# Test rate limiter — should get HTTP 429 after 20 rapid requests
python3 -c "
import httpx, time
client = httpx.Client(base_url='http://localhost:8000', timeout=5)
for i in range(22):
    try:
        r = client.get('/api/health')
        print(f'Request {i+1}: {r.status_code}')
    except Exception as e:
        print(f'Request {i+1}: Error - {e}')
"
```

```bash
# Test size guard — should get HTTP 413
python3 -c "
import httpx, io
big = io.BytesIO(b'X' * (11 * 1024 * 1024))
r = httpx.post('http://localhost:8000/api/predict',
    files={'file': ('big.jpg', big, 'image/jpeg')})
print('Status:', r.status_code)  # Should be 413
print('Detail:', r.json())
"
```

```bash
# Test age validation — should get HTTP 400
python3 -c "
import httpx, io
fake = io.BytesIO(b'fake')
r = httpx.post('http://localhost:8000/api/predict',
    files={'file': ('img.jpg', fake, 'image/jpeg')},
    data={'age': '999'})
print('Status:', r.status_code)  # Should be 400
"
```

---

### Step 5: Docker Smoke Test (Optional)

```bash
cd /media/aryan-k-k/2TB_KK2/ALZ_Claude
docker compose build 2>&1 | tail -5
# Expected: Successfully built ... / exporter

docker compose up -d
sleep 10
curl http://localhost:8000/api/health
# Expected: {"status":"healthy","model_loaded":true,...}

docker compose down
```

---

## 💡 Using the Application

### Single Scan Mode
1. Fill in patient details in the left sidebar (or use PDF auto-fill)
2. Upload an MRI scan (or click **"Try a demo scan →"**)
3. Click **Run Analysis**
4. Navigate the results — expand the **How This Analysis Worked** diagram, view XAI visualizations, Meditron summary, MMSE, Medication sources, and Progression timeline
5. Use the **Terminology Toggle** in the header to simplify medical jargon
6. Export the full clinical PDF via the floating button

### Batch Triage Mode
1. Click the **"Batch Triage"** tab in the mode toggle
2. Drag up to 10 MRI scan files into the drop zone
3. Click **"Run Triage Analysis"**
4. View results sorted by severity (red/high-risk first)
5. Export results as a `.csv` spreadsheet

### PDF Patient History Auto-fill
1. In the sidebar, click **"Upload PDF & Auto-fill"**
2. Upload a typed patient history document (discharge summary, clinical notes)
3. Meditron reads the PDF and extracts age, gender, comorbidities
4. Fields marked **"✓ Auto-filled"** are pre-populated — you can still edit them

---

## 🛑 Troubleshooting

### `ModuleNotFoundError: No module named 'fastapi'`
You forgot to activate your virtual environment.
```bash
source venv/bin/activate  # Run from project ROOT
```

### `ModuleNotFoundError: No module named 'slowapi'` or `dotenv` or `fitz`
Install the new packages:
```bash
pip install slowapi python-dotenv pymupdf httpx
```

### Frontend shows `Connecting...` forever
- Confirm the backend is running in Terminal 1
- Check that port `8000` is not blocked by a firewall
- Open `http://localhost:8000/api/health` directly in a browser

### `npm ERR!` during `npm run dev`
```bash
cd frontend
rm -rf node_modules package-lock.json
npm install
npm run dev
```

### Meditron banner says "FDA Guidelines" (not personalized)
Ollama is not running, or Meditron is not pulled. Run:
```bash
ollama serve          # in a separate terminal
ollama pull meditron  # first time only
```

### Batch takes too long
Normal. Each scan takes ~5-10 seconds on GPU. A 10-scan batch can take ~90 seconds.
The queue shows real-time status per file.
