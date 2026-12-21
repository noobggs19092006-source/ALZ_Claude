"""
Alzheimer's Disease Detection - FastAPI Backend
Production-ready ML inference API with Grad-CAM explainability
"""

import os
import sys
import io
import re
import json
import base64
import asyncio
import logging
import time
from pathlib import Path
from typing import Optional
from contextlib import asynccontextmanager

import httpx
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import cv2
from fastapi import FastAPI, File, UploadFile, HTTPException, Form, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ValidationError
from typing import List
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from dotenv import load_dotenv

# Load environment variables from .env (backend directory)
load_dotenv(Path(__file__).parent / '.env')

# Add parent directory to path for imports
BACKEND_DIR = Path(__file__).parent
ROOT_DIR = BACKEND_DIR.parent
MODELS_DIR = ROOT_DIR / 'models'

sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(MODELS_DIR))

from ensemble_model_advanced import EnsembleModel

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============================================================================
# CONFIGURATION — loaded from .env; all sensitive values are environment vars
# ============================================================================

ROOT_DIR = Path(__file__).resolve().parent.parent
CHECKPOINT_PATH = ROOT_DIR / "checkpoints_advanced" / "ensemble_best.pth"
CLASS_NAMES = ['NonDemented', 'VeryMildDemented', 'MildDemented', 'ModerateDemented']
IMG_SIZE = 224
IMGNET_MEAN = [0.485, 0.456, 0.406]
IMGNET_STD = [0.229, 0.224, 0.225]

# Device configuration
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
logger.info(f"Using device: {DEVICE}")

# --- Security: upload limits ------------------------------------------------
# Max MRI upload size: 10 MB by default, overridable via .env
MAX_UPLOAD_BYTES: int = int(os.getenv("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))

# --- Rate limiting ----------------------------------------------------------
# Auth-style limit: 5 per 15 minutes (applied to sensitive routes)
# Inference limit : 20 per minute  (applied to /api/predict)
RATE_LIMIT_PREDICT: str = os.getenv("RATE_LIMIT_PREDICT", "20/minute")
RATE_LIMIT_AUTH:    str = os.getenv("RATE_LIMIT_AUTH",    "5/15minutes")

limiter = Limiter(key_func=get_remote_address)

# ============================================================================
# MEDITRON LLM RESPONSE SCHEMAS (Pydantic validation)
# ============================================================================

class MedicationResponse(BaseModel):
    """Schema for medication recommendations from Meditron LLM"""
    drug_class: str
    agents: List[str]
    dosage: str
    mechanism: str
    considerations: Optional[List[str]] = []
    reasoning: Optional[str] = None   # LLM's explanation for why this drug was chosen


class ProgressionResponse(BaseModel):
    """Schema for disease progression estimates from Meditron LLM"""
    estimated_timeline: str
    optimistic_range: str
    conservative_range: str
    confidence_level: str
    key_risks: Optional[List[str]] = []


class MeditronClinicalResponse(BaseModel):
    """Schema for complete Meditron clinical assessment.

    This schema validates that the LLM returns all required fields
    in the expected format. If validation fails, the system falls
    back to hardcoded clinical heuristics.
    """
    summary: str  # 2-3 sentence personalized summary
    medication: MedicationResponse
    progression: ProgressionResponse


# ============================================================================
# MODEL LOADING (Cached at startup)
# ============================================================================

class ModelContainer:
    """Singleton container for cached model"""
    model = None
    class_names = None
    gradcam_target_layer = None
    loading: bool = False   # True while background load is in progress
    error: str | None = None  # Set if loading failed

model_container = ModelContainer()


def load_model():
    """Load ensemble model and cache it.

    Optimisations vs. original:
    - weights_only=False used directly — the checkpoint's optimizer_state_dict
      is a standard Python dict, but weights_only=True rejects it in older
      PyTorch builds. The double try/except caused a wasted full-load.
    - Only the model_state_dict key is extracted; the large optimizer blob
      is discarded immediately so the GC can free it before eval().
    - EnsembleModel is constructed with weights=None so torchvision skips
      downloading ImageNet weights that would be overwritten anyway.
    """
    logger.info("Loading ensemble model...")

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Model checkpoint not found at: {CHECKPOINT_PATH}")

    # Build model skeleton — weights=None avoids any torchvision download.
    # The checkpoint below provides the actual trained weights.
    model = EnsembleModel(num_classes=4, pretrained=False)

    # Single-pass load; extract only what we need then drop the rest
    t0 = time.time()
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=False)
    model_state = checkpoint['model_state_dict']
    class_names  = checkpoint.get('class_names', CLASS_NAMES)
    del checkpoint          # free optimizer_state_dict + other blobs immediately
    logger.info(f"Checkpoint read in {time.time()-t0:.1f}s")

    t0 = time.time()
    model.load_state_dict(model_state)
    del model_state
    model.eval()
    model = model.to(DEVICE)
    logger.info(f"Weights loaded & model eval()-ready in {time.time()-t0:.1f}s")

    model_container.model = model
    model_container.class_names = class_names
    model_container.gradcam_target_layer = model.resnet50.layer4[-1]

    logger.info(f"Model loaded successfully. Classes: {model_container.class_names}")
    return model


# ============================================================================
# GRAD-CAM IMPLEMENTATION
# ============================================================================

class GradCAM:
    """Grad-CAM with proper hook management for memory safety"""

    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.hook_forward = None
        self.hook_backward = None

        # Register hooks
        self.hook_forward = target_layer.register_forward_hook(self.save_activation)
        self.hook_backward = target_layer.register_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output.detach()

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def remove_hooks(self):
        """Critical: Remove hooks to prevent memory leaks"""
        if self.hook_forward is not None:
            self.hook_forward.remove()
            self.hook_forward = None
        if self.hook_backward is not None:
            self.hook_backward.remove()
            self.hook_backward = None

    def generate_cam(self, input_image, target_class=None):
        """Generate Class Activation Map"""
        output = self.model(input_image)

        if target_class is None:
            target_class = output.argmax(dim=1)

        self.model.zero_grad()
        class_loss = output[0, target_class]
        class_loss.backward()

        gradients = self.gradients[0]
        activations = self.activations[0]

        weights = gradients.mean(dim=(1, 2))

        cam = torch.zeros(activations.shape[1:], device=activations.device)
        for i, w in enumerate(weights):
            cam += w * activations[i]

        cam = F.relu(cam)
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)

        return cam.cpu().numpy(), output


# ============================================================================
# EIGENCAM IMPLEMENTATION
# ============================================================================

class EigenCAM:
    """EigenCAM: single-pass XAI using SVD on target layer activations.

    Unlike Grad-CAM, EigenCAM requires no backward pass — it computes the
    principal component of the feature activation maps using SVD, producing
    a clean spatial attention map that highlights discriminative regions
    without gradient noise.

    Reference: Muhammad & Yeasin (2020), 'EigenCAM: Class Activation Map
    using Principal Components', IJCNN 2020.
    """

    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self.hook = target_layer.register_forward_hook(self._save_activation)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def remove_hook(self):
        """Must be called after use to prevent memory leaks."""
        if self.hook is not None:
            self.hook.remove()
            self.hook = None

    def generate_cam(self, input_image):
        """Generate EigenCAM activation map — no backward pass needed."""
        with torch.no_grad():
            output = self.model(input_image)

        acts = self.activations[0]  # shape: (C, H, W)
        C, H, W = acts.shape

        # Reshape to (C, H*W) and compute SVD
        A = acts.view(C, -1).cpu().float()
        # SVD: U, S, Vt = svd(A); first right singular vector Vt[0] is the top PC
        try:
            _, _, Vt = torch.linalg.svd(A, full_matrices=False)
            top_pc = Vt[0]  # shape: (H*W,)
        except Exception:
            # Fallback: mean across channels
            top_pc = A.mean(dim=0)

        cam = top_pc.view(H, W).numpy()

        # Take absolute value (sign is arbitrary in PCA) and normalize
        cam = np.abs(cam)
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)

        return cam, output


# ============================================================================
# BRAIN REGION ANNOTATION
# ============================================================================

# Pre-defined approximate anatomical ROI bounding boxes for a 224×224 axial
# brain MRI (standard orientation: superior view, nose up).
# These are population-average approximations — NOT atlas-registered.
# Coordinates: (x1, y1, x2, y2) — top-left to bottom-right.
BRAIN_REGIONS = [
    {
        'name': 'Hippocampus',
        'box': (72, 130, 152, 165),
        'color': (255, 215, 0),    # gold
        'side': 'bilateral'
    },
    {
        'name': 'Entorhinal Cortex',
        'box': (60, 155, 164, 185),
        'color': (255, 140, 0),    # orange
        'side': 'bilateral'
    },
    {
        'name': 'Temporal Lobe',
        'box': (20, 100, 70, 175),
        'color': (0, 200, 255),    # cyan
        'side': 'bilateral'
    },
    {
        'name': 'Parietal Lobe',
        'box': (55, 30, 169, 90),
        'color': (180, 100, 255),  # violet
        'side': 'bilateral'
    },
    {
        'name': 'Frontal Lobe',
        'box': (65, 10, 159, 55),
        'color': (100, 220, 120),  # green
        'side': 'bilateral'
    },
]


def annotate_brain_regions(image: np.ndarray, alpha: float = 0.75) -> np.ndarray:
    """Overlay approximate anatomical ROI bounding boxes on a brain image.

    Draws labeled bounding boxes for key Alzheimer's-relevant brain regions
    on the input RGB numpy array (expected 224×224 or larger).

    Args:
        image: RGB numpy array (H, W, 3) uint8
        alpha: opacity of the box outlines (not used for fill — outlines only)

    Returns:
        Annotated RGB numpy array
    """
    annotated = image.copy()
    h, w = annotated.shape[:2]
    scale_x = w / 224.0
    scale_y = h / 224.0

    for region in BRAIN_REGIONS:
        x1, y1, x2, y2 = region['box']
        x1 = int(x1 * scale_x); y1 = int(y1 * scale_y)
        x2 = int(x2 * scale_x); y2 = int(y2 * scale_y)
        color_bgr = (region['color'][2], region['color'][1], region['color'][0])  # RGB→BGR

        # Draw filled semi-transparent rectangle overlay
        overlay = annotated.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), region['color'], -1)  # filled, RGB
        cv2.addWeighted(overlay, 0.12, annotated, 0.88, 0, annotated)

        # Draw solid border
        cv2.rectangle(annotated, (x1, y1), (x2, y2), region['color'], 1)

        # Label — small font above the box
        label = region['name']
        font_scale = 0.32
        thickness = 1
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        lx = max(x1, 0)
        ly = max(y1 - 3, th + 2)
        # Background pill for readability
        cv2.rectangle(annotated, (lx - 1, ly - th - 1), (lx + tw + 1, ly + 1), (20, 20, 20), -1)
        cv2.putText(annotated, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, region['color'], thickness, cv2.LINE_AA)

    return annotated


# ============================================================================
# IMAGE PROCESSING
# ============================================================================

def preprocess_image(image: Image.Image, img_size: int = IMG_SIZE) -> torch.Tensor:
    """Preprocess image for inference"""
    image = image.resize((img_size, img_size), Image.LANCZOS)
    if image.mode != 'RGB':
        image = image.convert('RGB')

    image_array = np.array(image).astype(np.float32) / 255.0
    # Use float32 explicitly to avoid numpy upcasting to float64 (which would cause DoubleTensor mismatch)
    mean = np.array(IMGNET_MEAN, dtype=np.float32)
    std = np.array(IMGNET_STD, dtype=np.float32)
    image_normalized = (image_array - mean) / std
    tensor = torch.from_numpy(image_normalized).permute(2, 0, 1).unsqueeze(0).float()

    return tensor


def denormalize_image(tensor: torch.Tensor) -> np.ndarray:
    """Denormalize tensor for visualization"""
    # Move mean/std to same device as input tensor to avoid device mismatch errors
    mean = torch.tensor(IMGNET_MEAN, dtype=torch.float32).view(3, 1, 1).to(tensor.device)
    std = torch.tensor(IMGNET_STD, dtype=torch.float32).view(3, 1, 1).to(tensor.device)

    image = tensor * std + mean
    # Move to CPU before converting to numpy
    image = image.squeeze(0).permute(1, 2, 0).cpu().numpy()
    image = np.clip(image * 255, 0, 255).astype(np.uint8)

    return image


def create_gradcam_visualization(original_img, cam):
    """Create Grad-CAM 3-panel visualization (original / heatmap / superimposed)."""
    cam_resized = cv2.resize(cam, (original_img.shape[1], original_img.shape[0]))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    superimposed = cv2.addWeighted(heatmap, 0.4, original_img, 0.6, 0)
    return original_img, heatmap, superimposed


def create_eigencam_visualization(original_img, cam):
    """Create EigenCAM 3-panel visualization with brain region annotation.

    Uses COLORMAP_INFERNO for the heatmap to visually distinguish EigenCAM
    from Grad-CAM (JET). The annotated overlay has anatomical ROI boxes drawn.
    """
    cam_resized = cv2.resize(cam, (original_img.shape[1], original_img.shape[0]))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_INFERNO)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    superimposed = cv2.addWeighted(heatmap, 0.4, original_img, 0.6, 0)
    # Apply anatomical region annotation on the superimposed image
    annotated = annotate_brain_regions(superimposed)
    return original_img, heatmap, annotated


def image_to_base64(image: np.ndarray, format: str = "PNG") -> str:
    """Convert numpy array to base64 string"""
    pil_image = Image.fromarray(image)
    buffer = io.BytesIO()
    pil_image.save(buffer, format=format)
    return base64.b64encode(buffer.getvalue()).decode('utf-8')

# ============================================================================
# MEDITRON LLM INTEGRATION (via Ollama — config sourced from .env)
# ============================================================================

OLLAMA_URL:      str   = os.getenv("OLLAMA_URL",      "http://localhost:11434/api/generate")
MEDITRON_MODEL: str   = os.getenv("MEDITRON_MODEL",  "meditron:latest")
OLLAMA_TIMEOUT: float = float(os.getenv("OLLAMA_TIMEOUT", "45.0"))


# --- Input sanitization helpers -------------------------------------------
_PROMPT_INJECTION_RE = re.compile(
    r'(<[^>]+>|ignore previous|system prompt|\[INST\]|<\|im_start\|>|\\n|javascript:)',
    re.IGNORECASE
)


def sanitize_text(value: str, max_len: int, field_name: str) -> str:
    """Strip HTML tags and prompt-injection patterns; enforce length cap."""
    if not value:
        return ""
    stripped = _PROMPT_INJECTION_RE.sub('', value).strip()
    if len(stripped) > max_len:
        raise HTTPException(
            status_code=400,
            detail=f"'{field_name}' exceeds max allowed length of {max_len} characters."
        )
    return stripped


async def call_meditron_clinical(
    stage: str,
    age: int,
    gender: str,
    comorbidities: str
) -> dict | None:
    """Call Meditron via Ollama to generate a personalized clinical assessment.

    Uses the ChatML <|im_start|> template format that Meditron was trained on,
    with JSON-prefill so the model reliably finishes a structured JSON object.

    Returns a dict with keys 'summary', 'medication', 'progression' on success,
    or None if Ollama is unreachable / the LLM output is unparseable.
    """
    stage_labels = {
        'NonDemented': 'No Alzheimer Dementia (normal MRI)',
        'VeryMildDemented': 'Very Mild Alzheimer Dementia',
        'MildDemented': 'Mild Alzheimer Dementia',
        'ModerateDemented': 'Moderate Alzheimer Dementia',
    }
    stage_label = stage_labels.get(stage, stage)
    comorbidity_text = comorbidities.strip() if comorbidities.strip() else 'None'

    # ChatML seeded-prefill prompt — the model continues from {"summary":
    # to reliably output valid JSON without preamble.
    prompt = (
        f"<|im_start|>system\n"
        f"You are a clinical AI assistant specialized in Alzheimer disease management. "
        f"You respond ONLY with valid JSON objects containing personalized clinical recommendations."
        f"<|im_end|>\n"
        f"<|im_start|>user\n"
        f"Write a personalized clinical assessment JSON for:\n"
        f"- Patient age: {age}, gender: {gender}\n"
        f"- Comorbidities: {comorbidity_text}\n"
        f"- MRI classification: {stage_label}\n\n"
        f"The JSON must have EXACTLY these keys:\n"
        f"- summary: string (2-3 sentences, mention age, gender, comorbidities, and stage)\n"
        f"- medication: object with drug_class(str), agents(array of drug name strings), "
        f"dosage(str), mechanism(str), considerations(array of strings that reference the patient's specific comorbidities), "
        f"reasoning(str explaining WHY this medication class was chosen based on stage, age, and comorbidities)\n"
        f"- progression: object with estimated_timeline(str), optimistic_range(str), "
        f"conservative_range(str), confidence_level(str), key_risks(array of strings "
        f"that account for the patient's comorbidities as accelerating factors)\n"
        f"<|im_end|>\n"
        f"<|im_start|>assistant\n"
        f"{{\"summary\":"
    )

    payload = {
        "model": MEDITRON_MODEL,
        "prompt": prompt,
        "stream": False,
        "raw": True,
        "options": {
            "temperature": 0.15,
            "num_predict": 800,
            "stop": ["<|im_end|>", "<|im_start|>"]
        }
    }

    try:
        async with httpx.AsyncClient(timeout=OLLAMA_TIMEOUT) as client:
            resp = await client.post(OLLAMA_URL, json=payload)
            resp.raise_for_status()
            raw_text = resp.json().get("response", "")
    except Exception as e:
        logger.warning(f"Ollama/Meditron call failed: {e}")
        return None

    # ========================================================================
    # STEP 3: Parse and validate LLM response
    # ========================================================================
    # The model continues from the {"summary": prefix we gave it.
    # We reconstruct the full JSON string and attempt parsing.
    full_json_str = '{"summary":' + raw_text
    logger.debug(f"Meditron raw response (first 200 chars): {full_json_str[:200]}")

    # Try to parse the completed JSON directly first
    try:
        parsed = json.loads(full_json_str.strip())
    except json.JSONDecodeError:
        # Fallback: greedy extract outermost { ... } block
        # This handles cases where the model adds trailing text after the JSON
        match = re.search(r'\{.*\}', full_json_str, re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group())
            except json.JSONDecodeError:
                parsed = None
        else:
            parsed = None

    if parsed is None:
        logger.warning(f"Meditron response could not be parsed as JSON. Raw: {full_json_str[:300]}")
        return None

    # ========================================================================
    # STEP 4: Pydantic schema validation
    # ========================================================================
    # Validate the parsed JSON against our expected schema. This ensures:
    # - All required fields are present (summary, medication, progression)
    # - Nested objects have correct structure (drug_class, agents, etc.)
    # - Type safety (strings are strings, arrays are arrays)
    # If validation fails, we return None and fall back to hardcoded heuristics.
    try:
        validated = MeditronClinicalResponse.model_validate(parsed)
        logger.info(f"Meditron response validated successfully via Pydantic schema")
        # Return the validated dict (model_dump() gives us a clean dict)
        return validated.model_dump()
    except ValidationError as e:
        logger.warning(f"Meditron response failed Pydantic validation: {e}")
        # Don't return raw LLM output if it doesn't match our schema
        return None


async def get_meditron_clinical_assessment(
    stage: str,
    age: int,
    gender: str,
    comorbidities: str
) -> tuple[dict, dict, str | None]:
    """
    Get clinical assessment from Meditron LLM with hardcoded heuristic fallback.

    This function implements a two-tier approach:
    1. FIRST: Try to call Meditron 7B via Ollama for personalized assessment
    2. FALLBACK: Use hardcoded FDA/NIA-AA guideline-based heuristics

    The fallback ensures the system NEVER fails — if Ollama is offline,
    the model is unavailable, or the LLM output is malformed, we seamlessly
    fall back to evidence-based hardcoded recommendations.

    Args:
        stage: Predicted dementia stage (e.g., 'MildDemented')
        age: Patient age (used for timeline estimation)
        gender: Patient gender (included in LLM prompt)
        comorbidities: Comma-separated list of conditions (e.g., 'Diabetes, HTN')

    Returns:
        Tuple of (medication_dict, progression_dict, llm_summary_or_None)
        - llm_summary is None if fallback was used
    """
    # ========================================================================
    # STEP 1: Attempt to get personalized assessment from Meditron LLM
    # ========================================================================
    llm_result = await call_meditron_clinical(stage, age, gender, comorbidities)

    if llm_result and isinstance(llm_result, dict):
        logger.info("Meditron LLM assessment successful — using personalized output")

        # --- Build medication dict from LLM response ------------------------
        llm_med = llm_result.get("medication", {})
        # Include FDA/NIA-AA sources even for LLM responses (stage-based citations)
        llm_sources = _MEDICATION_SOURCES.get(stage, _MEDICATION_SOURCES['NonDemented'])
        medication = {
            "drug_class": llm_med.get("drug_class", ""),
            "agents": llm_med.get("agents", []),
            "dosage": llm_med.get("dosage", "Consult physician"),
            "duration": "Long-term; reassess regularly",
            "mechanism": llm_med.get("mechanism", ""),
            "considerations": llm_med.get("considerations", []),
            "reasoning": llm_med.get("reasoning", None),
            "disclaimer": "Clinical Decision Support only, NOT a prescription. Consult prescribing guidelines.",
            "source": "Meditron LLM — personalized to patient age, gender, and comorbidities",
            "sources": llm_sources
        }

        # --- Build progression dict from LLM response -----------------------
        llm_prog = llm_result.get("progression", {})
        stage_map = {
            'NonDemented': None,
            'VeryMildDemented': 'MildDemented',
            'MildDemented': 'ModerateDemented',
            'ModerateDemented': 'SevereDemented',
        }
        progression = {
            "current_stage": stage,
            "next_stage": stage_map.get(stage),
            "estimated_timeline": llm_prog.get("estimated_timeline", "Unknown"),
            "optimistic_range": llm_prog.get("optimistic_range", "N/A"),
            "conservative_range": llm_prog.get("conservative_range", "N/A"),
            "confidence_level": llm_prog.get("confidence_level", "Moderate"),
            "modifying_factors": llm_prog.get("key_risks", []),
            "disclaimer": "LLM-generated individual estimate. Consult neurologist for formal prognosis.",
            "source": "Meditron LLM"
        }

        llm_summary = llm_result.get("summary", None)
        return medication, progression, llm_summary

    # ========================================================================
    # STEP 2: Fallback to hardcoded heuristics (FDA/NIA-AA guidelines)
    # ========================================================================
    # This fallback is CRITICAL for production reliability:
    # - Ollama service offline → fallback activates
    # - Meditron model not pulled → fallback activates
    # - LLM returns malformed JSON → fallback activates
    # - Pydantic validation fails → fallback activates
    logger.info("Meditron unavailable or unparseable — using hardcoded clinical heuristics")
    medication = get_medication_recommendation(stage)
    progression = estimate_progression(stage, age, comorbidities)
    return medication, progression, None


# ============================================================================
# CLINICAL HEURISTICS (fallback / standalone)
# ============================================================================

# FDA / NIA-AA source citations for each dementia stage
_MEDICATION_SOURCES = {
    'NonDemented': [
        'NIA-AA Alzheimer\'s Prevention Guidelines (2018) — https://www.alz.org/media/Documents/alzheimers-dementia-prevention.pdf',
        'Livingston G et al. Lancet 2020: Dementia prevention, intervention, and care — https://doi.org/10.1016/S0140-6736(20)30367-6',
    ],
    'VeryMildDemented': [
        'FDA Label: Donepezil (Aricept) — https://www.accessdata.fda.gov/drugsatfda_docs/label/2014/019848Orig1s047.pdf',
        'FDA Label: Rivastigmine (Exelon) — https://www.accessdata.fda.gov/drugsatfda_docs/label/2013/020823s035.pdf',
        'FDA Label: Galantamine (Razadyne) — https://www.accessdata.fda.gov/drugsatfda_docs/label/2012/021169s019.pdf',
        'NIA-AA Guidelines 2018 — https://www.alzheimersdementia.com/article/S1552-5260(18)30089-6/fulltext',
    ],
    'MildDemented': [
        'FDA Label: Donepezil (Aricept) — https://www.accessdata.fda.gov/drugsatfda_docs/label/2014/019848Orig1s047.pdf',
        'FDA Label: Rivastigmine (Exelon) — https://www.accessdata.fda.gov/drugsatfda_docs/label/2013/020823s035.pdf',
        'NIA-AA Guidelines 2018 — https://www.alzheimersdementia.com/article/S1552-5260(18)30089-6/fulltext',
        'Birks JS. Cochrane Review: Cholinesterase inhibitors for AD (2006) — https://doi.org/10.1002/14651858.CD005593',
    ],
    'ModerateDemented': [
        'FDA Label: Memantine (Namenda) — https://www.accessdata.fda.gov/drugsatfda_docs/label/2013/021487s009lbl.pdf',
        'FDA Label: Donepezil (Aricept 23 mg) — https://www.accessdata.fda.gov/drugsatfda_docs/label/2012/022568s003lbl.pdf',
        'NIA-AA Guidelines 2018 — https://www.alzheimersdementia.com/article/S1552-5260(18)30089-6/fulltext',
        'Reisberg B et al. NEJM 2003: Memantine in Moderate-to-Severe AD — https://doi.org/10.1056/NEJMoa013128',
    ],
}


def get_medication_recommendation(stage: str) -> dict:
    """Get medication recommendation based on stage — includes FDA/NIA-AA source citations."""
    guidelines = {
        'NonDemented': {
            'drug_class': 'No pharmacological intervention indicated',
            'agents': [],
            'dosage': 'N/A',
            'duration': 'N/A',
            'mechanism': 'N/A',
            'considerations': [
                'Focus on lifestyle modifications',
                'Manage cardiovascular risk factors',
                'Regular cognitive monitoring'
            ]
        },
        'VeryMildDemented': {
            'drug_class': 'Cholinesterase Inhibitors (consider)',
            'agents': ['Donepezil (Aricept)', 'Rivastigmine (Exelon)', 'Galantamine (Razadyne)'],
            'dosage': 'Donepezil: 5-10 mg daily',
            'duration': 'Long-term; reassess every 6-12 months',
            'mechanism': 'Reversible inhibition of acetylcholinesterase',
            'considerations': [
                'Initiate at lowest dose',
                'Monitor for GI side effects',
                'Assess response after 3-6 months'
            ]
        },
        'MildDemented': {
            'drug_class': 'Cholinesterase Inhibitors (first-line)',
            'agents': ['Donepezil (Aricept)', 'Rivastigmine (Exelon)', 'Galantamine (Razadyne)'],
            'dosage': 'Donepezil: 5-10 mg daily (max 23 mg)',
            'duration': 'Long-term; continue while benefits observed',
            'mechanism': 'Increases synaptic acetylcholine',
            'considerations': [
                'Strongest evidence for donepezil',
                'Monitor for bradycardia',
                'Take with food to reduce GI effects'
            ]
        },
        'ModerateDemented': {
            'drug_class': 'Combination: ChEI + NMDA Antagonist',
            'agents': ['Donepezil + Memantine', 'Rivastigmine + Memantine'],
            'dosage': 'Memantine: 5-10 mg BID; Continue ChEI',
            'duration': 'Long-term combination therapy',
            'mechanism': 'NMDA antagonist + acetylcholinesterase inhibition',
            'considerations': [
                'Combination shows modest benefit',
                'Monitor for confusion/dizziness',
                'Renal dosing for memantine'
            ]
        }
    }

    rec = guidelines.get(stage, guidelines['NonDemented'])
    return {
        **rec,
        'reasoning': None,  # reasoning only provided by Meditron LLM path
        'sources': _MEDICATION_SOURCES.get(stage, _MEDICATION_SOURCES['NonDemented']),
        'source': 'FDA/NIA-AA Guideline Heuristics (fallback — Meditron LLM offline)',
        'disclaimer': 'Clinical Decision Support only, NOT a prescription. Consult prescribing guidelines.'
    }


def estimate_progression(stage: str, age: int, comorbidities: str) -> dict:
    """Estimate disease progression timeline"""
    data = {
        'NonDemented': {
            'next_stage': None,
            'timeline': 'No current evidence of dementia',
            'range': ('N/A', 'N/A'),
            'confidence': 'N/A'
        },
        'VeryMildDemented': {
            'next_stage': 'MildDemented',
            'timeline': '2-4 years average',
            'range': ('1-2 years', '5-7 years'),
            'confidence': 'Low-Moderate'
        },
        'MildDemented': {
            'next_stage': 'ModerateDemented',
            'timeline': '2-4 years average',
            'range': ('1-3 years', '4-8 years'),
            'confidence': 'Moderate'
        },
        'ModerateDemented': {
            'next_stage': 'SevereDemented',
            'timeline': '1-3 years average',
            'range': ('6 months - 2 years', '3-5 years'),
            'confidence': 'Moderate'
        }
    }

    info = data.get(stage, data['NonDemented'])

    # Modifying factors
    factors = []
    if age < 65:
        factors.append('Early-onset: Different progression pattern')
    elif age <= 75:
        factors.append('Typical progression expected')
    else:
        factors.append('May progress more rapidly')

    comorbidity_count = len([c for c in comorbidities.split(',') if c.strip()]) if comorbidities else 0
    if comorbidity_count == 0:
        factors.append('No reported comorbidities')
    elif comorbidity_count <= 2:
        factors.append(f'{comorbidity_count} comorbidity(ies) may influence progression')
    else:
        factors.append('Multiple comorbidities: Higher risk of acceleration')

    return {
        'current_stage': stage,
        'next_stage': info['next_stage'],
        'estimated_timeline': info['timeline'],
        'optimistic_range': info['range'][0],
        'conservative_range': info['range'][1],
        'confidence_level': info['confidence'],
        'modifying_factors': factors,
        'disclaimer': 'Population-based estimates. Individual progression varies significantly.'
    }


def get_mmse_estimate(stage: str) -> dict:
    """Return estimated MMSE range and visual scale metadata for a given dementia stage.

    MMSE (Mini-Mental State Examination) scores correlate directly with Alzheimer's stage:
    - 27-30: Cognitively normal
    - 24-26: Very mild impairment / borderline
    - 18-23: Mild dementia
    - 10-17: Moderate dementia
    - <10:   Severe dementia
    """
    mmse_data = {
        'NonDemented': {
            'score_min': 27, 'score_max': 30,
            'label': 'Normal Cognition',
            'description': 'No significant cognitive impairment detected.',
            'color': 'green',
            'percentile': 90
        },
        'VeryMildDemented': {
            'score_min': 24, 'score_max': 26,
            'label': 'Very Mild Impairment',
            'description': 'Minor memory lapses; may affect daily tasks slightly.',
            'color': 'yellow',
            'percentile': 68
        },
        'MildDemented': {
            'score_min': 18, 'score_max': 23,
            'label': 'Mild Dementia',
            'description': 'Noticeable memory loss; difficulty with complex tasks.',
            'color': 'orange',
            'percentile': 43
        },
        'ModerateDemented': {
            'score_min': 10, 'score_max': 17,
            'label': 'Moderate Dementia',
            'description': 'Significant memory loss; needs daily living assistance.',
            'color': 'red',
            'percentile': 18
        }
    }
    data = mmse_data.get(stage, mmse_data['NonDemented'])
    return {
        **data,
        'scale_max': 30,
        'source': 'Folstein et al. Mini-Mental State Examination (1975)',
        'disclaimer': 'Estimated from AI classification. Not a substitute for clinical MMSE administration.'
    }

# ============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Start a background thread to load the model so the HTTP server
    becomes reachable immediately.  Inference endpoints return 503 until
    the model is ready; the /api/ready endpoint reports loading progress.
    """
    import threading

    def _load():
        model_container.loading = True
        model_container.error = None
        try:
            load_model()
            logger.info("Background model load complete.")
        except Exception as exc:
            model_container.error = str(exc)
            logger.error(f"CRITICAL: Model failed to load: {exc}")
        finally:
            model_container.loading = False

    thread = threading.Thread(target=_load, daemon=True, name="model-loader")
    thread.start()
    logger.info("Model loading started in background thread — server is accepting requests.")
    yield
    logger.info("Shutting down backend.")

# IMPORTANT: lifespan=lifespan wires the startup/shutdown handler to this app
app = FastAPI(
    title="Alzheimer's Detection API",
    description="Clinical Decision Support System for Alzheimer's Disease Detection",
    version="1.0.0",
    lifespan=lifespan
)

# Wire SlowAPI rate limiter into the FastAPI app
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# CORS configuration - Restrict origins in production
ALLOWED_ORIGINS = os.getenv("CORS_ORIGINS", "http://localhost:5173,http://localhost:3000,http://127.0.0.1:5173,http://127.0.0.1:3000").split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


class ClinicalData(BaseModel):
    """Patient clinical data"""
    age: Optional[int] = 65
    gender: Optional[str] = "Not specified"
    comorbidities: Optional[str] = ""


class PredictionResponse(BaseModel):
    """API response structure — v3 with EigenCAM + Meditron LLM clinical assessment"""
    success: bool
    predicted_class: str
    confidence: float
    confidence_percentage: str
    # Per-model ensemble transparency
    per_model_predictions: dict
    ensemble_weights: list
    # Clinical heuristics (Meditron LLM or hardcoded fallback)
    medication: dict
    progression: dict
    mmse_estimate: dict
    llm_summary: Optional[str] = None   # Meditron-generated narrative, or None if fallback
    llm_powered: bool = False            # True when Meditron LLM was used
    # Dual XAI visualizations
    gradcam_images: dict   # JET colormap — Grad-CAM (gradient-weighted)
    eigencam_images: dict  # INFERNO colormap + brain annotations — EigenCAM (SVD-based)
    images: dict           # Alias for gradcam_images (backwards compat)
    # Performance timing breakdown (milliseconds)
    timing: Optional[dict] = None


@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "service": "Alzheimer's Detection API",
        "status": "running",
        "device": DEVICE,
        "model_loaded": model_container.model is not None
    }


@app.get("/api/health")
async def health_check():
    """Detailed health check"""
    return {
        "status": "healthy",
        "model_loaded": model_container.model is not None,
        "device": DEVICE,
        "classes": CLASS_NAMES
    }


@app.get("/api/ready")
async def ready_check():
    """Readiness probe — returns 200 once the model is fully loaded,
    202 while still loading, or 503 if loading failed.
    The frontend can poll this endpoint to show a loading state.
    """
    if model_container.model is not None:
        return JSONResponse(
            status_code=200,
            content={"ready": True, "loading": False, "device": DEVICE}
        )
    if model_container.error:
        return JSONResponse(
            status_code=503,
            content={"ready": False, "loading": False, "error": model_container.error}
        )
    return JSONResponse(
        status_code=202,
        content={"ready": False, "loading": True, "message": "Model is loading, please wait..."}
    )


@app.post("/api/predict", response_model=PredictionResponse)
@limiter.limit(RATE_LIMIT_PREDICT)
async def predict(
    request: Request,                                          # required by SlowAPI
    file: UploadFile = File(..., description="MRI scan image"),
    age: Optional[int] = Form(default=65),
    gender: Optional[str] = Form(default="Not specified"),
    comorbidities: Optional[str] = Form(default="")
):
    """
    Predict Alzheimer's disease stage from MRI scan.
    Rate-limited to 20 requests/minute per IP.
    Auth-equivalent limit (if auth added): 5 per 15 minutes — see RATE_LIMIT_AUTH.

    Returns:
    - Predicted class and confidence
    - Grad-CAM + EigenCAM visualizations (base64)
    - Meditron LLM medication recommendations & progression
    """
    # ── Input Validation ──────────────────────────────────────────────────────
    # 1. Validate age range
    if age is not None and not (0 <= age <= 120):
        raise HTTPException(status_code=400, detail="'age' must be between 0 and 120.")

    # 2. Sanitize free-text fields (strip HTML + prompt-injection patterns)
    gender_clean       = sanitize_text(gender       or 'Not specified', max_len=30,  field_name='gender')
    comorb_clean       = sanitize_text(comorbidities or '',             max_len=200, field_name='comorbidities')

    # 3. File-size guard: read first chunk without loading the entire file into memory
    contents = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Maximum allowed size is {MAX_UPLOAD_BYTES // (1024*1024)} MB."
        )
    # ─────────────────────────────────────────────────────────────────────────
    # Guard: ensure model is loaded before attempting inference
    if model_container.model is None or model_container.gradcam_target_layer is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. The server may still be initializing or encountered a startup error. Check backend logs."
        )

    # ========================================================================
    # TIMING: Initialize timing tracker
    # ========================================================================
    timing_start = time.time()
    timing = {
        "upload_ms": 0,
        "preprocess_ms": 0,
        "inference_ms": 0,
        "gradcam_ms": 0,
        "eigencam_ms": 0,
        "llm_ms": 0,
        "total_ms": 0
    }

    logger.info(f"Received prediction request: {file.filename}")

    # Validate file extension  (extension check must come before image parsing)
    if not file.filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        raise HTTPException(status_code=400, detail="Invalid file type. Accept PNG, JPG, JPEG")

    try:
        # contents already read and size-checked above — reuse directly
        t0 = time.time()
        image = Image.open(io.BytesIO(contents))
        timing["upload_ms"] = round((time.time() - t0) * 1000, 2)

        if image is None:
            raise HTTPException(status_code=400, detail="Could not read image")

        # Store original for visualization
        original_np = np.array(image.convert('RGB'))

        # Preprocess for inference
        t0 = time.time()
        input_tensor = preprocess_image(image).to(DEVICE)
        timing["preprocess_ms"] = round((time.time() - t0) * 1000, 2)

        # Run inference with GradCAM
        gradcam = GradCAM(model_container.model, model_container.gradcam_target_layer)

        try:
            t0 = time.time()
            cam, output = gradcam.generate_cam(input_tensor)

            # Ensemble prediction
            probs = F.softmax(output, dim=1)
            confidence, predicted_idx = torch.max(probs, 1)
            predicted_class = model_container.class_names[predicted_idx.item()]
            confidence_pct = confidence.item() * 100

            # Per-model predictions for ensemble transparency
            with torch.no_grad():
                out1, out2, out3 = model_container.model.get_individual_predictions(input_tensor)
                p1 = F.softmax(out1, dim=1)[0].cpu().tolist()
                p2 = F.softmax(out2, dim=1)[0].cpu().tolist()
                p3 = F.softmax(out3, dim=1)[0].cpu().tolist()

            # Ensemble weights (softmax-normalized learnable weights)
            raw_weights = model_container.model.weights.detach()
            norm_weights = torch.softmax(raw_weights, dim=0).cpu().tolist()

            per_model_predictions = {
                'ResNet50': {
                    'probabilities': {model_container.class_names[i]: round(p1[i] * 100, 2) for i in range(4)},
                    'predicted': model_container.class_names[p1.index(max(p1))],
                    'confidence': round(max(p1) * 100, 2),
                    'weight': round(norm_weights[0] * 100, 2)
                },
                'EfficientNet_B0': {
                    'probabilities': {model_container.class_names[i]: round(p2[i] * 100, 2) for i in range(4)},
                    'predicted': model_container.class_names[p2.index(max(p2))],
                    'confidence': round(max(p2) * 100, 2),
                    'weight': round(norm_weights[1] * 100, 2)
                },
                'DenseNet121': {
                    'probabilities': {model_container.class_names[i]: round(p3[i] * 100, 2) for i in range(4)},
                    'predicted': model_container.class_names[p3.index(max(p3))],
                    'confidence': round(max(p3) * 100, 2),
                    'weight': round(norm_weights[2] * 100, 2)
                }
            }

            # Generate Grad-CAM visualizations
            denorm_image = denormalize_image(input_tensor)
            orig, heatmap, superimposed = create_gradcam_visualization(denorm_image, cam)
            timing["gradcam_ms"] = round((time.time() - t0) * 1000, 2)

        finally:
            # CRITICAL: Remove Grad-CAM hooks to prevent memory leaks
            gradcam.remove_hooks()

        # ── EigenCAM — single-pass, no backward needed ──────────────────────
        eigencam = EigenCAM(model_container.model, model_container.gradcam_target_layer)
        try:
            t0 = time.time()
            eigen_cam, _ = eigencam.generate_cam(input_tensor)
            _, eigen_heatmap, eigen_annotated = create_eigencam_visualization(denorm_image, eigen_cam)
            timing["eigencam_ms"] = round((time.time() - t0) * 1000, 2)
        finally:
            eigencam.remove_hook()

        # Get clinical heuristics — Meditron LLM first, heuristic fallback
        # Uses sanitized inputs to prevent prompt injection
        t0 = time.time()
        medication, progression, llm_summary = await get_meditron_clinical_assessment(
            predicted_class, age, gender_clean, comorb_clean
        )
        timing["llm_ms"] = round((time.time() - t0) * 1000, 2)
        mmse_estimate = get_mmse_estimate(predicted_class)

        # Convert Grad-CAM images to base64
        gradcam_images = {
            'original':    f"data:image/png;base64,{image_to_base64(orig)}",
            'heatmap':     f"data:image/png;base64,{image_to_base64(heatmap)}",
            'superimposed': f"data:image/png;base64,{image_to_base64(superimposed)}"
        }

        # Convert EigenCAM images to base64
        eigencam_images = {
            'original':   f"data:image/png;base64,{image_to_base64(orig)}",
            'heatmap':    f"data:image/png;base64,{image_to_base64(eigen_heatmap)}",
            'annotated':  f"data:image/png;base64,{image_to_base64(eigen_annotated)}"
        }

        # ========================================================================
        # TIMING: Calculate total time
        # ========================================================================
        timing["total_ms"] = round((time.time() - timing_start) * 1000, 2)
        logger.info(f"Prediction complete: {predicted_class} ({confidence_pct:.1f}%) in {timing['total_ms']}ms")

        return PredictionResponse(
            success=True,
            predicted_class=predicted_class,
            confidence=confidence.item(),
            confidence_percentage=f"{confidence_pct:.1f}%",
            per_model_predictions=per_model_predictions,
            ensemble_weights=[round(w * 100, 2) for w in norm_weights],
            medication=medication,
            progression=progression,
            mmse_estimate=mmse_estimate,
            llm_summary=llm_summary,
            llm_powered=llm_summary is not None,
            gradcam_images=gradcam_images,
            eigencam_images=eigencam_images,
            images=gradcam_images,  # backwards compat
            timing=timing
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Prediction failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Inference failed: {str(e)}")


# ============================================================================
# BATCH PREDICTION ENDPOINT — "Triage Mode"
# ============================================================================

# Severity ordering for triage sort (highest risk = lowest index)
_SEVERITY_ORDER = {
    'ModerateDemented': 0,
    'MildDemented': 1,
    'VeryMildDemented': 2,
    'NonDemented': 3,
}


@app.post("/api/predict/batch")
@limiter.limit("5/minute")
async def predict_batch(
    request: Request,
    files: list[UploadFile] = File(..., description="Up to 10 MRI scans"),
    age: Optional[int] = Form(default=65),
    gender: Optional[str] = Form(default="Not specified"),
    comorbidities: Optional[str] = Form(default="")
):
    """
    Batch triage: process up to 10 MRI scans sequentially.
    Returns results sorted by severity (highest risk first).
    Rate-limited: 5 requests/minute per IP.
    """
    import time

    if model_container.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    if not files or len(files) == 0:
        raise HTTPException(status_code=400, detail="No files provided.")

    if len(files) > 10:
        raise HTTPException(status_code=400, detail="Maximum 10 files per batch request.")

    # Validate inputs once
    if age is not None and not (0 <= age <= 120):
        raise HTTPException(status_code=400, detail="'age' must be between 0 and 120.")
    gender_clean = sanitize_text(gender or 'Not specified', max_len=30, field_name='gender')
    comorb_clean = sanitize_text(comorbidities or '', max_len=200, field_name='comorbidities')

    start_time = time.time()
    results = []

    for idx, upload_file in enumerate(files):
        filename = upload_file.filename or f"scan_{idx+1}"
        try:
            # Validate extension
            if not filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                results.append({
                    "filename": filename,
                    "index": idx,
                    "success": False,
                    "error": "Invalid file type — only PNG/JPG accepted"
                })
                continue

            # Bounded read to prevent OOM
            contents = await upload_file.read(MAX_UPLOAD_BYTES + 1)
            if len(contents) > MAX_UPLOAD_BYTES:
                results.append({
                    "filename": filename,
                    "index": idx,
                    "success": False,
                    "error": f"File too large (max {MAX_UPLOAD_BYTES // (1024*1024)} MB)"
                })
                continue

            image = Image.open(io.BytesIO(contents))
            input_tensor = preprocess_image(image).to(DEVICE)

            # --- Inference (GradCAM only for batch — EigenCAM skipped for speed) ---
            gradcam = GradCAM(model_container.model, model_container.gradcam_target_layer)
            try:
                cam, output = gradcam.generate_cam(input_tensor)
                probs = F.softmax(output, dim=1)
                confidence, predicted_idx = torch.max(probs, 1)
                predicted_class = model_container.class_names[predicted_idx.item()]
                confidence_pct = confidence.item() * 100
            finally:
                gradcam.remove_hooks()

            mmse = get_mmse_estimate(predicted_class)

            results.append({
                "filename": filename,
                "index": idx,
                "success": True,
                "predicted_class": predicted_class,
                "confidence": round(confidence.item(), 4),
                "confidence_percentage": f"{confidence_pct:.1f}%",
                "severity_rank": _SEVERITY_ORDER.get(predicted_class, 4),
                "risk_color": mmse["color"],
                "mmse_label": mmse["label"],
                "mmse_range": f"{mmse['score_min']}–{mmse['score_max']}"
            })

        except Exception as e:
            results.append({
                "filename": filename,
                "index": idx,
                "success": False,
                "error": str(e)
            })

    # Sort by severity (highest risk first)
    results.sort(key=lambda r: r.get("severity_rank", 99))

    elapsed = round(time.time() - start_time, 2)
    successful = [r for r in results if r.get("success")]
    stage_counts = {}
    for r in successful:
        stage_counts[r["predicted_class"]] = stage_counts.get(r["predicted_class"], 0) + 1

    highest_risk = results[0]["predicted_class"] if successful else None

    logger.info(f"Batch complete: {len(successful)}/{len(files)} successful in {elapsed}s")

    return {
        "success": True,
        "total_files": len(files),
        "successful": len(successful),
        "failed": len(files) - len(successful),
        "processing_time_seconds": elapsed,
        "highest_risk_stage": highest_risk,
        "stage_counts": stage_counts,
        "results": results
    }


# ============================================================================
# PATIENT HISTORY PDF PARSING ENDPOINT
# ============================================================================

async def _extract_patient_info_with_llm(text: str) -> dict:
    """
    Use Meditron to extract structured patient info from a raw PDF text snippet.
    Returns dict with age (int|None), gender (str|None), comorbidities (str|None).
    """
    # Limit text sent to LLM to avoid token overflow
    text_snippet = text[:2500].replace('\n', ' ').strip()

    prompt = (
        f"<|im_start|>system\n"
        f"You are a clinical AI. Extract patient information from medical text. "
        f"Respond ONLY with a JSON object, no other text.\n"
        f"<|im_end|>\n"
        f"<|im_start|>user\n"
        f"From the following medical document text, extract patient information.\n"
        f"TEXT: {text_snippet}\n\n"
        f"Return JSON with EXACTLY these keys: "
        f"age (integer or null), gender (string or null), "
        f"comorbidities (comma-separated string of conditions or null).\n"
        f"<|im_end|>\n"
        f"<|im_start|>assistant\n"
        f"{{\"age\":"
    )

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(OLLAMA_URL, json={
                "model": MEDITRON_MODEL,
                "prompt": prompt,
                "stream": False,
                "raw": True,
                "options": {"temperature": 0.05, "num_predict": 200,
                            "stop": ["<|im_end|>", "<|im_start|>"]}
            })
            resp.raise_for_status()
            raw = resp.json().get("response", "")
    except Exception as e:
        logger.warning(f"PDF LLM extraction failed: {e}")
        return {"age": None, "gender": None, "comorbidities": None, "confidence": "low"}

    full_json = '{"age":' + raw
    try:
        parsed = json.loads(full_json.strip())
    except json.JSONDecodeError:
        m = re.search(r'\{.*\}', full_json, re.DOTALL)
        if m:
            try:
                parsed = json.loads(m.group())
            except Exception:
                return {"age": None, "gender": None, "comorbidities": None, "confidence": "low"}
        else:
            return {"age": None, "gender": None, "comorbidities": None, "confidence": "low"}

    # Validate extracted age
    age = parsed.get("age")
    if age is not None:
        try:
            age = int(age)
            if not (0 <= age <= 120):
                age = None
        except (ValueError, TypeError):
            age = None

    gender = parsed.get("gender")
    if gender and len(str(gender)) > 30:
        gender = None

    comorbidities = parsed.get("comorbidities")
    if comorbidities:
        comorbidities = sanitize_text(str(comorbidities), max_len=200, field_name="comorbidities")

    found_count = sum(1 for v in [age, gender, comorbidities] if v is not None)
    confidence = "high" if found_count == 3 else ("medium" if found_count >= 1 else "low")

    return {
        "age": age,
        "gender": gender,
        "comorbidities": comorbidities,
        "confidence": confidence
    }


@app.post("/api/parse-patient-history")
@limiter.limit("10/minute")
async def parse_patient_history(
    request: Request,
    file: UploadFile = File(..., description="Patient history PDF (max 5 MB)")
):
    """
    Extract patient demographics and comorbidities from a PDF document
    using PyMuPDF text extraction + Meditron LLM.

    Returns: {age, gender, comorbidities, confidence, raw_snippet}
    """
    import fitz  # PyMuPDF

    # Validate PDF
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")

    PDF_MAX = 5 * 1024 * 1024  # 5 MB
    # Bounded read to prevent OOM
    contents = await file.read(PDF_MAX + 1)
    if len(contents) > PDF_MAX:
        raise HTTPException(status_code=413, detail="PDF too large. Maximum 5 MB.")

    # Extract text with PyMuPDF
    try:
        pdf_doc = fitz.open(stream=contents, filetype="pdf")
        all_text = ""
        for page_num in range(min(pdf_doc.page_count, 5)):  # Read max 5 pages
            page = pdf_doc[page_num]
            all_text += page.get_text() + "\n"
        pdf_doc.close()
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Could not read PDF: {str(e)}")

    if not all_text.strip():
        return {
            "age": None, "gender": None, "comorbidities": None,
            "confidence": "low",
            "raw_snippet": "",
            "message": "No readable text found in PDF. Possibly a scanned image — OCR not supported."
        }

    # Extract structured info via Meditron
    extracted = await _extract_patient_info_with_llm(all_text)

    raw_snippet = all_text[:300].replace('\n', ' ').strip()

    logger.info(f"PDF parsed: {file.filename} → age={extracted['age']}, "
                f"gender={extracted['gender']}, confidence={extracted['confidence']}")

    return {
        **extracted,
        "raw_snippet": raw_snippet,
        "filename": file.filename
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
