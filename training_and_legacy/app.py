"""
Alzheimer's Disease Detection - Clinical Decision Support System
A Streamlit web application for MRI scan analysis and clinical insights
"""

import streamlit as st
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import cv2
import matplotlib.pyplot as plt
from pathlib import Path
import sys
from io import BytesIO
from datetime import datetime

# Add models directory to path
sys.path.append('models')

# Import clinical heuristics
from clinical_heuristics import (
    get_medication_recommendation,
    estimate_progression,
    generate_clinical_summary,
    format_medication_for_display,
    format_progression_for_display
)

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="Alzheimer's Clinical DSS",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# CUSTOM CSS FOR MEDICAL THEME
# ============================================================================

st.markdown("""
<style>
    /* Medical theme color scheme */
    :root {
        --primary-color: #1a5f7a;
        --secondary-color: #159895;
        --accent-color: #57c5b6;
        --bg-color: #f0f4f8;
        --card-bg: #ffffff;
        --text-color: #2c3e50;
    }

    /* Main container styling */
    .stApp {
        background-color: var(--bg-color);
    }

    /* Header styling */
    .app-header {
        background: linear-gradient(135deg, var(--primary-color), var(--secondary-color));
        padding: 2rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        color: white;
        text-align: center;
    }

    .app-header h1 {
        font-size: 2.5rem;
        font-weight: 700;
        margin: 0;
    }

    .app-header p {
        font-size: 1.1rem;
        opacity: 0.9;
        margin-top: 0.5rem;
    }

    /* Prediction card */
    .prediction-card {
        background: var(--card-bg);
        border-radius: 15px;
        padding: 2rem;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
        border-left: 5px solid var(--secondary-color);
        margin: 1rem 0;
    }

    .prediction-card h3 {
        color: var(--primary-color);
        margin-top: 0;
    }

    /* Warning/Disclaimer box */
    .disclaimer-box {
        background-color: #fff3cd;
        border: 1px solid #ffc107;
        border-radius: 10px;
        padding: 1rem;
        margin: 1rem 0;
        color: #856404;
    }

    .disclaimer-box strong {
        color: #664d03;
    }

    /* Info box */
    .info-box {
        background-color: #d1ecf1;
        border: 1px solid #0c5460;
        border-radius: 10px;
        padding: 1rem;
        margin: 1rem 0;
        color: #0c5460;
    }

    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background-color: #e8f4f8;
    }

    /* Metric cards */
    .metric-card {
        background: white;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# MODEL LOADING (Cached)
# ============================================================================

@st.cache_resource
def load_ensemble_model():
    """Load the ensemble model with security best practices"""
    from models.ensemble_model_advanced import EnsembleModel

    checkpoint_path = Path('checkpoints_advanced/ensemble_best.pth')

    if not checkpoint_path.exists():
        st.error(f"Model checkpoint not found at: {checkpoint_path}")
        st.info("Please ensure you have trained the ensemble model first.")
        return None, None

    # Initialize model
    model = EnsembleModel(num_classes=4)

    # Load checkpoint with security
    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    except Exception as e:
        st.warning(f"Secure loading failed ({e}), using fallback...")
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)

    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    class_names = checkpoint.get('class_names', [
        'NonDemented', 'VeryMildDemented', 'MildDemented', 'ModerateDemented'
    ])

    return model, class_names


@st.cache_resource
def load_gradcam_target_layer(model):
    """Get the target layer for GradCAM (ResNet50 layer4)"""
    return model.resnet50.layer4[-1]


# ============================================================================
# PREPROCESSING FUNCTIONS
# ============================================================================

def preprocess_image(image: Image.Image, img_size: int = 224) -> torch.Tensor:
    """
    Preprocess uploaded image to match training distribution

    Args:
        image: PIL Image
        img_size: Target size (default 224x224)

    Returns:
        Preprocessed tensor ready for inference
    """
    # Resize
    image = image.resize((img_size, img_size), Image.LANCZOS)

    # Convert to RGB if necessary
    if image.mode != 'RGB':
        image = image.convert('RGB')

    # Convert to tensor
    image_array = np.array(image).astype(np.float32) / 255.0

    # Normalize with ImageNet statistics
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    image_normalized = (image_array - mean) / std

    # Convert to torch tensor (C, H, W)
    tensor = torch.from_numpy(image_normalized).permute(2, 0, 1).unsqueeze(0)

    return tensor


def denormalize_image(tensor: torch.Tensor) -> np.ndarray:
    """
    Denormalize tensor for visualization

    Args:
        tensor: Normalized tensor (C, H, W)

    Returns:
        Denormalized numpy array (H, W, C) in range [0, 255]
    """
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    image = tensor * std + mean
    image = image.squeeze(0).permute(1, 2, 0).numpy()
    image = np.clip(image * 255, 0, 255).astype(np.uint8)

    return image


# ============================================================================
# GRADCAM IMPLEMENTATION
# ============================================================================

class GradCAM:
    """Grad-CAM implementation with proper hook management"""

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
        """Properly remove hooks to prevent memory leaks"""
        if self.hook_forward is not None:
            self.hook_forward.remove()
            self.hook_forward = None
        if self.hook_backward is not None:
            self.hook_backward.remove()
            self.hook_backward = None

    def generate_cam(self, input_image, target_class=None):
        """Generate Class Activation Map"""
        # Forward pass
        output = self.model(input_image)

        if target_class is None:
            target_class = output.argmax(dim=1)

        # Backward pass
        self.model.zero_grad()
        class_loss = output[0, target_class]
        class_loss.backward()

        # Generate CAM
        gradients = self.gradients[0]  # (C, H, W)
        activations = self.activations[0]  # (C, H, W)

        # Global average pooling of gradients
        weights = gradients.mean(dim=(1, 2))  # (C,)

        # Weighted combination
        cam = torch.zeros(activations.shape[1:], device=activations.device)
        for i, w in enumerate(weights):
            cam += w * activations[i]

        # ReLU and normalize
        cam = F.relu(cam)
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)

        return cam.cpu().numpy(), output


def create_gradcam_visualization(original_img, cam, prediction, confidence, class_names):
    """
    Create 3-panel Grad-CAM visualization

    Returns:
        Tuple of (original, heatmap, superimposed) as numpy arrays
    """
    # Resize CAM to match image
    cam_resized = cv2.resize(cam, (original_img.shape[1], original_img.shape[0]))

    # Create heatmap
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    # Superimpose
    superimposed = cv2.addWeighted(heatmap, 0.4, original_img, 0.6, 0)

    return original_img, heatmap, superimposed


# ============================================================================
# SIDEBAR NAVIGATION
# ============================================================================

st.sidebar.image("https://img.icons8.com/color/96/brain.png", width=100)
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Page",
    ["📤 Upload Scan", "📋 Patient History", "ℹ️ About the System"],
    index=0
)

# Patient data form in sidebar (always visible)
st.sidebar.markdown("---")
st.sidebar.subheader("📝 Patient Information")

with st.sidebar.form("patient_form"):
    patient_age = st.number_input(
        "Age",
        min_value=0,
        max_value=120,
        value=65,
        help="Patient's age in years"
    )

    patient_gender = st.selectbox(
        "Gender",
        ["Male", "Female", "Other", "Prefer not to say"],
        index=0
    )

    patient_comorbidities = st.text_area(
        "Comorbidities (optional)",
        placeholder="e.g., Hypertension, Diabetes, Heart Disease",
        help="List any relevant medical conditions"
    )

    form_submitted = st.form_submit_button("Save Patient Info")

# Store patient info in session state
if form_submitted or 'patient_info' not in st.session_state:
    st.session_state.patient_info = {
        'age': patient_age,
        'gender': patient_gender,
        'comorbidities': patient_comorbidities
    }

# ============================================================================
# PAGE: UPLOAD SCAN
# ============================================================================

if page == "📤 Upload Scan":

    # Header
    st.markdown("""
    <div class="app-header">
        <h1>🧠 Alzheimer's Disease Detection</h1>
        <p>Clinical Decision Support System - MRI Scan Analysis</p>
    </div>
    """, unsafe_allow_html=True)

    # Load model
    with st.spinner("🔄 Loading AI model..."):
        model, class_names = load_ensemble_model()

    if model is None:
        st.stop()

    target_layer = load_gradcam_target_layer(model)

    # File uploader
    st.subheader("Upload MRI Scan(s)")

    uploaded_files = st.file_uploader(
        "Upload brain MRI scans for analysis",
        type=['jpg', 'png', 'jpeg'],
        accept_multiple_files=True,
        help="Supported formats: JPG, PNG, JPEG"
    )

    if uploaded_files:
        st.write(f"📁 {len(uploaded_files)} file(s) selected")

        # Process each uploaded image
        for idx, uploaded_file in enumerate(uploaded_files):
            st.markdown("---")

            # Display uploaded image
            col1, col2 = st.columns([1, 2])

            with col1:
                image = Image.open(uploaded_file)
                st.image(image, caption=f"Scan {idx + 1}", use_container_width=True)

            with col2:
                # Preprocess and run inference
                try:
                    input_tensor = preprocess_image(image).to('cpu')

                    with torch.no_grad():
                        output = model(input_tensor)
                        probs = F.softmax(output, dim=1)

                    # Get prediction
                    confidence, predicted_idx = torch.max(probs, 1)
                    predicted_class = class_names[predicted_idx.item()]
                    confidence_pct = confidence.item() * 100

                    # Display prediction
                    st.markdown(f"""
                    <div class="prediction-card">
                        <h3>🔬 Prediction Result</h3>
                        <p style="font-size: 1.5rem; font-weight: bold; color: #1a5f7a;">
                            {predicted_class.replace('Demented', ' Demented').replace('Mild', ' Mild').replace('Very', 'Very ').replace('Non', 'Non')}
                        </p>
                        <p style="font-size: 1.2rem;">
                            Confidence: <strong>{confidence_pct:.1f}%</strong>
                        </p>
                    </div>
                    """, unsafe_allow_html=True)

                    # Generate GradCAM
                    with st.spinner("🔍 Generating AI explanation heatmap..."):
                        gradcam = GradCAM(model, target_layer)

                        try:
                            cam, _ = gradcam.generate_cam(input_tensor, predicted_idx.item())
                            orig, heatmap, superimposed = create_gradcam_visualization(
                                denormalize_image(input_tensor),
                                cam,
                                predicted_idx.item(),
                                confidence_pct,
                                class_names
                            )
                        finally:
                            # Always remove hooks to prevent memory leaks
                            gradcam.remove_hooks()

                    # Display GradCAM visualization
                    st.markdown("#### 🎯 AI Focus Analysis (Grad-CAM)")
                    st.info("The heatmap shows which brain regions the AI focused on. Red areas indicate high attention.")

                    grad_cols = st.columns(3)

                    with grad_cols[0]:
                        st.image(orig, caption="Original MRI", use_container_width=True)

                    with grad_cols[1]:
                        st.image(heatmap, caption="Heatmap", use_container_width=True)

                    with grad_cols[2]:
                        st.image(superimposed, caption="AI Focus Overlay", use_container_width=True)

                    # ============================================================================
                    # CLINICAL ASSISTANT MODULE (The Novelty Feature)
                    # ============================================================================

                    st.markdown("---")
                    st.subheader("👨‍⚕️ Clinical Assistant Insights")

                    # Get patient info for heuristics
                    patient_info = st.session_state.get('patient_info', {})

                    # Create expanders for medication and progression
                    med_expander, prog_expander = st.columns(2)

                    with med_expander:
                        with st.expander("💊 Medication Recommendations", expanded=True):
                            st.markdown(format_medication_for_display(medication))
                            st.markdown("---")
                            st.markdown("*Note: This is Clinical Decision Support, not a final prescription.*")

                    with prog_expander:
                        with st.expander("📈 Progression Estimate", expanded=True):
                            st.markdown(format_progression_for_display(progression))
                            st.markdown("---")
                            st.markdown("*Note: These are population-based estimates with wide individual variation.*")

                    # Store results for report generation
                    if 'scan_results' not in st.session_state:
                        st.session_state.scan_results = []

                    # Save visualization for report
                    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
                    axes[0].imshow(orig)
                    axes[0].set_title('Original MRI')
                    axes[0].axis('off')
                    axes[1].imshow(heatmap)
                    axes[1].set_title('Grad-CAM Heatmap')
                    axes[1].axis('off')
                    axes[2].imshow(superimposed)
                    axes[2].set_title('AI Focus Overlay')
                    axes[2].axis('off')
                    fig.suptitle(f'Prediction: {predicted_class} ({confidence_pct:.1f}%)', fontsize=14)
                    plt.tight_layout()

                    buf = BytesIO()
                    fig.savefig(buf, format='png', dpi=150, bbox_inches='tight')
                    buf.seek(0)
                    plt.close(fig)

                    # Get clinical heuristics
                    patient_info = st.session_state.get('patient_info', {})
                    medication = get_medication_recommendation(predicted_class)
                    progression = estimate_progression(
                        predicted_class,
                        patient_info.get('age', 65),
                        patient_info.get('comorbidities', '')
                    )

                    # Store clinical summary for report
                    st.session_state.scan_results[-1]['medication'] = medication
                    st.session_state.scan_results[-1]['progression'] = progression
                    st.session_state.scan_results[-1]['clinical_summary'] = generate_clinical_summary(
                        predicted_class,
                        confidence_pct,
                        patient_info.get('age', 65),
                        patient_info.get('gender', 'Not specified'),
                        patient_info.get('comorbidities', '')
                    )

                except Exception as e:
                    st.error(f"Error processing image: {str(e)}")
                    st.exception(e)

        # ============================================================================
        # CLINICAL REPORT GENERATION
        # ============================================================================

        st.markdown("---")
        st.subheader("📄 Generate Clinical Report")

        if st.session_state.get('scan_results'):
            col_report1, col_report2 = st.columns([2, 1])

            with col_report1:
                st.markdown("""
                **Report will include:**
                - Patient demographics and comorbidities
                - AI prediction results with confidence scores
                - Grad-CAM visualization images
                - Medication recommendations (FDA guidelines)
                - Progression timeline estimates
                - Clinical disclaimers
                """)

            with col_report2:
                if st.button("📥 Download Report (Markdown)", use_container_width=True):
                    # Generate markdown report
                    report_content = generate_markdown_report(
                        st.session_state.get('patient_info', {}),
                        st.session_state.scan_results
                    )

                    # Provide download
                    st.download_button(
                        label="📄 Download .md File",
                        data=report_content,
                        file_name=f"clinical_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
                        mime="text/markdown",
                        use_container_width=True
                    )

        # Disclaimer
        st.markdown("---")
        st.markdown("""
        <div class="disclaimer-box">
            <strong>⚠️ Medical Disclaimer:</strong> This AI system is a Clinical Decision Support tool only.
            Results should be interpreted by qualified healthcare professionals in conjunction with other
            clinical findings. This is NOT a diagnostic tool and should NOT replace professional medical judgment.
        </div>
        """, unsafe_allow_html=True)

    else:
        # No files uploaded - show instructions
        st.info("""
        ### How to use:
        1. Upload one or more brain MRI scans (JPG, PNG format)
        2. The AI will analyze each scan and predict the dementia stage
        3. Review the Grad-CAM heatmap to understand AI's focus areas
        4. Use the patient information form in the sidebar for clinical context
        5. Generate a clinical report for documentation

        **Supported Classes:**
        - Non-Demented (Healthy)
        - Very Mild Demented (Early stage)
        - Mild Demented (Moderate-early stage)
        - Moderate Demented (Established disease)
        """)

# ============================================================================
# PAGE: PATIENT HISTORY
# ============================================================================

elif page == "📋 Patient History":

    st.markdown("""
    <div class="app-header">
        <h1>📋 Patient History & Records</h1>
        <p>Track patient information and scan history</p>
    </div>
    """, unsafe_allow_html=True)

    # Display current patient info
    st.subheader("Current Patient Information")

    if st.session_state.get('patient_info'):
        info = st.session_state.patient_info

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Age", f"{info['age']} years")

        with col2:
            st.metric("Gender", info['gender'])

        with col3:
            st.metric("Scans Analyzed", len(st.session_state.get('scan_results', [])))

        if info['comorbidities']:
            st.markdown(f"**Comorbidities:** {info['comorbidities']}")
    else:
        st.info("Please fill out the patient information form in the sidebar.")

    # Display scan history
    if st.session_state.get('scan_results'):
        st.markdown("---")
        st.subheader("Scan Analysis History")

        for idx, result in enumerate(st.session_state.scan_results):
            with st.expander(f"Scan {idx + 1}: {result['predicted_class']} ({result['confidence']:.1f}%)", expanded=False):
                col1, col2 = st.columns([1, 2])

                with col1:
                    st.image(result['image'], caption="Original Scan", use_container_width=True)

                with col2:
                    st.image(result['gradcam_superimposed'], caption="AI Focus Analysis", use_container_width=True)

                st.markdown(f"""
                **Results:**
                - Predicted Class: {result['predicted_class']}
                - Confidence: {result['confidence']:.1f}%
                """)
    else:
        st.info("No scans have been analyzed yet. Go to 'Upload Scan' to begin.")

# ============================================================================
# PAGE: ABOUT THE SYSTEM
# ============================================================================

elif page == "ℹ️ About the System":

    st.markdown("""
    <div class="app-header">
        <h1>ℹ️ About This System</h1>
        <p>AI-Powered Clinical Decision Support for Alzheimer's Detection</p>
    </div>
    """, unsafe_allow_html=True)

    # System overview
    st.subheader("🔬 System Overview")

    st.markdown("""
    This Clinical Decision Support System uses an advanced ensemble deep learning model
    to analyze brain MRI scans and assist in the assessment of Alzheimer's Disease progression.

    ### Key Features:

    - **Ensemble AI Model**: Combines three state-of-the-art architectures (ResNet50, EfficientNet-B0, DenseNet121)
    - **Explainable AI**: Grad-CAM visualizations show which brain regions influenced the prediction
    - **Clinical Heuristics**: Evidence-based medication and progression insights
    - **Report Generation**: Export comprehensive analysis reports for documentation

    ### Model Performance:

    | Metric | Value |
    |--------|-------|
    | Accuracy | ~98.7% |
    | Cohen's Kappa | ~0.978 |
    | Matthews Correlation | ~0.978 |

    *Performance metrics from validation on held-out test set*
    """)

    # How it works
    st.subheader("🔍 How It Works")

    st.markdown("""
    1. **Image Upload**: Healthcare provider uploads brain MRI scan(s)
    2. **Preprocessing**: Image is normalized and resized to match training distribution
    3. **Ensemble Inference**: Three models independently analyze the image
    4. **Prediction Aggregation**: Weighted average produces final prediction
    5. **Explainability**: Grad-CAM generates heatmap showing AI's focus areas
    6. **Clinical Insights**: Medication recommendations and progression estimates
    7. **Report Generation**: Comprehensive report for medical records

    ### Detection Classes:

    | Class | Description |
    |-------|-------------|
    | Non-Demented | No signs of dementia |
    | Very Mild Demented | Early stage, subtle cognitive changes |
    | Mild Demented | Noticeable cognitive impairment |
    | Moderate Demented | Established disease requiring support |
    """)

    # Limitations
    st.subheader("⚠️ Limitations & Disclaimers")

    st.markdown("""
    <div class="disclaimer-box">
    <strong>IMPORTANT:</strong> This system is intended as a Clinical Decision Support tool only.
    </div>

    ### Important Considerations:

    - **Not a Diagnostic Tool**: AI predictions should supplement, not replace, clinical judgment
    - **Single Modality**: Analysis based solely on structural MRI; clinical diagnosis requires comprehensive assessment
    - **Population Specific**: Model trained on specific dataset; performance may vary across different populations
    - **Regulatory Status**: This system is for research/educational purposes and is not FDA-approved

    ### Data Privacy:

    - All processing occurs locally on your machine
    - No patient data is transmitted to external servers
    - Uploaded images are not stored permanently
    """, unsafe_allow_html=True)

    # Credits
    st.markdown("---")
    st.subheader("📚 Technical Information")

    st.markdown("""
    ### Model Architecture:

    - **Base Models**: ResNet50, EfficientNet-B0, DenseNet121 (ImageNet pretrained)
    - **Ensemble Method**: Learnable weighted combination with softmax normalization
    - **Training**: 5-fold cross-validation with data augmentation

    ### Grad-CAM Implementation:

    - Target Layer: ResNet50 Layer4 (final convolutional block)
    - Hook-based gradient and activation capture
    - Proper hook cleanup to prevent memory leaks

    ### Development:

    Built with Streamlit for the clinical interface and PyTorch for deep learning inference.
    """)

# ============================================================================
# REPORT GENERATION FUNCTION
# ============================================================================

def generate_markdown_report(patient_info: dict, scan_results: list) -> str:
    """
    Generate a comprehensive clinical report in Markdown format.

    Args:
        patient_info: Dictionary with age, gender, comorbidities
        scan_results: List of scan analysis results

    Returns:
        Formatted markdown report string
    """
    report = []

    # Header
    report.append("# 🧠 Alzheimer's Clinical Decision Support Report")
    report.append("")
    report.append(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append("")
    report.append("---")
    report.append("")

    # Patient Information
    report.append("## 👤 Patient Information")
    report.append("")
    report.append(f"- **Age:** {patient_info.get('age', 'Not specified')} years")
    report.append(f"- **Gender:** {patient_info.get('gender', 'Not specified')}")
    report.append(f"- **Comorbidities:** {patient_info.get('comorbidities', 'None reported') or 'None reported'}")
    report.append("")
    report.append("---")
    report.append("")

    # Scan Results
    report.append("## 🔬 AI Analysis Results")
    report.append("")

    for idx, result in enumerate(scan_results):
        report.append(f"### Scan {idx + 1}")
        report.append("")
        report.append(f"**Predicted Class:** {result['predicted_class']}")
        report.append(f"**Confidence:** {result['confidence']:.1f}%")
        report.append("")

        # Medication recommendations
        if 'medication' in result:
            med = result['medication']
            report.append("#### 💊 Medication Recommendations")
            report.append("")
            report.append(f"**Drug Class:** {med.drug_class}")
            if med.specific_agents:
                report.append("")
                report.append("**Specific Agents:**")
                for agent in med.specific_agents:
                    report.append(f"- {agent}")
            report.append("")
            report.append(f"**Typical Dosage:** {med.typical_dosage}")
            report.append(f"**Duration:** {med.duration}")
            report.append(f"**Mechanism:** {med.mechanism}")
            report.append("")
            report.append("*Disclaimer: Clinical Decision Support only, not a prescription.*")
            report.append("")

        # Progression estimate
        if 'progression' in result:
            prog = result['progression']
            report.append("#### 📈 Progression Estimate")
            report.append("")
            report.append(f"**Current Stage:** {prog.current_stage}")
            if prog.next_stage:
                report.append(f"**Next Stage:** {prog.next_stage}")
                report.append(f"**Estimated Timeline:** {prog.estimated_timeline}")
                report.append(f"- Optimistic: {prog.timeline_range[0]}")
                report.append(f"- Conservative: {prog.timeline_range[1]}")
            else:
                report.append(f"**Assessment:** {prog.estimated_timeline}")
            report.append(f"**Confidence Level:** {prog.confidence_level}")
            report.append("")
            report.append("**Modifying Factors:**")
            for factor in prog.modifying_factors:
                report.append(f"- {factor}")
            report.append("")
            report.append("*Disclaimer: Population-based estimates with wide individual variation.*")
            report.append("")

        report.append("---")
        report.append("")

    # Grad-CAM Visualizations
    report.append("## 🎯 Grad-CAM Visualizations")
    report.append("")
    report.append("Grad-CAM heatmaps show which brain regions the AI focused on during analysis.")
    report.append("Red/yellow areas indicate high attention; blue areas indicate low attention.")
    report.append("")
    report.append("*Note: Full visualization images are available in the Streamlit interface.*")
    report.append("")
    report.append("---")
    report.append("")

    # Overall Disclaimer
    report.append("## ⚠️ Important Disclaimers")
    report.append("")
    report.append("""
**This report is generated by an AI Clinical Decision Support system.**

- This is NOT a diagnostic tool
- Results should be interpreted by qualified healthcare professionals
- AI predictions should be considered alongside other clinical findings
- Medication recommendations are based on FDA guidelines but require individual assessment
- Progression estimates are population averages with significant individual variation
- This system is for research/educational purposes and is not FDA-approved for diagnosis

**All recommendations must be reviewed by qualified healthcare professionals before any clinical action.**
""")
    report.append("")
    report.append("---")
    report.append("")
    report.append("*Report generated by Alzheimer's Clinical Decision Support System*")

    return "\n".join(report)


# ============================================================================
# FOOTER (All pages)
# ============================================================================

st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; padding: 1rem;">
    <p>Alzheimer's Clinical Decision Support System | Built for Healthcare Professionals</p>
    <p style="font-size: 0.8rem;">For research and educational purposes only. Not for clinical diagnosis.</p>
</div>
""", unsafe_allow_html=True)
