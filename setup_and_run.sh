#!/bin/bash

#===============================================================================
# Alzheimer's Disease Detection - Setup and Run Script
#
# This script provides an interactive menu for all project operations.
#
# Usage: ./setup_and_run.sh
#===============================================================================

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Project directory
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

#-------------------------------------------------------------------------------
# Helper Functions
#-------------------------------------------------------------------------------

print_header() {
    echo ""
    echo "========================================================================"
    echo -e "${BLUE}$1${NC}"
    echo "========================================================================"
    echo ""
}

print_success() {
    echo -e "${GREEN}✅ $1${NC}"
}

print_warning() {
    echo -e "${YELLOW}⚠️  $1${NC}"
}

print_error() {
    echo -e "${RED}❌ $1${NC}"
}

check_python() {
    if ! command -v python3 &> /dev/null; then
        print_error "Python 3 is not installed. Please install Python 3.12 or higher."
        exit 1
    fi
    print_success "Python found: $(python3 --version)"
}

check_cuda() {
    if command -v nvidia-smi &> /dev/null; then
        print_success "NVIDIA Driver: $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
        print_success "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
    else
        print_warning "NVIDIA driver not found. Training will use CPU (slower)."
    fi
}

check_venv() {
    if [ -d "alzheimer_env" ]; then
        print_success "Virtual environment found"
        return 0
    else
        return 1
    fi
}

check_dataset() {
    if [ -d "data/Alzheimer_Fixed" ]; then
        print_success "Fixed dataset found"
        return 0
    else
        return 1
    fi
}

check_checkpoints() {
    if [ -f "checkpoints/best_model_fixed.pth" ]; then
        print_success "Single model checkpoint found"
        return 0
    else
        return 1
    fi
}

check_advanced_checkpoints() {
    if [ -f "checkpoints_advanced/ensemble_best.pth" ]; then
        print_success "Ensemble checkpoint found"
        return 0
    else
        return 1
    fi
}

#-------------------------------------------------------------------------------
# Setup Functions
#-------------------------------------------------------------------------------

setup_environment() {
    print_header "SETTING UP VIRTUAL ENVIRONMENT"

    if check_venv; then
        echo "Virtual environment already exists."
        read -p "Do you want to recreate it? (y/n): " recreate
        if [ "$recreate" != "y" ]; then
            return 0
        fi
        rm -rf alzheimer_env
    fi

    echo "Creating virtual environment..."
    python3 -m venv alzheimer_env
    print_success "Virtual environment created"

    echo "Activating environment..."
    source alzheimer_env/bin/activate

    echo "Upgrading pip..."
    pip install --upgrade pip

    echo ""
    echo "Installing dependencies from requirements.txt..."
    pip install -r requirements.txt

    print_success "Environment setup complete!"
}

verify_installation() {
    print_header "VERIFYING INSTALLATION"

    source alzheimer_env/bin/activate

    echo "Checking PyTorch..."
    python -c "import torch; print(f'  PyTorch: {torch.__version__}')"
    python -c "import torch; print(f'  CUDA Available: {torch.cuda.is_available()}')"

    echo "Checking torchvision..."
    python -c "import torchvision; print(f'  Torchvision: {torchvision.__version__}')"

    echo "Checking other dependencies..."
    python -c "import numpy; print(f'  NumPy: {numpy.__version__}')"
    python -c "import pandas; print(f'  Pandas: {pandas.__version__}')"
    python -c "import sklearn; print(f'  Scikit-learn: {sklearn.__version__}')"
    python -c "import matplotlib; print(f'  Matplotlib: {matplotlib.__version__}')"

    print_success "All dependencies verified!"
}

#-------------------------------------------------------------------------------
# Data Functions
#-------------------------------------------------------------------------------

create_data_split() {
    print_header "CREATING PROPER DATA SPLIT"

    if ! [ -d "data/Alzheimer_s Dataset" ]; then
        print_error "Original dataset not found in data/Alzheimer_s Dataset/"
        echo "Please ensure the dataset is in the correct location."
        exit 1
    fi

    source alzheimer_env/bin/activate
    python fix_data_split.py

    print_success "Data split created successfully!"
}

#-------------------------------------------------------------------------------
# Training Functions
#-------------------------------------------------------------------------------

train_single_model() {
    print_header "TRAINING SINGLE RESNET50 MODEL"

    source alzheimer_env/bin/activate

    if ! check_dataset; then
        print_warning "Fixed dataset not found. Creating data split first..."
        create_data_split
    fi

    python train_fixed.py

    print_success "Single model training complete!"
    echo "Checkpoint saved to: checkpoints/best_model_fixed.pth"
}

train_cv() {
    print_header "TRAINING WITH 5-FOLD CROSS-VALIDATION"

    source alzheimer_env/bin/activate

    if ! check_dataset; then
        print_warning "Fixed dataset not found. Creating data split first..."
        create_data_split
    fi

    echo "This will take approximately 3-4 hours depending on your GPU."
    read -p "Continue? (y/n): " confirm
    if [ "$confirm" != "y" ]; then
        return 0
    fi

    python train_cv_advanced.py

    print_success "Cross-validation training complete!"
}

train_ensemble() {
    print_header "TRAINING ENSEMBLE MODEL"

    source alzheimer_env/bin/activate

    if ! check_dataset; then
        print_warning "Fixed dataset not found. Creating data split first..."
        create_data_split
    fi

    echo "This will take approximately 45 minutes depending on your GPU."
    read -p "Continue? (y/n): " confirm
    if [ "$confirm" != "y" ]; then
        return 0
    fi

    python train_ensemble_advanced.py

    print_success "Ensemble training complete!"
}

#-------------------------------------------------------------------------------
# Evaluation Functions
#-------------------------------------------------------------------------------

evaluate_single() {
    print_header "EVALUATING SINGLE MODEL"

    source alzheimer_env/bin/activate

    if ! check_checkpoints; then
        print_warning "Single model checkpoint not found."
        read -p "Do you want to train the model first? (y/n): " train
        if [ "$train" = "y" ]; then
            train_single_model
        else
            return 0
        fi
    fi

    python evaluate_fixed.py

    print_success "Evaluation complete!"
    echo "Results saved to: results/"
}

evaluate_ensemble() {
    print_header "EVALUATING ENSEMBLE MODEL"

    source alzheimer_env/bin/activate

    if ! check_advanced_checkpoints; then
        print_warning "Ensemble checkpoint not found."
        read -p "Do you want to train the ensemble first? (y/n): " train
        if [ "$train" = "y" ]; then
            train_ensemble
        else
            return 0
        fi
    fi

    python evaluate_advanced.py

    print_success "Evaluation complete!"
    echo "Results saved to: results_advanced/"
}

generate_gradcam() {
    print_header "GENERATING GRAD-CAM VISUALIZATIONS"

    source alzheimer_env/bin/activate

    if ! check_advanced_checkpoints; then
        print_warning "Ensemble checkpoint not found."
        print_warning "Skipping Grad-CAM generation."
        return 0
    fi

    python gradcam_advanced.py

    print_success "Grad-CAM visualizations generated!"
    echo "Images saved to: results_advanced/gradcam_samples/"
}

#-------------------------------------------------------------------------------
# Quick Start Functions
#-------------------------------------------------------------------------------

quick_test() {
    print_header "QUICK TEST - RUNNING PRE-TRAINED MODELS"

    source alzheimer_env/bin/activate

    if ! check_dataset; then
        print_warning "Fixed dataset not found. Creating data split first..."
        create_data_split
    fi

    echo "Step 1: Evaluating single model..."
    evaluate_single

    echo ""
    echo "Step 2: Evaluating ensemble model..."
    evaluate_ensemble

    echo ""
    echo "Step 3: Generating Grad-CAM visualizations..."
    generate_gradcam

    print_success "Quick test complete!"
    echo ""
    echo "View results:"
    echo "  - Single model: results/FINAL_REPORT_FIXED.txt"
    echo "  - Ensemble: results_advanced/ADVANCED_EVALUATION_REPORT.txt"
    echo "  - Visualizations: results_advanced/gradcam_samples/"
}

fresh_start() {
    print_header "FRESH START - COMPLETE TRAINING FROM SCRATCH"

    echo "This will:"
    echo "  1. Create proper train/val/test split"
    echo "  2. Train single ResNet50 model (~45 min)"
    echo "  3. Train with 5-fold CV (~3-4 hours)"
    echo "  4. Train ensemble model (~45 min)"
    echo "  5. Evaluate all models"
    echo "  6. Generate Grad-CAM visualizations"
    echo ""
    echo "Total estimated time: 5-6 hours"
    echo ""

    read -p "Continue? (y/n): " confirm
    if [ "$confirm" != "y" ]; then
        return 0
    fi

    source alzheimer_env/bin/activate

    echo ""
    echo "Step 1: Creating data split..."
    create_data_split

    echo ""
    echo "Step 2: Training single model..."
    train_single_model

    echo ""
    echo "Step 3: Training with cross-validation..."
    train_cv

    echo ""
    echo "Step 4: Training ensemble..."
    train_ensemble

    echo ""
    echo "Step 5: Evaluating models..."
    evaluate_single
    evaluate_ensemble

    echo ""
    echo "Step 6: Generating Grad-CAM visualizations..."
    generate_gradcam

    print_success "Fresh start complete!"
}

#-------------------------------------------------------------------------------
# Main Menu
#-------------------------------------------------------------------------------

show_menu() {
    echo ""
    echo "========================================================================"
    echo "        ALZHEIMER'S DISEASE DETECTION - MAIN MENU"
    echo "========================================================================"
    echo ""
    echo "SETUP:"
    echo "  1) Setup virtual environment"
    echo "  2) Verify installation"
    echo ""
    echo "DATA:"
    echo "  3) Create proper train/val/test split"
    echo ""
    echo "TRAINING:"
    echo "  4) Train single ResNet50 model"
    echo "  5) Train with 5-fold cross-validation"
    echo "  6) Train ensemble model"
    echo ""
    echo "EVALUATION:"
    echo "  7) Evaluate single model"
    echo "  8) Evaluate ensemble model"
    echo "  9) Generate Grad-CAM visualizations"
    echo ""
    echo "QUICK OPTIONS:"
    echo "  a) Quick test (run pre-trained models)"
    echo "  b) Fresh start (complete training from scratch)"
    echo ""
    echo "  0) Exit"
    echo ""
    echo "========================================================================"
    echo ""
}

main() {
    cd "$PROJECT_DIR"

    print_header "ALZHEIMER'S DISEASE DETECTION PROJECT"

    check_python
    check_cuda

    while true; do
        show_menu
        read -p "Select an option: " choice

        case $choice in
            1)
                setup_environment
                ;;
            2)
                verify_installation
                ;;
            3)
                create_data_split
                ;;
            4)
                train_single_model
                ;;
            5)
                train_cv
                ;;
            6)
                train_ensemble
                ;;
            7)
                evaluate_single
                ;;
            8)
                evaluate_ensemble
                ;;
            9)
                generate_gradcam
                ;;
            a|A)
                quick_test
                ;;
            b|B)
                fresh_start
                ;;
            0)
                echo "Goodbye!"
                exit 0
                ;;
            *)
                print_error "Invalid option. Please try again."
                ;;
        esac
    done
}

# Run main function
main "$@"
