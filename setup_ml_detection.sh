#!/bin/bash
# Setup script for ML-based figure detection
# Run this after activating your virtual environment

set -e  # Exit on error

echo "=================================="
echo "ML Detection Setup Script"
echo "=================================="
echo ""

# Check if in virtual environment
if [[ -z "$VIRTUAL_ENV" ]]; then
    echo "❌ ERROR: Not in a virtual environment!"
    echo ""
    echo "Please activate your virtual environment first:"
    echo "  source venv/bin/activate"
    echo ""
    exit 1
fi

echo "✓ Virtual environment detected: $VIRTUAL_ENV"
echo ""

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip --quiet
echo "✓ Pip upgraded"
echo ""

# Install PyTorch first (required by Detectron2)
echo "Installing PyTorch (CPU version)..."
echo "  This may take a few minutes..."
pip install torch>=2.0.0 torchvision>=0.15.0 --index-url https://download.pytorch.org/whl/cpu
echo "✓ PyTorch installed"
echo ""

# Install other base dependencies
echo "Installing other dependencies..."
pip install opencv-python>=4.8.0 imagehash>=4.3.1 numpy>=1.24.0
echo "✓ Additional ML dependencies installed"
echo ""

# Install existing dependencies (PyMuPDF, etc.)
echo "Installing existing project dependencies..."
pip install PyMuPDF>=1.23.0 reportlab>=4.0.0 Pillow>=10.0.0
pip install anthropic>=0.18.0 python-dotenv>=1.0.0 requests>=2.31.0
echo "✓ Project dependencies installed"
echo ""

# Install Detectron2 (now that PyTorch is available)
echo "Installing Detectron2 (this may take 5-10 minutes)..."
echo "  Compiling C++ extensions..."
pip install --no-build-isolation 'git+https://github.com/facebookresearch/detectron2.git'
echo "✓ Detectron2 installed"
echo ""

# Run tests
echo "Running verification tests..."
python test_ml_detection.py

echo ""
echo "=================================="
echo "Setup Complete!"
echo "=================================="
echo ""
echo "Next steps:"
echo "  1. Test on a sample PDF:"
echo "     python extraction_pipeline.py testPDFs/sample.pdf ./output"
echo ""
echo "  2. Read the setup guide:"
echo "     cat ML_SETUP.md"
echo ""
echo "  3. Configure settings in .env file"
echo ""
