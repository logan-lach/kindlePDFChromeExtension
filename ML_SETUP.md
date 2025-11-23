# ML Detection Setup Guide

This guide will help you set up the ML-based figure/table detection system using PubLayNet.

## Prerequisites

- Python 3.8 or higher
- macOS (instructions provided for Mac, adapt for other OS)
- At least 2GB free disk space (for model weights and dependencies)

## Installation Steps

### 1. Activate Virtual Environment

**IMPORTANT**: Always activate your virtual environment before installing dependencies or running the model.

```bash
cd /Users/loganlach/repo/kindlePDF_Project
source venv/bin/activate
```

You should see `(venv)` in your terminal prompt.

### 2. Install PyTorch First

**IMPORTANT**: PyTorch must be installed before Detectron2.

Install PyTorch CPU version:

```bash
pip install torch>=2.0.0 torchvision>=0.15.0 --index-url https://download.pytorch.org/whl/cpu
```

This uses the CPU-only version which is smaller and faster to install.

### 3. Install Other Dependencies

Install the remaining ML dependencies:

```bash
pip install opencv-python>=4.8.0 imagehash>=4.3.1 numpy>=1.24.0
```

Install existing project dependencies:

```bash
pip install PyMuPDF>=1.23.0 reportlab>=4.0.0 Pillow>=10.0.0
pip install anthropic>=0.18.0 python-dotenv>=1.0.0 requests>=2.31.0
```

### 4. Install Detectron2

Now that PyTorch is installed, Detectron2 can be built:

```bash
pip install --no-build-isolation 'git+https://github.com/facebookresearch/detectron2.git'
```

**Note**: The `--no-build-isolation` flag is important - it allows Detectron2 to use the PyTorch we just installed instead of creating an isolated build environment.

**Note**: This may take 5-10 minutes as it compiles C++ extensions.

**Troubleshooting**:
- If you get "No module named 'torch'" error, make sure you installed PyTorch first (step 2)
- If you still get torch errors, try: `pip install --no-build-isolation --no-deps 'git+https://github.com/facebookresearch/detectron2.git'`
- If you get compiler errors, you may need to install Xcode Command Line Tools:
  ```bash
  xcode-select --install
  ```

### 5. Verify Installation

Run the test script to verify everything is installed correctly:

```bash
python test_ml_detection.py
```

Expected output:
```
Testing imports...
  ✓ PyTorch 2.x.x
  ✓ TorchVision 0.x.x
  ✓ OpenCV 4.x.x
  ✓ ImageHash
  ✓ PyMuPDF x.x.x
  ✓ Detectron2 0.x

Testing model loading...
  ✓ Model loaded successfully
  ✓ Device: cpu
  ✓ Confidence threshold: 0.7

🎉 All tests passed!
```

### 6. First Run - Model Download

The first time you run detection, the PubLayNet model weights (~200MB) will be downloaded automatically:

```bash
python extraction_pipeline.py testPDFs/sample.pdf ./output
```

The model will be cached in `~/.cache/publaynet/` and won't need to be downloaded again.

## Configuration

### Environment Variables

Copy the example environment file and configure settings:

```bash
cp .env.example .env
```

Edit `.env` to customize:

```bash
# ML Detection Settings
DETECTION_DPI=150          # Lower = faster detection
EXTRACTION_DPI=300         # Higher = better quality output
CONFIDENCE_THRESHOLD=0.7   # 0.0-1.0, higher = fewer false positives
MODEL_CACHE_DIR=~/.cache/publaynet
NUM_WORKERS=4              # Parallel workers for batch processing
```

## Usage

### Basic Usage

Extract figures from a single PDF:

```bash
python extraction_pipeline.py paper.pdf ./output
```

This will:
1. Detect figures and tables using ML
2. Extract them as high-quality PNGs
3. Save to `./output/paper/page_X/figure_Y.png`
4. Generate a `manifest.json` with metadata

### With Custom Settings

```bash
# Higher quality extraction
python extraction_pipeline.py paper.pdf ./output --extraction-dpi 400

# Lower confidence threshold (more detections)
python extraction_pipeline.py paper.pdf ./output --confidence-threshold 0.5

# Use fallback detection methods
python extraction_pipeline.py paper.pdf ./output --detection-method combined
```

### Test on Sample PDF

If you have test PDFs in `testPDFs/`:

```bash
python test_ml_detection.py testPDFs/sample.pdf
```

## Performance Expectations

### CPU Performance (No GPU)

Based on benchmarks with Detectron2 on CPU:

- **Single page**: ~2 seconds
- **10-page paper**: ~20 seconds
- **50-page paper**: ~2 minutes
- **100-page paper**: ~3-4 minutes

### Memory Usage

- **Model loading**: ~500MB RAM
- **Per page processing**: ~200-300MB RAM
- **Peak usage**: ~1-2GB RAM

### Disk Space

- **Model weights**: ~200MB (one-time download)
- **Per extracted figure**: ~50-500KB (depends on DPI and complexity)

## Optimization Tips

### 1. Adjust DPI Settings

For faster processing with acceptable quality:
```bash
DETECTION_DPI=100   # Even faster detection
EXTRACTION_DPI=200  # Smaller file sizes
```

For maximum quality:
```bash
DETECTION_DPI=150   # Keep detection DPI moderate
EXTRACTION_DPI=400  # Very high quality output
```

### 2. Use Caching

The system automatically caches detection results. If you reprocess the same PDF, it will be much faster the second time.

### 3. Batch Processing

Process multiple PDFs efficiently:

```python
from extraction_pipeline import ExtractionPipeline

pipeline = ExtractionPipeline()
results = pipeline.batch_process_pdfs(
    pdf_paths=['paper1.pdf', 'paper2.pdf', 'paper3.pdf'],
    output_dir='./output'
)
```

## Troubleshooting

### "Detectron2 not found"

Make sure you've installed Detectron2 from GitHub:
```bash
pip install 'git+https://github.com/facebookresearch/detectron2.git'
```

### "Not running in virtual environment"

Always activate venv first:
```bash
source venv/bin/activate
```

### "Model download failed"

Check your internet connection and try again. The model is downloaded from Facebook's servers.

### Slow Performance

- This is expected on CPU (~2 seconds per page)
- Consider processing PDFs overnight for large batches
- Use lower detection DPI (100-150) for faster processing

### Out of Memory

- Close other applications
- Process PDFs one at a time instead of batch
- Reduce extraction DPI to 200

## Next Steps

- See `DETECTION_GUIDE.md` for detailed usage guide
- See `README.md` for integration with Kindle PDF conversion
- Run `python storage_manager.py ./output` to view statistics

## Support

For issues or questions:
1. Check the troubleshooting section above
2. Review the test output: `python test_ml_detection.py`
3. Check the GitHub issues for Detectron2
