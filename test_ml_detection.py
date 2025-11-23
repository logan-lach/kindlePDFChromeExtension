#!/usr/bin/env python3
"""
Test script for ML-based figure detection.
Tests model loading, detection, and extraction pipeline.
"""

import sys
import os
from pathlib import Path

def test_imports():
    """Test that all required modules can be imported."""
    print("Testing imports...")
    try:
        import torch
        print(f"  ✓ PyTorch {torch.__version__}")
        
        import torchvision
        print(f"  ✓ TorchVision {torchvision.__version__}")
        
        import cv2
        print(f"  ✓ OpenCV {cv2.__version__}")
        
        import imagehash
        print(f"  ✓ ImageHash")
        
        import fitz
        print(f"  ✓ PyMuPDF {fitz.version[0]}")
        
        try:
            import detectron2
            print(f"  ✓ Detectron2 {detectron2.__version__}")
        except ImportError:
            print("  ✗ Detectron2 not found!")
            print("    Install with: pip install 'git+https://github.com/facebookresearch/detectron2.git'")
            return False
        
        return True
    except ImportError as e:
        print(f"  ✗ Import error: {e}")
        return False


def test_model_loading():
    """Test that PubLayNet model can be loaded."""
    print("\nTesting model loading...")
    try:
        from ml_detector import PubLayNetDetector
        
        detector = PubLayNetDetector(confidence_threshold=0.7)
        print("  ✓ Model loaded successfully")
        print(f"  ✓ Device: {detector.device}")
        print(f"  ✓ Confidence threshold: {detector.confidence_threshold}")
        return True
    except Exception as e:
        print(f"  ✗ Model loading failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_detection(test_pdf=None):
    """Test detection on a sample PDF."""
    if test_pdf is None:
        # Look for test PDFs
        test_dirs = ["testPDFs", "test_pdfs", "."]
        for test_dir in test_dirs:
            test_dir_path = Path(test_dir)
            if test_dir_path.exists():
                pdfs = list(test_dir_path.glob("*.pdf"))
                if pdfs:
                    test_pdf = str(pdfs[0])
                    break
    
    if test_pdf is None:
        print("\nSkipping detection test (no test PDF found)")
        print("  To test detection, run: python test_ml_detection.py <pdf_path>")
        return True
    
    print(f"\nTesting detection on: {test_pdf}")
    try:
        from extraction_pipeline import extract_graphics_from_pdf
        
        result = extract_graphics_from_pdf(
            pdf_path=test_pdf,
            output_dir=None,  # Don't save files
            detection_dpi=150,
            extraction_dpi=300,
            confidence_threshold=0.7
        )
        
        print(f"  ✓ Processed {result['total_pages']} pages")
        print(f"  ✓ Detected {len(result['graphics'])} graphics")
        
        # Show breakdown by type
        type_counts = {}
        for graphic in result['graphics']:
            gtype = graphic['type']
            type_counts[gtype] = type_counts.get(gtype, 0) + 1
        
        if type_counts:
            print("  ✓ Breakdown:")
            for gtype, count in type_counts.items():
                print(f"      - {gtype}: {count}")
        
        return True
    except Exception as e:
        print(f"  ✗ Detection failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    print("=" * 80)
    print("ML Detection Test Suite")
    print("=" * 80)
    
    # Check virtual environment
    in_venv = hasattr(sys, 'real_prefix') or (
        hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix
    )
    
    if not in_venv:
        print("\n⚠️  WARNING: Not running in a virtual environment!")
        print("   Please activate your virtual environment:")
        print("   source venv/bin/activate\n")
    else:
        print("\n✓ Running in virtual environment\n")
    
    # Run tests
    tests = [
        ("Imports", test_imports),
        ("Model Loading", test_model_loading),
    ]
    
    # Add detection test if PDF provided
    test_pdf = sys.argv[1] if len(sys.argv) > 1 else None
    if test_pdf:
        tests.append(("Detection", lambda: test_detection(test_pdf)))
    else:
        tests.append(("Detection", lambda: test_detection(None)))
    
    results = []
    for test_name, test_func in tests:
        try:
            success = test_func()
            results.append((test_name, success))
        except Exception as e:
            print(f"\n✗ {test_name} test crashed: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 80)
    print("Test Summary")
    print("=" * 80)
    
    passed = sum(1 for _, success in results if success)
    total = len(results)
    
    for test_name, success in results:
        status = "✓ PASS" if success else "✗ FAIL"
        print(f"{status}: {test_name}")
    
    print(f"\nPassed: {passed}/{total}")
    
    if passed == total:
        print("\n🎉 All tests passed!")
        return 0
    else:
        print("\n❌ Some tests failed. Please check the output above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
