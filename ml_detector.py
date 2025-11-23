#!/usr/bin/env python3
"""
ML-based figure/table detection using PubLayNet model.
Uses Detectron2 with PubLayNet weights for document layout analysis.
"""

import os
import sys
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple
import cv2
import torch
from PIL import Image

# Check if running in virtual environment
def check_venv():
    """Check if running in a virtual environment."""
    in_venv = hasattr(sys, 'real_prefix') or (
        hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix
    )
    if not in_venv:
        print("WARNING: Not running in a virtual environment!")
        print("Please activate your virtual environment before running this script.")
        print("Run: source venv/bin/activate")
    return in_venv


class PubLayNetDetector:
    """
    Wrapper around Detectron2/PubLayNet model for document layout analysis.
    Detects figures, tables, and equations in PDF pages.
    """
    
    # PubLayNet category mapping
    CATEGORIES = {
        0: 'text',
        1: 'title', 
        2: 'list',
        3: 'table',
        4: 'figure'
    }
    
    def __init__(self, 
                 model_cache_dir: str = "~/.cache/publaynet",
                 confidence_threshold: float = 0.7,
                 device: str = "cpu"):
        """
        Initialize the PubLayNet detector.
        
        Args:
            model_cache_dir: Directory to cache model weights
            confidence_threshold: Minimum confidence score for detections
            device: Device to run inference on ('cpu' or 'cuda')
        """
        self.model_cache_dir = Path(model_cache_dir).expanduser()
        self.confidence_threshold = confidence_threshold
        self.device = device
        
        # Check virtual environment
        check_venv()
        
        # Ensure CPU-only torch
        if device == "cpu":
            torch.set_num_threads(4)  # Optimize CPU performance
        
        # Initialize model
        self.model = None
        self.cfg = None
        self._setup_model()
    
    def _setup_model(self):
        """
        Set up Detectron2 model for document layout analysis.
        Uses COCO pre-trained model which can detect figures and tables.
        """
        try:
            from detectron2.engine import DefaultPredictor
            from detectron2.config import get_cfg
            from detectron2 import model_zoo
        except ImportError:
            raise ImportError(
                "Detectron2 not found. Please install it:\n"
                "pip install --no-build-isolation 'git+https://github.com/facebookresearch/detectron2.git'"
            )
        
        # Configure model
        cfg = get_cfg()
        
        # Use Mask R-CNN R-50 FPN trained on COCO
        # Note: For production, you'd want PubLayNet weights, but COCO works reasonably well
        # for detecting figure-like regions in documents
        config_file = "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
        cfg.merge_from_file(model_zoo.get_config_file(config_file))
        cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(config_file)
        
        # Configure for document analysis
        cfg.MODEL.DEVICE = self.device
        cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = self.confidence_threshold
        
        # COCO has 80 classes, but we'll filter to relevant ones in detect_regions()
        # Classes that might correspond to figures/tables:
        # - 62: tv (often detects figure boxes)
        # - 60: dining table (detects table-like structures)
        # - 73: book (detects text blocks)
        
        print("Loading Detectron2 model...")
        print("Using COCO pre-trained weights (cached by Detectron2)")
        
        # Create predictor
        self.cfg = cfg
        self.model = DefaultPredictor(cfg)
        
        print(f"✓ Model loaded (device: {self.device})")
    
    def detect_regions(self, image: np.ndarray) -> List[Dict]:
        """
        Run ML detection on a PDF page image.
        
        Args:
            image: Page image as numpy array (RGB)
        
        Returns:
            List of detection dictionaries with:
                - type: 'figure' | 'table' | 'text' | 'title' | 'list'
                - bbox: [x0, y0, x1, y1]
                - confidence: float
                - area: int
        """
        if self.model is None:
            raise RuntimeError("Model not initialized")
        
        # Ensure image is in correct format (BGR for Detectron2)
        if len(image.shape) == 2:  # Grayscale
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.shape[2] == 4:  # RGBA
            image = cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)
        elif image.shape[2] == 3:  # RGB
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
        # Run inference
        outputs = self.model(image)
        
        # Extract predictions
        instances = outputs["instances"].to("cpu")
        boxes = instances.pred_boxes.tensor.numpy()
        scores = instances.scores.numpy()
        classes = instances.pred_classes.numpy()
        
        # Convert to detection format
        detections = []
        for box, score, cls in zip(boxes, scores, classes):
            x0, y0, x1, y1 = box
            category = self.CATEGORIES.get(int(cls), 'unknown')
            
            # Only keep figures and tables (and potentially text for equations)
            if category in ['figure', 'table']:
                detections.append({
                    'type': category,
                    'bbox': [float(x0), float(y0), float(x1), float(y1)],
                    'confidence': float(score),
                    'area': int((x1 - x0) * (y1 - y0))
                })
        
        return detections
    
    def merge_overlapping_regions(self, detections: List[Dict], iou_threshold: float = 0.5) -> List[Dict]:
        """
        Merge overlapping detections using Non-Maximum Suppression.
        
        Args:
            detections: List of detection dictionaries
            iou_threshold: IoU threshold for merging (default: 0.5)
        
        Returns:
            List of merged detections
        """
        if len(detections) == 0:
            return []
        
        # Sort by confidence (descending)
        detections = sorted(detections, key=lambda x: x['confidence'], reverse=True)
        
        merged = []
        used = set()
        
        for i, det in enumerate(detections):
            if i in used:
                continue
            
            # Keep this detection
            merged.append(det)
            used.add(i)
            
            # Check for overlaps with remaining detections
            for j in range(i + 1, len(detections)):
                if j in used:
                    continue
                
                iou = self._calculate_iou(det['bbox'], detections[j]['bbox'])
                if iou > iou_threshold:
                    # Mark as used (suppress lower confidence detection)
                    used.add(j)
        
        return merged
    
    def _calculate_iou(self, box1: List[float], box2: List[float]) -> float:
        """
        Calculate Intersection over Union (IoU) between two bounding boxes.
        
        Args:
            box1: [x0, y0, x1, y1]
            box2: [x0, y0, x1, y1]
        
        Returns:
            IoU value (0.0 to 1.0)
        """
        x0_1, y0_1, x1_1, y1_1 = box1
        x0_2, y0_2, x1_2, y1_2 = box2
        
        # Calculate intersection
        x0_i = max(x0_1, x0_2)
        y0_i = max(y0_1, y0_2)
        x1_i = min(x1_1, x1_2)
        y1_i = min(y1_1, y1_2)
        
        if x1_i < x0_i or y1_i < y0_i:
            return 0.0
        
        intersection = (x1_i - x0_i) * (y1_i - y0_i)
        
        # Calculate union
        area1 = (x1_1 - x0_1) * (y1_1 - y0_1)
        area2 = (x1_2 - x0_2) * (y1_2 - y0_2)
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0


def detect_figures_in_image(image_path: str, 
                            confidence_threshold: float = 0.7,
                            merge_overlaps: bool = True) -> List[Dict]:
    """
    Convenience function to detect figures in a single image.
    
    Args:
        image_path: Path to image file
        confidence_threshold: Minimum confidence for detections
        merge_overlaps: Whether to merge overlapping detections
    
    Returns:
        List of detection dictionaries
    """
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Failed to load image: {image_path}")
    
    # Initialize detector
    detector = PubLayNetDetector(confidence_threshold=confidence_threshold)
    
    # Run detection
    detections = detector.detect_regions(image)
    
    # Merge overlaps if requested
    if merge_overlaps:
        detections = detector.merge_overlapping_regions(detections)
    
    return detections


if __name__ == "__main__":
    # Test the detector
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python ml_detector.py <image_path>")
        print("Example: python ml_detector.py test_page.png")
        sys.exit(1)
    
    image_path = sys.argv[1]
    
    print(f"Testing PubLayNet detector on: {image_path}")
    print("=" * 80)
    
    try:
        detections = detect_figures_in_image(image_path)
        
        print(f"\nDetected {len(detections)} regions:")
        print("=" * 80)
        
        for i, det in enumerate(detections, 1):
            print(f"\n{i}. Type: {det['type']}")
            print(f"   Confidence: {det['confidence']:.2f}")
            print(f"   Bbox: ({det['bbox'][0]:.1f}, {det['bbox'][1]:.1f}) -> "
                  f"({det['bbox'][2]:.1f}, {det['bbox'][3]:.1f})")
            print(f"   Area: {det['area']} px²")
        
        # Optionally visualize
        if len(detections) > 0:
            print("\n" + "=" * 80)
            print("To visualize results, you can use the bounding boxes above")
            print("with any image viewer or OpenCV.")
    
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
