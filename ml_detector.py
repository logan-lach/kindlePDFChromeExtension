#!/usr/bin/env python3
"""
ML-based figure/table detection using LayoutParser with PubLayNet model.
Uses Detectron2 backend with PubLayNet weights for document layout analysis.
"""

import os
import sys
import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional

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
    Wrapper around LayoutParser with PubLayNet model for document layout analysis.
    Detects figures and tables in PDF pages.
    """

    # PubLayNet category mapping
    CATEGORIES = {0: "Text", 1: "Title", 2: "List", 3: "Table", 4: "Figure"}

    def __init__(self,
                 confidence_threshold: float = 0.7,
                 device: str = "cpu"):
        """
        Initialize the PubLayNet detector using LayoutParser.

        Args:
            confidence_threshold: Minimum confidence score for detections
            device: Device to run inference on ('cpu' or 'cuda')
        """
        self.confidence_threshold = confidence_threshold
        self.device = device

        # Check virtual environment
        check_venv()

        # Initialize model
        self.model = None
        self._setup_model()

    def _setup_model(self):
        """
        Set up LayoutParser model with PubLayNet weights.
        """
        try:
            import layoutparser as lp
        except ImportError:
            raise ImportError(
                "LayoutParser not found. Please install it:\n"
                "pip install layoutparser"
            )

        from pathlib import Path
        import os

        print("Loading PubLayNet model via LayoutParser...")

        # Try local cache first
        cache_dir = Path.home() / ".cache" / "layoutparser"
        local_config = cache_dir / "publaynet_faster_rcnn_R_50_FPN_config.yaml"
        local_model = cache_dir / "publaynet_faster_rcnn_R_50_FPN.pth"

        if local_config.exists() and local_model.exists():
            print(f"Using cached model from {cache_dir}")
            self.model = lp.Detectron2LayoutModel(
                config_path=str(local_config),
                model_path=str(local_model),
                extra_config=[
                    "MODEL.ROI_HEADS.SCORE_THRESH_TEST", self.confidence_threshold,
                    "MODEL.DEVICE", self.device
                ],
                label_map=self.CATEGORIES
            )
            print(f"✓ Model loaded (device: {self.device})")
        else:
            print("(First run will download ~330MB model)")
            try:
                self.model = lp.Detectron2LayoutModel(
                    config_path='lp://PubLayNet/faster_rcnn_R_50_FPN_3x/config',
                    extra_config=[
                        "MODEL.ROI_HEADS.SCORE_THRESH_TEST", self.confidence_threshold,
                        "MODEL.DEVICE", self.device
                    ],
                    label_map=self.CATEGORIES
                )
                print(f"✓ Model loaded (device: {self.device})")
            except Exception as e:
                raise RuntimeError(
                    f"Failed to load model: {e}\n"
                    f"Please ensure model files exist at:\n"
                    f"  Config: {local_config}\n"
                    f"  Weights: {local_model}\n"
                    f"Download with:\n"
                    f"  mkdir -p ~/.cache/layoutparser\n"
                    f"  curl -L 'https://www.dropbox.com/s/dgy9c10wykk4lq4/model_final.pth?dl=1' -o ~/.cache/layoutparser/publaynet_faster_rcnn_R_50_FPN.pth\n"
                    f"  curl -L 'https://www.dropbox.com/s/f3b12qc4hc0yh4m/config.yml?dl=1' -o ~/.cache/layoutparser/publaynet_faster_rcnn_R_50_FPN_config.yaml"
                )

    def detect_regions(self, image: np.ndarray) -> List[Dict]:
        """
        Run ML detection on a PDF page image.

        Args:
            image: Page image as numpy array (RGB)

        Returns:
            List of detection dictionaries with:
                - type: 'figure' | 'table'
                - bbox: [x0, y0, x1, y1]
                - confidence: float
                - area: int
        """
        if self.model is None:
            raise RuntimeError("Model not initialized")

        # Run inference
        layout = self.model.detect(image)

        # Convert to detection format, filtering for Figure and Table only
        detections = []
        for block in layout:
            if block.type in ['Figure', 'Table']:
                detections.append({
                    'type': block.type.lower(),
                    'bbox': [
                        float(block.block.x_1),
                        float(block.block.y_1),
                        float(block.block.x_2),
                        float(block.block.y_2)
                    ],
                    'confidence': float(block.score),
                    'area': int((block.block.x_2 - block.block.x_1) *
                               (block.block.y_2 - block.block.y_1))
                })

        return detections

    def detect_all_regions(self, image: np.ndarray) -> List[Dict]:
        """
        Run ML detection and return ALL detected regions (not just figures/tables).
        Useful for debugging or comprehensive layout analysis.

        Args:
            image: Page image as numpy array (RGB)

        Returns:
            List of all detection dictionaries
        """
        if self.model is None:
            raise RuntimeError("Model not initialized")

        layout = self.model.detect(image)

        detections = []
        for block in layout:
            detections.append({
                'type': block.type.lower(),
                'bbox': [
                    float(block.block.x_1),
                    float(block.block.y_1),
                    float(block.block.x_2),
                    float(block.block.y_2)
                ],
                'confidence': float(block.score),
                'area': int((block.block.x_2 - block.block.x_1) *
                           (block.block.y_2 - block.block.y_1))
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
    Maintains backward compatibility with extraction_pipeline.py.

    Args:
        image_path: Path to image file
        confidence_threshold: Minimum confidence for detections
        merge_overlaps: Whether to merge overlapping detections

    Returns:
        List of detection dictionaries
    """
    import cv2

    # Load image
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Failed to load image: {image_path}")

    # Convert BGR to RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Initialize detector
    detector = PubLayNetDetector(confidence_threshold=confidence_threshold)

    # Run detection
    detections = detector.detect_regions(image)

    # Merge overlaps if requested
    if merge_overlaps:
        detections = detector.merge_overlapping_regions(detections)

    return detections


def analyze_pdf(pdf_path: str,
                output_json: Optional[str] = None,
                detection_dpi: int = 150,
                confidence_threshold: float = 0.7) -> Dict:
    """
    Analyze all pages in a PDF and detect figures/tables.

    Args:
        pdf_path: Path to PDF file
        output_json: Path to save JSON results (optional)
        detection_dpi: DPI for rendering pages (higher = more accurate, slower)
        confidence_threshold: Minimum confidence for detections

    Returns:
        Dict with page-by-page detection results
    """
    import fitz  # PyMuPDF

    doc = fitz.open(pdf_path)
    detector = PubLayNetDetector(confidence_threshold=confidence_threshold)

    results = {
        'pdf_path': str(Path(pdf_path).absolute()),
        'total_pages': len(doc),
        'detection_dpi': detection_dpi,
        'confidence_threshold': confidence_threshold,
        'pages': []
    }

    print(f"\nAnalyzing {len(doc)} pages at {detection_dpi} DPI...")

    for page_num in range(len(doc)):
        page = doc[page_num]
        print(f"  Processing page {page_num + 1}/{len(doc)}...", end=" ")

        # Render page as image
        zoom = detection_dpi / 72.0
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat)

        # Convert to numpy array
        img_array = np.frombuffer(pix.samples, dtype=np.uint8)
        img_array = img_array.reshape(pix.height, pix.width, pix.n)

        # Handle different color formats
        if pix.n == 4:  # RGBA
            img_array = img_array[:, :, :3]  # Drop alpha channel
        elif pix.n == 1:  # Grayscale
            img_array = np.stack([img_array[:, :, 0]] * 3, axis=2)

        # Detect regions
        detections = detector.detect_regions(img_array)
        detections = detector.merge_overlapping_regions(detections)

        # Scale bounding boxes back to PDF coordinates
        scale = 72.0 / detection_dpi
        for det in detections:
            det['bbox'] = [coord * scale for coord in det['bbox']]

        results['pages'].append({
            'page_number': page_num + 1,
            'width': float(page.rect.width),
            'height': float(page.rect.height),
            'detections': detections
        })

        num_figs = len([d for d in detections if d['type'] == 'figure'])
        num_tables = len([d for d in detections if d['type'] == 'table'])
        print(f"found {num_figs} figures, {num_tables} tables")

    doc.close()

    # Save to JSON if path provided
    if output_json:
        with open(output_json, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {output_json}")

    return results


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python ml_detector.py <pdf_path> [output.json]")
        print("Example: python ml_detector.py document.pdf")
        print("         python ml_detector.py document.pdf results.json")
        sys.exit(1)

    pdf_path = sys.argv[1]

    # Determine output path
    if len(sys.argv) > 2:
        output_json = sys.argv[2]
    else:
        # Default: same name as PDF with _detections.json suffix
        output_json = str(Path(pdf_path).with_suffix('')) + '_detections.json'

    print(f"Analyzing: {pdf_path}")
    print("=" * 60)

    try:
        results = analyze_pdf(pdf_path, output_json)

        # Print summary
        total_figures = sum(
            len([d for d in p['detections'] if d['type'] == 'figure'])
            for p in results['pages']
        )
        total_tables = sum(
            len([d for d in p['detections'] if d['type'] == 'table'])
            for p in results['pages']
        )

        print("\n" + "=" * 60)
        print(f"Summary:")
        print(f"  Pages analyzed: {results['total_pages']}")
        print(f"  Total figures:  {total_figures}")
        print(f"  Total tables:   {total_tables}")
        print(f"  Output file:    {output_json}")

    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
