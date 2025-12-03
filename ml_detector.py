#!/usr/bin/env python3
"""
ML-based figure/table detection using LayoutParser with PubLayNet and MFD models.
Uses Detectron2 backend for document layout analysis.

Supports:
- PubLayNet: figures, tables
- MFD (Math Formula Detection): equations
- Dual-model mode: combines both with overlap filtering
"""

import os
import sys
import json
import argparse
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

    def detect_regions(self, image: np.ndarray, non_text_only: bool = False) -> List[Dict]:
        """
        Run ML detection on a PDF page image.

        Args:
            image: Page image as numpy array (RGB)
            non_text_only: If True, return all non-text regions (title, list, table, figure).
                          If False (default), return only figures and tables.

        Returns:
            List of detection dictionaries with:
                - type: 'figure' | 'table' | 'title' | 'list'
                - bbox: [x0, y0, x1, y1]
                - confidence: float
                - area: int
        """
        if self.model is None:
            raise RuntimeError("Model not initialized")

        # Run inference
        layout = self.model.detect(image)

        # Determine which types to include
        if non_text_only:
            include_types = ['Figure', 'Table', 'Title', 'List']
        else:
            include_types = ['Figure', 'Table']

        # Convert to detection format
        detections = []
        for block in layout:
            if block.type in include_types:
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
        return calculate_iou(box1, box2)


def calculate_iou(box1: List[float], box2: List[float]) -> float:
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


class MFDDetector:
    """
    Wrapper around LayoutParser with MFD (Math Formula Detection) model.
    Detects equations/formulas in PDF pages.
    """

    # MFD category mapping
    CATEGORIES = {1: "Equation"}

    def __init__(self,
                 confidence_threshold: float = 0.5,
                 device: str = "cpu"):
        """
        Initialize the MFD detector using LayoutParser.

        Args:
            confidence_threshold: Minimum confidence score for detections
            device: Device to run inference on ('cpu' or 'cuda')
        """
        self.confidence_threshold = confidence_threshold
        self.device = device
        self.model = None
        self._setup_model()

    def _setup_model(self):
        """
        Set up LayoutParser model with MFD weights.
        """
        try:
            import layoutparser as lp
        except ImportError:
            raise ImportError(
                "LayoutParser not found. Please install it:\n"
                "pip install layoutparser"
            )

        print("Loading MFD (Math Formula Detection) model via LayoutParser...")

        # Try local cache first
        cache_dir = Path.home() / ".cache" / "layoutparser"
        local_config = cache_dir / "mfd_faster_rcnn_R_50_FPN_config.yaml"
        local_model = cache_dir / "mfd_faster_rcnn_R_50_FPN.pth"

        if local_config.exists() and local_model.exists():
            print(f"Using cached MFD model from {cache_dir}")
            self.model = lp.Detectron2LayoutModel(
                config_path=str(local_config),
                model_path=str(local_model),
                extra_config=[
                    "MODEL.ROI_HEADS.SCORE_THRESH_TEST", self.confidence_threshold,
                    "MODEL.DEVICE", self.device
                ],
                label_map=self.CATEGORIES
            )
            print(f"✓ MFD model loaded (device: {self.device})")
        else:
            print("(First run will download ~200MB model)")
            try:
                self.model = lp.Detectron2LayoutModel(
                    config_path='lp://MFD/faster_rcnn_R_50_FPN_3x/config',
                    extra_config=[
                        "MODEL.ROI_HEADS.SCORE_THRESH_TEST", self.confidence_threshold,
                        "MODEL.DEVICE", self.device
                    ],
                    label_map=self.CATEGORIES
                )
                print(f"✓ MFD model loaded (device: {self.device})")
            except Exception as e:
                raise RuntimeError(
                    f"Failed to load MFD model: {e}\n"
                    f"Please ensure model files exist at:\n"
                    f"  Config: {local_config}\n"
                    f"  Weights: {local_model}\n"
                    f"Download with:\n"
                    f"  mkdir -p ~/.cache/layoutparser\n"
                    f"  curl -L 'https://www.dropbox.com/s/7xel0i3iqpm2p8y/model_final.pth?dl=1' -o ~/.cache/layoutparser/mfd_faster_rcnn_R_50_FPN.pth\n"
                    f"  curl -L 'https://www.dropbox.com/s/ld9izb95f19369w/config.yaml?dl=1' -o ~/.cache/layoutparser/mfd_faster_rcnn_R_50_FPN_config.yaml"
                )

    def detect_regions(self, image: np.ndarray) -> List[Dict]:
        """
        Run ML detection on a PDF page image.

        Args:
            image: Page image as numpy array (RGB)

        Returns:
            List of detection dictionaries with:
                - type: 'equation'
                - bbox: [x0, y0, x1, y1]
                - confidence: float
                - area: int
        """
        if self.model is None:
            raise RuntimeError("Model not initialized")

        # Run inference
        layout = self.model.detect(image)

        # Convert to detection format
        detections = []
        for block in layout:
            detections.append({
                'type': 'equation',
                'bbox': [
                    float(block.block.x_1),
                    float(block.block.y_1),
                    float(block.block.x_2),
                    float(block.block.y_2)
                ],
                'confidence': float(block.score),
                'area': int((block.block.x_2 - block.block.x_1) *
                           (block.block.y_2 - block.block.y_1)),
                'source': 'mfd'
            })

        return detections


def filter_overlapping_detections(publaynet_dets: List[Dict],
                                   mfd_dets: List[Dict],
                                   iou_threshold: float = 0.3) -> List[Dict]:
    """
    Remove PubLayNet detections that overlap with MFD equations.

    Args:
        publaynet_dets: Detections from PubLayNet (figures/tables)
        mfd_dets: Detections from MFD (equations)
        iou_threshold: IoU threshold for considering overlap (default: 0.3)

    Returns:
        Filtered PubLayNet detections (overlapping equations removed)
    """
    filtered = []
    for det in publaynet_dets:
        is_equation = False
        for eq in mfd_dets:
            iou = calculate_iou(det['bbox'], eq['bbox'])
            if iou > iou_threshold:
                is_equation = True
                print(f"    Filtered {det['type']} (IoU={iou:.2f} with equation)")
                break
        if not is_equation:
            filtered.append(det)
    return filtered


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


def analyze_pdf_dual_model(pdf_path: str,
                           output_json: Optional[str] = None,
                           detection_dpi: int = 150,
                           confidence_threshold: float = 0.7,
                           mfd_confidence_threshold: float = 0.5,
                           iou_threshold: float = 0.3,
                           non_text_only: bool = False) -> Dict:
    """
    Analyze PDF with both PubLayNet and MFD models.

    Filters out equations from PubLayNet results (where they're often
    misclassified as tables) and adds proper equation detections from MFD.

    Args:
        pdf_path: Path to PDF file
        output_json: Path to save JSON results (optional)
        detection_dpi: DPI for rendering pages (higher = more accurate, slower)
        confidence_threshold: Minimum confidence for PubLayNet detections
        mfd_confidence_threshold: Minimum confidence for MFD detections
        iou_threshold: IoU threshold for filtering overlapping detections
        non_text_only: If True, detect all non-text regions (title, list, table, figure)

    Returns:
        Dict with page-by-page detection results from both models
    """
    import fitz  # PyMuPDF

    doc = fitz.open(pdf_path)

    # Initialize both detectors
    print("Initializing dual-model detection...")
    publaynet = PubLayNetDetector(confidence_threshold=confidence_threshold)
    mfd = MFDDetector(confidence_threshold=mfd_confidence_threshold)

    results = {
        'pdf_path': str(Path(pdf_path).absolute()),
        'total_pages': len(doc),
        'detection_dpi': detection_dpi,
        'confidence_threshold': confidence_threshold,
        'mfd_confidence_threshold': mfd_confidence_threshold,
        'iou_threshold': iou_threshold,
        'non_text_only': non_text_only,
        'models': ['PubLayNet', 'MFD'],
        'pages': []
    }

    mode_str = "non-text" if non_text_only else "figures/tables"
    print(f"\nAnalyzing {len(doc)} pages at {detection_dpi} DPI (dual-model, {mode_str})...")

    for page_num in range(len(doc)):
        page = doc[page_num]
        print(f"  Processing page {page_num + 1}/{len(doc)}...")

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

        # Run both models
        pub_dets = publaynet.detect_regions(img_array, non_text_only=non_text_only)
        pub_dets = publaynet.merge_overlapping_regions(pub_dets)

        # Add source tag to PubLayNet detections
        for det in pub_dets:
            det['source'] = 'publaynet'

        mfd_dets = mfd.detect_regions(img_array)

        # Filter overlapping detections (remove equations from PubLayNet results)
        original_count = len(pub_dets)
        pub_filtered = filter_overlapping_detections(pub_dets, mfd_dets, iou_threshold)
        filtered_count = original_count - len(pub_filtered)

        # Scale bboxes back to PDF coordinates
        scale = 72.0 / detection_dpi
        for det in pub_filtered + mfd_dets:
            det['bbox'] = [c * scale for c in det['bbox']]

        # Combine results
        all_detections = pub_filtered + mfd_dets

        # Calculate stats
        num_figures = len([d for d in all_detections if d['type'] == 'figure'])
        num_tables = len([d for d in all_detections if d['type'] == 'table'])
        num_equations = len([d for d in all_detections if d['type'] == 'equation'])
        num_titles = len([d for d in all_detections if d['type'] == 'title'])
        num_lists = len([d for d in all_detections if d['type'] == 'list'])

        stats = {
            'figures': num_figures,
            'tables': num_tables,
            'equations': num_equations,
            'filtered_as_equations': filtered_count
        }
        if non_text_only:
            stats['titles'] = num_titles
            stats['lists'] = num_lists

        results['pages'].append({
            'page_number': page_num + 1,
            'width': float(page.rect.width),
            'height': float(page.rect.height),
            'detections': all_detections,
            'stats': stats
        })

        if non_text_only:
            print(f"    Found: {num_figures} fig, {num_tables} tbl, {num_equations} eq, {num_titles} title, {num_lists} list", end="")
        else:
            print(f"    Found: {num_figures} figures, {num_tables} tables, {num_equations} equations", end="")
        if filtered_count > 0:
            print(f" (filtered {filtered_count})")
        else:
            print()

    doc.close()

    # Save to JSON if path provided
    if output_json:
        with open(output_json, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {output_json}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="ML-based figure/table/equation detection in PDFs using LayoutParser"
    )
    parser.add_argument('pdf_path', help='Path to PDF file')
    parser.add_argument('output_json', nargs='?', help='Path to save JSON results (optional)')
    parser.add_argument('--dual-model', action='store_true',
                        help='Use both PubLayNet and MFD models with overlap filtering')
    parser.add_argument('--iou-threshold', type=float, default=0.3,
                        help='IoU threshold for filtering overlapping detections (default: 0.3)')
    parser.add_argument('--dpi', type=int, default=150,
                        help='DPI for rendering pages (default: 150)')
    parser.add_argument('--confidence', type=float, default=0.7,
                        help='Confidence threshold for PubLayNet (default: 0.7)')
    parser.add_argument('--mfd-confidence', type=float, default=0.5,
                        help='Confidence threshold for MFD (default: 0.5)')
    parser.add_argument('--non-text', action='store_true',
                        help='Detect all non-text regions (titles, lists, tables, figures) instead of just figures/tables')

    args = parser.parse_args()

    pdf_path = args.pdf_path

    # Determine output path
    if args.output_json:
        output_json = args.output_json
    else:
        # Default: same name as PDF with _detections.json suffix
        suffix = '_dual_detections.json' if args.dual_model else '_detections.json'
        output_json = str(Path(pdf_path).with_suffix('')) + suffix

    print(f"Analyzing: {pdf_path}")
    if args.dual_model:
        mode_detail = "non-text" if args.non_text else "figures/tables"
        print(f"Mode: Dual-model (PubLayNet + MFD, {mode_detail})")
        print(f"IoU threshold: {args.iou_threshold}")
    else:
        print(f"Mode: Single-model (PubLayNet)")
    print("=" * 60)

    try:
        if args.dual_model:
            results = analyze_pdf_dual_model(
                pdf_path,
                output_json,
                detection_dpi=args.dpi,
                confidence_threshold=args.confidence,
                mfd_confidence_threshold=args.mfd_confidence,
                iou_threshold=args.iou_threshold,
                non_text_only=args.non_text
            )
        else:
            results = analyze_pdf(
                pdf_path,
                output_json,
                detection_dpi=args.dpi,
                confidence_threshold=args.confidence
            )

        # Print summary
        total_figures = sum(
            len([d for d in p['detections'] if d['type'] == 'figure'])
            for p in results['pages']
        )
        total_tables = sum(
            len([d for d in p['detections'] if d['type'] == 'table'])
            for p in results['pages']
        )
        total_equations = sum(
            len([d for d in p['detections'] if d['type'] == 'equation'])
            for p in results['pages']
        )
        total_titles = sum(
            len([d for d in p['detections'] if d['type'] == 'title'])
            for p in results['pages']
        )
        total_lists = sum(
            len([d for d in p['detections'] if d['type'] == 'list'])
            for p in results['pages']
        )

        print("\n" + "=" * 60)
        print(f"Summary:")
        print(f"  Pages analyzed: {results['total_pages']}")
        print(f"  Total figures:  {total_figures}")
        print(f"  Total tables:   {total_tables}")
        if args.dual_model:
            print(f"  Total equations: {total_equations}")
            if args.non_text:
                print(f"  Total titles:   {total_titles}")
                print(f"  Total lists:    {total_lists}")
            total_filtered = sum(
                p.get('stats', {}).get('filtered_as_equations', 0)
                for p in results['pages']
            )
            print(f"  Filtered as equations: {total_filtered}")
        print(f"  Output file:    {output_json}")

    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
