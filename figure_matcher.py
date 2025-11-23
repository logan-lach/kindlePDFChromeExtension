#!/usr/bin/env python3
"""
Figure matching and document assembly module.
Matches extracted figures to markers in formatted text and generates final Kindle PDF.
Includes fallback detection methods for when ML detection fails.
"""

import re
import io
import fitz  # PyMuPDF
from typing import Dict, List, Tuple, Optional
from difflib import SequenceMatcher
from reportlab.lib.pagesizes import inch
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, KeepTogether
from PIL import Image as PILImage


def match_figures_to_markers(formatted_text: str, figures: List[Dict]) -> Dict[str, Dict]:
    """
    Match figure markers in formatted text to actual figure data.
    
    Args:
        formatted_text: Text with [FIGURE_N] markers
        figures: List of figure metadata dicts
    
    Returns:
        Dictionary mapping markers to figure data
    """
    # Extract all markers from text
    marker_pattern = r'\[FIGURE_(\d+)\]'
    markers_in_text = re.findall(marker_pattern, formatted_text)
    
    matched = {}
    
    for marker_num in markers_in_text:
        marker = f"[FIGURE_{marker_num}]"
        
        # Try to match by number first
        fig_index = int(marker_num) - 1
        
        if 0 <= fig_index < len(figures):
            matched[marker] = figures[fig_index]
        else:
            # If index out of range, try fuzzy matching by caption
            matched[marker] = find_best_figure_match(marker, figures)
    
    return matched


def find_best_figure_match(marker: str, figures: List[Dict]) -> Dict:
    """
    Find the best matching figure for a marker using caption similarity.
    
    Args:
        marker: Figure marker string
        figures: List of figure metadata dicts
    
    Returns:
        Best matching figure dict (or empty dict if no match)
    """
    if not figures:
        return {}
    
    # Extract number from marker
    match = re.search(r'\[FIGURE_(\d+)\]', marker)
    if not match:
        return figures[0] if figures else {}
    
    marker_num = int(match.group(1))
    
    # Try to find figure with matching ID
    for fig in figures:
        if fig.get('id') == f"FIGURE_{marker_num}":
            return fig
    
    # Fallback: return figure at index if available
    if marker_num - 1 < len(figures):
        return figures[marker_num - 1]
    
    return {}


def assemble_final_document(formatted_text: str, matched_figures: Dict[str, Dict]) -> List[Tuple[str, any]]:
    """
    Assemble the final document by replacing markers with figure elements.
    
    Args:
        formatted_text: Text with figure markers
        matched_figures: Dictionary mapping markers to figure data
    
    Returns:
        List of tuples: ('text', text_content) or ('image', image_data)
    """
    elements = []
    
    # Split text by figure markers
    parts = re.split(r'(\[FIGURE_\d+\])', formatted_text)
    
    for part in parts:
        part = part.strip()
        if not part:
            continue
        
        # Check if this is a figure marker
        if re.match(r'\[FIGURE_\d+\]', part):
            # This is a figure marker
            if part in matched_figures:
                fig = matched_figures[part]
                if fig.get('image_bytes'):
                    elements.append(('image', {
                        'bytes': fig['image_bytes'],
                        'caption': fig.get('caption', ''),
                        'type': 'figure'
                    }))
                else:
                    # No image available, add placeholder text
                    elements.append(('text', f"\n[{fig.get('caption', 'Figure')}]\n"))
            else:
                # Marker not matched, keep as text
                elements.append(('text', f"\n{part}\n"))
        else:
            # Regular text
            elements.append(('text', part))
    
    return elements


def generate_kindle_pdf_with_figures(
    formatted_text: str,
    matched_figures: Dict[str, Dict],
    output_path: str,
    metadata: Dict = None
):
    """
    Generate Kindle-optimized PDF with text and figures.
    
    Args:
        formatted_text: Formatted text with figure markers
        matched_figures: Dictionary mapping markers to figure data
        output_path: Path to save output PDF
        metadata: Optional metadata (title, author, subject)
    """
    # Assemble document elements
    elements = assemble_final_document(formatted_text, matched_figures)
    
    # Generate PDF using the same function from pdf_to_text.py
    from pdf_to_text import generate_kindle_pdf
    
    generate_kindle_pdf(elements, output_path, metadata)


def process_image_for_kindle(img_bytes: bytes, max_width_px: int = 1200) -> bytes:
    """
    Process image for Kindle display.
    
    Args:
        img_bytes: Image data
        max_width_px: Maximum width in pixels
    
    Returns:
        Processed image bytes
    """
    try:
        img = PILImage.open(io.BytesIO(img_bytes))
        
        # Preserve aspect ratio while fitting to width
        if img.width > max_width_px:
            aspect = img.height / img.width
            new_height = int(max_width_px * aspect)
            # Use LANCZOS for high-quality downsampling
            img = img.resize((max_width_px, new_height), PILImage.LANCZOS)
        
        # Save with high quality
        output = io.BytesIO()
        if img.mode == 'RGBA':
            # Convert RGBA to RGB for JPEG
            rgb_img = PILImage.new('RGB', img.size, (255, 255, 255))
            rgb_img.paste(img, mask=img.split()[3] if len(img.split()) == 4 else None)
            rgb_img.save(output, format='JPEG', quality=85, optimize=True)
        elif img.mode in ['RGB', 'L']:
            img.save(output, format='JPEG', quality=85, optimize=True)
        else:
            # Convert to RGB for other modes
            img.convert('RGB').save(output, format='JPEG', quality=85, optimize=True)
        
        return output.getvalue()
    except Exception as e:
        print(f"Warning: Failed to process image: {e}")
        return img_bytes


# ============================================================================
# Fallback Detection Methods
# ============================================================================

def detect_by_caption(page: fitz.Page, 
                     caption_patterns: Optional[List[str]] = None) -> List[Dict]:
    """
    Detect figures/tables by searching for caption text patterns.
    
    Args:
        page: PyMuPDF page object
        caption_patterns: Custom regex patterns (uses defaults if None)
    
    Returns:
        List of detection dictionaries
    """
    if caption_patterns is None:
        caption_patterns = [
            r'(Figure|Fig\.)\s+(\d+)[:\.]',
            r'(Table|Tbl\.)\s+(\d+)[:\.]',
            r'(Equation|Eq\.)\s+(\d+)[:\.]'
        ]
    
    detections = []
    text_dict = page.get_text("dict")
    page_height = page.rect.height
    page_width = page.rect.width
    
    # Search for caption text
    for block in text_dict.get("blocks", []):
        if block.get("type") != 0:  # Skip non-text blocks
            continue
        
        for line in block.get("lines", []):
            line_text = ""
            line_bbox = line.get("bbox", [0, 0, 0, 0])
            
            # Concatenate span text
            for span in line.get("spans", []):
                line_text += span.get("text", "")
            
            # Check if line matches caption pattern
            for pattern in caption_patterns:
                match = re.search(pattern, line_text, re.IGNORECASE)
                if match:
                    # Found a caption, search for figure above or below
                    caption_type = match.group(1).lower()
                    if 'fig' in caption_type:
                        fig_type = 'figure'
                    elif 'table' in caption_type or 'tbl' in caption_type:
                        fig_type = 'table'
                    else:
                        fig_type = 'equation'
                    
                    # Search for non-text region near caption
                    search_bbox = _find_figure_near_caption(page, line_bbox, page_height)
                    
                    if search_bbox:
                        detections.append({
                            'type': fig_type,
                            'bbox': search_bbox,
                            'confidence': 0.6,  # Lower confidence for fallback method
                            'area': int((search_bbox[2] - search_bbox[0]) * (search_bbox[3] - search_bbox[1])),
                            'caption': line_text.strip(),
                            'method': 'caption'
                        })
    
    return detections


def _find_figure_near_caption(page: fitz.Page, 
                              caption_bbox: List[float],
                              page_height: float,
                              search_distance: float = 200) -> Optional[List[float]]:
    """
    Find figure region near a caption by looking for low-text-density areas.
    
    Args:
        page: PyMuPDF page object
        caption_bbox: Bounding box of caption text [x0, y0, x1, y1]
        page_height: Height of page
        search_distance: Distance to search above caption
    
    Returns:
        Bounding box of figure if found, None otherwise
    """
    x0, y0, x1, y1 = caption_bbox
    
    # Search above caption (most common)
    search_rect = fitz.Rect(
        max(0, x0 - 50),
        max(0, y1 - search_distance),
        min(page.rect.width, x1 + 50),
        y0
    )
    
    # Get all blocks in search area
    text_blocks = page.get_text("blocks", clip=search_rect)
    
    # Find largest gap (likely the figure)
    if len(text_blocks) >= 2:
        # Sort by y position
        text_blocks = sorted(text_blocks, key=lambda b: b[1])
        
        # Find largest vertical gap
        max_gap = 0
        gap_start = None
        gap_end = None
        
        for i in range(len(text_blocks) - 1):
            gap = text_blocks[i+1][1] - text_blocks[i][3]  # y0 of next - y1 of current
            if gap > max_gap and gap > 30:  # Minimum gap threshold
                max_gap = gap
                gap_start = text_blocks[i][3]
                gap_end = text_blocks[i+1][1]
        
        if gap_start and gap_end:
            return [search_rect.x0, gap_start, search_rect.x1, gap_end]
    
    return None


def detect_by_whitespace(page: fitz.Page, 
                        min_area: int = 10000) -> List[Dict]:
    """
    Detect potential figures by finding large whitespace regions.
    
    Args:
        page: PyMuPDF page object
        min_area: Minimum area in pixels² for a region to be considered
    
    Returns:
        List of detection dictionaries
    """
    detections = []
    
    # Get all text blocks
    text_blocks = page.get_text("blocks")
    page_rect = page.rect
    
    # Sort blocks by y position
    text_blocks = sorted(text_blocks, key=lambda b: b[1])
    
    # Find vertical gaps between text blocks
    for i in range(len(text_blocks) - 1):
        current_block = text_blocks[i]
        next_block = text_blocks[i + 1]
        
        # Calculate gap
        gap_top = current_block[3]  # y1 of current block
        gap_bottom = next_block[1]  # y0 of next block
        gap_height = gap_bottom - gap_top
        
        # Check if gap is significant
        if gap_height > 50:  # Minimum height threshold
            # Use page width for gap width
            gap_left = max(current_block[0], next_block[0]) - 20
            gap_right = min(current_block[2], next_block[2]) + 20
            gap_width = gap_right - gap_left
            
            area = gap_width * gap_height
            
            if area >= min_area:
                detections.append({
                    'type': 'figure',  # Default to figure
                    'bbox': [gap_left, gap_top, gap_right, gap_bottom],
                    'confidence': 0.5,  # Lower confidence for whitespace detection
                    'area': int(area),
                    'method': 'whitespace'
                })
    
    return detections


def combine_detection_methods(ml_results: List[Dict],
                              caption_results: List[Dict],
                              whitespace_results: List[Dict],
                              iou_threshold: float = 0.5) -> List[Dict]:
    """
    Combine results from multiple detection methods, removing duplicates.
    
    Args:
        ml_results: Detections from ML model (highest priority)
        caption_results: Detections from caption search
        whitespace_results: Detections from whitespace analysis
        iou_threshold: IoU threshold for considering detections as duplicates
    
    Returns:
        Combined list of detections
    """
    # Start with ML results (highest confidence)
    combined = list(ml_results)
    
    # Add caption results that don't overlap with ML results
    for caption_det in caption_results:
        if not _overlaps_with_any(caption_det, combined, iou_threshold):
            combined.append(caption_det)
    
    # Add whitespace results that don't overlap with existing results
    for ws_det in whitespace_results:
        if not _overlaps_with_any(ws_det, combined, iou_threshold):
            combined.append(ws_det)
    
    # Sort by page position (top to bottom)
    combined = sorted(combined, key=lambda d: d['bbox'][1])
    
    return combined


def _overlaps_with_any(detection: Dict, 
                      detection_list: List[Dict],
                      iou_threshold: float) -> bool:
    """
    Check if a detection overlaps with any detection in a list.
    
    Args:
        detection: Detection to check
        detection_list: List of existing detections
        iou_threshold: IoU threshold for overlap
    
    Returns:
        True if overlaps with any detection
    """
    from ml_detector import PubLayNetDetector
    
    detector = PubLayNetDetector()
    
    for existing in detection_list:
        iou = detector._calculate_iou(detection['bbox'], existing['bbox'])
        if iou > iou_threshold:
            return True
    
    return False


def allow_manual_override(detections: List[Dict],
                         user_adjustments: List[Dict]) -> List[Dict]:
    """
    Apply manual user adjustments to detections.
    
    Args:
        detections: Original detections
        user_adjustments: List of adjustments with format:
            - {'action': 'add', 'detection': {...}}
            - {'action': 'remove', 'id': '...'}
            - {'action': 'modify', 'id': '...', 'changes': {...}}
    
    Returns:
        Adjusted detections list
    """
    result = list(detections)
    
    for adjustment in user_adjustments:
        action = adjustment.get('action')
        
        if action == 'add':
            # Add new detection
            result.append(adjustment['detection'])
        
        elif action == 'remove':
            # Remove detection by ID
            det_id = adjustment.get('id')
            result = [d for d in result if d.get('id') != det_id]
        
        elif action == 'modify':
            # Modify existing detection
            det_id = adjustment.get('id')
            changes = adjustment.get('changes', {})
            
            for i, det in enumerate(result):
                if det.get('id') == det_id:
                    result[i].update(changes)
                    break
    
    return result


if __name__ == "__main__":
    # Test the module
    import sys
    
    # Sample test
    sample_text = """
    This is some text before the figure.
    
    [FIGURE_1]
    
    This is text after the first figure.
    
    [FIGURE_2]
    
    This is the conclusion.
    """
    
    sample_figures = [
        {
            'id': 'FIGURE_1',
            'caption': 'Figure 1: Sample figure',
            'image_bytes': None
        },
        {
            'id': 'FIGURE_2',
            'caption': 'Figure 2: Another figure',
            'image_bytes': None
        }
    ]
    
    print("Testing figure matcher...")
    print(f"\n{'='*80}")
    print("SAMPLE TEXT:")
    print(f"{'='*80}")
    print(sample_text)
    
    matched = match_figures_to_markers(sample_text, sample_figures)
    
    print(f"\n{'='*80}")
    print("MATCHED FIGURES:")
    print(f"{'='*80}")
    for marker, fig in matched.items():
        print(f"{marker} -> {fig.get('caption', 'Unknown')}")
    
    elements = assemble_final_document(sample_text, matched)
    
    print(f"\n{'='*80}")
    print("ASSEMBLED ELEMENTS:")
    print(f"{'='*80}")
    for i, (elem_type, elem_data) in enumerate(elements):
        if elem_type == 'text':
            preview = elem_data[:100].replace('\n', ' ')
            print(f"{i+1}. TEXT: {preview}...")
        else:
            print(f"{i+1}. IMAGE: {elem_data.get('caption', 'No caption')}")
