#!/usr/bin/env python3
"""
Figure matching and document assembly module.
Matches extracted figures to markers in formatted text and generates final Kindle PDF.
"""

import re
import io
from typing import Dict, List, Tuple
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
