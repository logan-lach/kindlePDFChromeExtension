#!/usr/bin/env python3
"""
Nougat processor module for extracting text and figures from academic PDFs.
Uses Meta's Nougat OCR to convert PDFs to markdown with LaTeX math/tables.
"""

import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import fitz  # PyMuPDF


def process_pdf_with_nougat(pdf_path: str, output_dir: Optional[str] = None, model: str = "0.1.0-small") -> Dict:
    """
    Process a PDF file with Nougat to extract text and figure metadata.
    
    Args:
        pdf_path: Path to the input PDF file
        output_dir: Directory to save Nougat output (uses temp dir if None)
        model: Nougat model to use (default: 0.1.0-small)
    
    Returns:
        Dictionary with:
            - 'text': Extracted text content
            - 'figures': List of figure metadata dicts
            - 'mmd_path': Path to the .mmd file
    """
    pdf_path = os.path.abspath(pdf_path)
    
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    
    # Create output directory
    if output_dir is None:
        output_dir = tempfile.mkdtemp(prefix="nougat_")
    else:
        os.makedirs(output_dir, exist_ok=True)
    
    output_dir = os.path.abspath(output_dir)
    
    # Run Nougat CLI
    print(f"Running Nougat on {pdf_path}...")
    cmd = [
        "nougat",
        pdf_path,
        "-o", output_dir,
        "-m", model,
        "--markdown"  # Enable markdown post-processing
    ]
    
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True,
            timeout=300  # 5 minute timeout
        )
        print(f"Nougat processing complete")
        if result.stderr:
            print(f"Nougat warnings: {result.stderr}")
    except subprocess.TimeoutExpired:
        raise RuntimeError("Nougat processing timed out after 5 minutes")
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"Nougat failed: {e.stderr}")
    except FileNotFoundError:
        raise RuntimeError(
            "Nougat command not found. Please install with: pip install nougat-ocr"
        )
    
    # Find the output .mmd file
    pdf_basename = Path(pdf_path).stem
    mmd_path = os.path.join(output_dir, f"{pdf_basename}.mmd")
    
    if not os.path.exists(mmd_path):
        raise RuntimeError(f"Nougat output file not found: {mmd_path}")
    
    # Parse the .mmd file
    with open(mmd_path, 'r', encoding='utf-8') as f:
        mmd_content = f.read()
    
    # Extract text and figure metadata
    text, figures = parse_nougat_output(mmd_content, pdf_path)
    
    return {
        'text': text,
        'figures': figures,
        'mmd_path': mmd_path
    }


def parse_nougat_output(mmd_content: str, pdf_path: str) -> Tuple[str, List[Dict]]:
    """
    Parse Nougat's .mmd output to extract text and figure metadata.
    
    Args:
        mmd_content: Content of the .mmd file
        pdf_path: Path to original PDF (for image extraction)
    
    Returns:
        Tuple of (text_content, list_of_figure_metadata)
    """
    # Extract figure references from markdown
    # Nougat typically outputs figures as: ![caption](figure_reference)
    # or as LaTeX-style \begin{figure}...\end{figure}
    
    figures = []
    figure_pattern = r'!\[(.*?)\]\((.*?)\)'
    
    for match in re.finditer(figure_pattern, mmd_content):
        caption = match.group(1).strip()
        reference = match.group(2).strip()
        
        # Only process if it looks like a figure (not just any image)
        if caption and ('fig' in caption.lower() or 'table' in caption.lower()):
            figures.append({
                'id': f"FIGURE_{len(figures) + 1}",
                'caption': caption,
                'reference': reference,
                'position': match.start()
            })
    
    # Also look for explicit Figure/Table captions
    caption_pattern = r'(Figure|Fig\.|Table)\s+(\d+)[:\.]?\s*([^\n]+)'
    
    for match in re.finditer(caption_pattern, mmd_content, re.IGNORECASE):
        caption_type = match.group(1)
        number = match.group(2)
        caption_text = match.group(3).strip()
        
        # Check if we already have this figure
        full_caption = f"{caption_type} {number}: {caption_text}"
        if not any(fig['caption'] == full_caption for fig in figures):
            figures.append({
                'id': f"FIGURE_{len(figures) + 1}",
                'caption': full_caption,
                'reference': None,
                'position': match.start()
            })
    
    # Extract images from PDF using PyMuPDF
    # Since Nougat doesn't provide exact bounding boxes, we'll extract all images
    # and match them to figures based on position/size
    pdf_images = extract_all_images_from_pdf(pdf_path)
    
    # Match figures to extracted images
    # For now, assign images in order (can be improved with better heuristics)
    for i, figure in enumerate(figures):
        if i < len(pdf_images):
            figure['image_bytes'] = pdf_images[i]['bytes']
            figure['image_ext'] = pdf_images[i]['ext']
        else:
            figure['image_bytes'] = None
            figure['image_ext'] = None
    
    # Clean text: remove figure markers but keep structure
    text = mmd_content
    
    return text, figures


def extract_all_images_from_pdf(pdf_path: str) -> List[Dict]:
    """
    Extract all significant images from a PDF file.
    
    Args:
        pdf_path: Path to PDF file
    
    Returns:
        List of dicts with 'bytes', 'ext', 'width', 'height', 'page'
    """
    doc = fitz.open(pdf_path)
    images = []
    
    for page_num in range(len(doc)):
        page = doc[page_num]
        image_list = page.get_images()
        
        for img_index, img in enumerate(image_list):
            xref = img[0]
            
            try:
                # Extract image
                base_image = doc.extract_image(xref)
                image_bytes = base_image["image"]
                image_ext = base_image["ext"]
                width = base_image.get("width", 0)
                height = base_image.get("height", 0)
                
                # Filter out small images (likely logos/icons)
                if width >= 100 and height >= 100:
                    images.append({
                        'bytes': image_bytes,
                        'ext': image_ext,
                        'width': width,
                        'height': height,
                        'page': page_num + 1,
                        'xref': xref
                    })
            except Exception as e:
                print(f"Warning: Failed to extract image {xref} on page {page_num + 1}: {e}")
                continue
    
    doc.close()
    
    # Sort by page and size (larger images first)
    images.sort(key=lambda x: (x['page'], -(x['width'] * x['height'])))
    
    return images


def extract_figure_metadata(mmd_content: str, pdf_path: str) -> List[Dict]:
    """
    Extract figure metadata from Nougat's markdown output.
    
    Args:
        mmd_content: Content of the .mmd file
        pdf_path: Path to original PDF
    
    Returns:
        List of figure metadata dictionaries
    """
    _, figures = parse_nougat_output(mmd_content, pdf_path)
    return figures


if __name__ == "__main__":
    # Test the module
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python nougat_processor.py <pdf_path>")
        sys.exit(1)
    
    pdf_path = sys.argv[1]
    
    try:
        result = process_pdf_with_nougat(pdf_path)
        print(f"\n{'='*80}")
        print("NOUGAT PROCESSING RESULTS")
        print(f"{'='*80}")
        print(f"Text length: {len(result['text'])} characters")
        print(f"Figures found: {len(result['figures'])}")
        print(f"Output file: {result['mmd_path']}")
        
        if result['figures']:
            print(f"\n{'='*80}")
            print("FIGURES:")
            print(f"{'='*80}")
            for fig in result['figures']:
                print(f"\n{fig['id']}: {fig['caption']}")
                if fig['image_bytes']:
                    print(f"  Image: {len(fig['image_bytes'])} bytes ({fig['image_ext']})")
                else:
                    print(f"  Image: Not extracted")
        
        print(f"\n{'='*80}")
        print("TEXT PREVIEW (first 500 chars):")
        print(f"{'='*80}")
        print(result['text'][:500])
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
