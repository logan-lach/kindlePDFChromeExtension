#!/usr/bin/env python3
"""
Extraction pipeline for processing PDFs with ML-based figure detection.
Orchestrates rendering, detection, and extraction of graphics.
"""

import os
import io
import fitz  # PyMuPDF
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from PIL import Image
import imagehash
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing

from ml_detector import PubLayNetDetector


class ExtractionPipeline:
    """
    Main pipeline for extracting figures and tables from PDFs.
    """
    
    def __init__(self,
                 detection_dpi: int = 150,
                 extraction_dpi: int = 300,
                 confidence_threshold: float = 0.7,
                 num_workers: int = 4):
        """
        Initialize the extraction pipeline.
        
        Args:
            detection_dpi: DPI for rendering pages for ML detection (lower = faster)
            extraction_dpi: DPI for final PNG extraction (higher = better quality)
            confidence_threshold: Minimum confidence for detections
            num_workers: Number of parallel workers for batch processing
        """
        self.detection_dpi = detection_dpi
        self.extraction_dpi = extraction_dpi
        self.confidence_threshold = confidence_threshold
        self.num_workers = min(num_workers, multiprocessing.cpu_count())
        
        # Initialize detector
        self.detector = PubLayNetDetector(
            confidence_threshold=confidence_threshold,
            device="cpu"
        )
    
    def extract_graphics_from_pdf(self, 
                                  pdf_path: str,
                                  output_dir: Optional[str] = None) -> Dict:
        """
        Extract all figures and tables from a PDF.
        
        Args:
            pdf_path: Path to PDF file
            output_dir: Directory to save extracted graphics (optional)
        
        Returns:
            Dictionary with:
                - graphics: List of extracted graphic metadata
                - pdf_path: Original PDF path
                - total_pages: Number of pages processed
        """
        pdf_path = Path(pdf_path).resolve()
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")
        
        # Open PDF
        doc = fitz.open(str(pdf_path))
        
        print(f"Processing PDF: {pdf_path.name}")
        print(f"Total pages: {len(doc)}")
        print(f"Detection DPI: {self.detection_dpi}, Extraction DPI: {self.extraction_dpi}")
        
        all_graphics = []
        
        # Process each page
        for page_num in range(len(doc)):
            page = doc[page_num]
            print(f"\nProcessing page {page_num + 1}/{len(doc)}...")
            
            # Render page for detection
            page_image = self.render_page_for_detection(page, self.detection_dpi)
            
            # Run ML detection
            detections = self.detector.detect_regions(page_image)
            detections = self.detector.merge_overlapping_regions(detections)
            
            print(f"  Detected {len(detections)} regions")
            
            # Extract each detected region
            for i, detection in enumerate(detections):
                graphic = self._extract_graphic(
                    page=page,
                    page_num=page_num + 1,
                    detection=detection,
                    graphic_index=i + 1,
                    output_dir=output_dir,
                    pdf_name=pdf_path.stem
                )
                all_graphics.append(graphic)
        
        doc.close()
        
        return {
            'graphics': all_graphics,
            'pdf_path': str(pdf_path),
            'total_pages': len(doc)
        }
    
    def render_page_for_detection(self, page: fitz.Page, dpi: int) -> np.ndarray:
        """
        Render a PDF page as an image for ML detection.
        
        Args:
            page: PyMuPDF page object
            dpi: Resolution for rendering
        
        Returns:
            Page image as numpy array (RGB)
        """
        # Calculate zoom factor from DPI (72 is default PDF DPI)
        zoom = dpi / 72.0
        mat = fitz.Matrix(zoom, zoom)
        
        # Render page
        pix = page.get_pixmap(matrix=mat, alpha=False)
        
        # Convert to numpy array
        img_data = pix.tobytes("png")
        img = Image.open(io.BytesIO(img_data))
        img_array = np.array(img)
        
        return img_array
    
    def extract_region_as_png(self,
                             page: fitz.Page,
                             bbox: List[float],
                             dpi: int) -> bytes:
        """
        Extract a specific region of a page as PNG using PyMuPDF.
        
        Args:
            page: PyMuPDF page object
            bbox: Bounding box [x0, y0, x1, y1] in detection image coordinates
            dpi: Resolution for extraction
        
        Returns:
            PNG image data as bytes
        """
        # Scale bbox from detection DPI to extraction DPI
        scale_factor = dpi / self.detection_dpi
        scaled_bbox = [coord * scale_factor for coord in bbox]
        
        # Create rect for extraction
        rect = fitz.Rect(scaled_bbox)
        
        # Calculate zoom for desired DPI
        zoom = dpi / 72.0
        mat = fitz.Matrix(zoom, zoom)
        
        # Render the specific region
        pix = page.get_pixmap(matrix=mat, clip=rect, alpha=False)
        
        # Convert to PNG bytes
        png_data = pix.tobytes("png")
        
        return png_data
    
    def extract_caption_text(self,
                            page: fitz.Page,
                            bbox: List[float],
                            search_distance: int = 100) -> Optional[str]:
        """
        Search for caption text near a detected region.
        
        Args:
            page: PyMuPDF page object
            bbox: Bounding box [x0, y0, x1, y1]
            search_distance: Distance in pixels to search for captions
        
        Returns:
            Caption text if found, None otherwise
        """
        x0, y0, x1, y1 = bbox
        
        # Scale bbox from detection coordinates to page coordinates
        scale = self.detection_dpi / 72.0
        page_bbox = [x0/scale, y0/scale, x1/scale, y1/scale]
        
        # Search area: below the figure (most common) and above
        search_areas = [
            fitz.Rect(page_bbox[0], page_bbox[3], page_bbox[2], page_bbox[3] + search_distance/scale),  # Below
            fitz.Rect(page_bbox[0], page_bbox[1] - search_distance/scale, page_bbox[2], page_bbox[1])   # Above
        ]
        
        # Extract text from search areas
        for area in search_areas:
            text = page.get_text("text", clip=area).strip()
            
            # Check if text looks like a caption
            if text and self._is_caption(text):
                return text
        
        return None
    
    def _is_caption(self, text: str) -> bool:
        """
        Check if text looks like a figure/table caption.
        
        Args:
            text: Text to check
        
        Returns:
            True if text appears to be a caption
        """
        import re
        
        # Common caption patterns
        caption_patterns = [
            r'^(Figure|Fig\.|Table|Equation|Eq\.)\s+\d+',
            r'^(Figure|Fig\.|Table|Equation|Eq\.)\s+[A-Z]',
        ]
        
        for pattern in caption_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                return True
        
        return False
    
    def _extract_graphic(self,
                        page: fitz.Page,
                        page_num: int,
                        detection: Dict,
                        graphic_index: int,
                        output_dir: Optional[str],
                        pdf_name: str) -> Dict:
        """
        Extract a single graphic with metadata.
        
        Args:
            page: PyMuPDF page object
            page_num: Page number (1-indexed)
            detection: Detection dictionary from ML model
            graphic_index: Index of graphic on this page
            output_dir: Output directory for saving files
            pdf_name: Name of source PDF
        
        Returns:
            Graphic metadata dictionary
        """
        # Extract PNG
        png_data = self.extract_region_as_png(
            page=page,
            bbox=detection['bbox'],
            dpi=self.extraction_dpi
        )
        
        # Calculate image hash for deduplication
        img = Image.open(io.BytesIO(png_data))
        img_hash = str(imagehash.phash(img))
        
        # Extract caption
        caption = self.extract_caption_text(page, detection['bbox'])
        
        # Generate ID and filename
        graphic_type = detection['type']
        graphic_id = f"page_{page_num}_{graphic_type}_{graphic_index}"
        filename = f"{graphic_type}_{graphic_index}.png"
        
        # Save file if output directory provided
        file_path = None
        if output_dir:
            page_dir = Path(output_dir) / pdf_name / f"page_{page_num}"
            page_dir.mkdir(parents=True, exist_ok=True)
            file_path = page_dir / filename
            
            with open(file_path, 'wb') as f:
                f.write(png_data)
            
            print(f"    Saved: {graphic_type} -> {file_path.relative_to(output_dir)}")
        
        # Create metadata
        metadata = {
            'id': graphic_id,
            'type': graphic_type,
            'page': page_num,
            'bbox': detection['bbox'],
            'confidence': detection['confidence'],
            'caption': caption,
            'file': str(file_path.relative_to(output_dir)) if file_path else None,
            'hash': img_hash,
            'dimensions': {
                'width': img.width,
                'height': img.height
            },
            'dpi': self.extraction_dpi,
            'image_bytes': png_data if not output_dir else None  # Only store bytes if not saving to file
        }
        
        return metadata
    
    def batch_process_pdfs(self,
                          pdf_paths: List[str],
                          output_dir: str) -> Dict[str, Dict]:
        """
        Process multiple PDFs in parallel.
        
        Args:
            pdf_paths: List of PDF file paths
            output_dir: Directory to save extracted graphics
        
        Returns:
            Dictionary mapping PDF paths to extraction results
        """
        results = {}
        
        print(f"Batch processing {len(pdf_paths)} PDFs with {self.num_workers} workers")
        
        # Note: Due to Detectron2 model not being picklable, we process sequentially
        # but can parallelize page processing within each PDF
        for pdf_path in pdf_paths:
            try:
                result = self.extract_graphics_from_pdf(pdf_path, output_dir)
                results[pdf_path] = result
            except Exception as e:
                print(f"Error processing {pdf_path}: {e}")
                results[pdf_path] = {'error': str(e)}
        
        return results


def extract_graphics_from_pdf(pdf_path: str,
                              output_dir: Optional[str] = None,
                              detection_dpi: int = 150,
                              extraction_dpi: int = 300,
                              confidence_threshold: float = 0.7) -> Dict:
    """
    Convenience function to extract graphics from a PDF.
    
    Args:
        pdf_path: Path to PDF file
        output_dir: Directory to save extracted graphics
        detection_dpi: DPI for ML detection
        extraction_dpi: DPI for final extraction
        confidence_threshold: Minimum confidence for detections
    
    Returns:
        Extraction results dictionary
    """
    pipeline = ExtractionPipeline(
        detection_dpi=detection_dpi,
        extraction_dpi=extraction_dpi,
        confidence_threshold=confidence_threshold
    )
    
    return pipeline.extract_graphics_from_pdf(pdf_path, output_dir)


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python extraction_pipeline.py <pdf_path> [output_dir]")
        print("Example: python extraction_pipeline.py paper.pdf ./output")
        sys.exit(1)
    
    pdf_path = sys.argv[1]
    output_dir = sys.argv[2] if len(sys.argv) > 2 else "./output"
    
    print("=" * 80)
    print("PDF Graphics Extraction Pipeline")
    print("=" * 80)
    
    try:
        result = extract_graphics_from_pdf(
            pdf_path=pdf_path,
            output_dir=output_dir
        )
        
        print("\n" + "=" * 80)
        print("EXTRACTION COMPLETE")
        print("=" * 80)
        print(f"Total graphics extracted: {len(result['graphics'])}")
        print(f"Output directory: {output_dir}")
        
        # Summary by type
        type_counts = {}
        for graphic in result['graphics']:
            gtype = graphic['type']
            type_counts[gtype] = type_counts.get(gtype, 0) + 1
        
        print("\nBreakdown by type:")
        for gtype, count in type_counts.items():
            print(f"  {gtype}: {count}")
    
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
