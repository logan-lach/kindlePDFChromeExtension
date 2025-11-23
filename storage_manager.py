#!/usr/bin/env python3
"""
Storage manager for organizing extracted graphics and metadata.
Handles file organization, manifest creation, and duplicate detection.
"""

import json
import os
from pathlib import Path
from typing import List, Dict, Optional
from datetime import datetime
from collections import defaultdict


class StorageManager:
    """
    Manages storage of extracted graphics with organized folder structure
    and JSON manifests.
    """
    
    def __init__(self, base_output_dir: str = "./output"):
        """
        Initialize storage manager.
        
        Args:
            base_output_dir: Base directory for all output
        """
        self.base_output_dir = Path(base_output_dir)
        self.base_output_dir.mkdir(parents=True, exist_ok=True)
    
    def save_graphic(self,
                    graphic_data: Dict,
                    pdf_name: str,
                    page_num: int) -> Path:
        """
        Save a graphic file to organized folder structure.
        
        Args:
            graphic_data: Graphic metadata with 'image_bytes' and 'type'
            pdf_name: Name of source PDF (without extension)
            page_num: Page number (1-indexed)
        
        Returns:
            Path to saved file
        """
        # Create directory structure: pdf_name/page_X/
        page_dir = self.base_output_dir / pdf_name / f"page_{page_num}"
        page_dir.mkdir(parents=True, exist_ok=True)
        
        # Generate filename
        graphic_type = graphic_data['type']
        graphic_index = graphic_data.get('index', 1)
        filename = f"{graphic_type}_{graphic_index}.png"
        
        file_path = page_dir / filename
        
        # Save image
        if 'image_bytes' in graphic_data and graphic_data['image_bytes']:
            with open(file_path, 'wb') as f:
                f.write(graphic_data['image_bytes'])
        
        return file_path
    
    def create_manifest(self,
                       graphics: List[Dict],
                       pdf_path: str,
                       output_dir: Optional[str] = None) -> Path:
        """
        Create JSON manifest with all extraction metadata.
        
        Args:
            graphics: List of graphic metadata dictionaries
            pdf_path: Path to source PDF
            output_dir: Output directory (uses base_output_dir if None)
        
        Returns:
            Path to manifest file
        """
        pdf_path = Path(pdf_path)
        pdf_name = pdf_path.stem
        
        if output_dir is None:
            output_dir = self.base_output_dir / pdf_name
        else:
            output_dir = Path(output_dir)
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Detect duplicates
        duplicates = self.detect_duplicates(graphics)
        
        # Create manifest
        manifest = {
            "pdf_name": pdf_path.name,
            "pdf_path": str(pdf_path.absolute()),
            "processed_at": datetime.now().isoformat(),
            "total_pages": max([g['page'] for g in graphics]) if graphics else 0,
            "total_graphics": len(graphics),
            "graphics": graphics,
            "duplicates": duplicates,
            "summary": self._create_summary(graphics)
        }
        
        # Save manifest
        manifest_path = output_dir / "manifest.json"
        with open(manifest_path, 'w', encoding='utf-8') as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)
        
        return manifest_path
    
    def detect_duplicates(self, graphics: List[Dict]) -> List[Dict]:
        """
        Detect duplicate images via perceptual hashing.
        
        Args:
            graphics: List of graphic metadata with 'hash' field
        
        Returns:
            List of duplicate groups
        """
        # Group by hash
        hash_groups = defaultdict(list)
        for graphic in graphics:
            if 'hash' in graphic and graphic['hash']:
                hash_groups[graphic['hash']].append(graphic['id'])
        
        # Find duplicates (hash appears more than once)
        duplicates = []
        for img_hash, graphic_ids in hash_groups.items():
            if len(graphic_ids) > 1:
                duplicates.append({
                    'hash': img_hash,
                    'instances': graphic_ids,
                    'count': len(graphic_ids)
                })
        
        return duplicates
    
    def _create_summary(self, graphics: List[Dict]) -> Dict:
        """
        Create summary statistics for graphics.
        
        Args:
            graphics: List of graphic metadata
        
        Returns:
            Summary dictionary
        """
        summary = {
            'total': len(graphics),
            'by_type': defaultdict(int),
            'by_page': defaultdict(int),
            'avg_confidence': 0.0,
            'with_captions': 0
        }
        
        total_confidence = 0.0
        
        for graphic in graphics:
            # Count by type
            summary['by_type'][graphic['type']] += 1
            
            # Count by page
            summary['by_page'][f"page_{graphic['page']}"] += 1
            
            # Sum confidence
            if 'confidence' in graphic:
                total_confidence += graphic['confidence']
            
            # Count captions
            if graphic.get('caption'):
                summary['with_captions'] += 1
        
        # Calculate average confidence
        if len(graphics) > 0:
            summary['avg_confidence'] = total_confidence / len(graphics)
        
        # Convert defaultdicts to regular dicts for JSON serialization
        summary['by_type'] = dict(summary['by_type'])
        summary['by_page'] = dict(summary['by_page'])
        
        return summary
    
    def load_manifest(self, manifest_path: str) -> Dict:
        """
        Load an existing manifest file.
        
        Args:
            manifest_path: Path to manifest.json
        
        Returns:
            Manifest dictionary
        """
        with open(manifest_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def get_pdf_output_dir(self, pdf_name: str) -> Path:
        """
        Get output directory for a specific PDF.
        
        Args:
            pdf_name: Name of PDF (without extension)
        
        Returns:
            Path to PDF output directory
        """
        return self.base_output_dir / pdf_name
    
    def list_processed_pdfs(self) -> List[str]:
        """
        List all PDFs that have been processed.
        
        Returns:
            List of PDF names
        """
        if not self.base_output_dir.exists():
            return []
        
        pdfs = []
        for item in self.base_output_dir.iterdir():
            if item.is_dir() and (item / "manifest.json").exists():
                pdfs.append(item.name)
        
        return pdfs
    
    def get_statistics(self) -> Dict:
        """
        Get overall statistics for all processed PDFs.
        
        Returns:
            Statistics dictionary
        """
        stats = {
            'total_pdfs': 0,
            'total_graphics': 0,
            'total_figures': 0,
            'total_tables': 0,
            'total_duplicates': 0
        }
        
        for pdf_name in self.list_processed_pdfs():
            manifest_path = self.get_pdf_output_dir(pdf_name) / "manifest.json"
            manifest = self.load_manifest(manifest_path)
            
            stats['total_pdfs'] += 1
            stats['total_graphics'] += manifest.get('total_graphics', 0)
            
            # Count by type
            for graphic in manifest.get('graphics', []):
                if graphic['type'] == 'figure':
                    stats['total_figures'] += 1
                elif graphic['type'] == 'table':
                    stats['total_tables'] += 1
            
            # Count duplicates
            stats['total_duplicates'] += len(manifest.get('duplicates', []))
        
        return stats


def save_extraction_results(graphics: List[Dict],
                           pdf_path: str,
                           output_dir: str = "./output") -> Dict:
    """
    Convenience function to save extraction results with manifest.
    
    Args:
        graphics: List of graphic metadata
        pdf_path: Path to source PDF
        output_dir: Output directory
    
    Returns:
        Dictionary with manifest_path and output_dir
    """
    manager = StorageManager(output_dir)
    
    pdf_name = Path(pdf_path).stem
    manifest_path = manager.create_manifest(graphics, pdf_path)
    
    return {
        'manifest_path': str(manifest_path),
        'output_dir': str(manager.get_pdf_output_dir(pdf_name)),
        'total_graphics': len(graphics)
    }


if __name__ == "__main__":
    # Test the storage manager
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python storage_manager.py <output_dir>")
        print("Example: python storage_manager.py ./output")
        print("\nThis will show statistics for all processed PDFs in the output directory.")
        sys.exit(1)
    
    output_dir = sys.argv[1]
    
    manager = StorageManager(output_dir)
    
    print("=" * 80)
    print("Storage Manager Statistics")
    print("=" * 80)
    
    # List processed PDFs
    pdfs = manager.list_processed_pdfs()
    print(f"\nProcessed PDFs: {len(pdfs)}")
    for pdf in pdfs:
        print(f"  - {pdf}")
    
    # Overall statistics
    if pdfs:
        print("\n" + "=" * 80)
        print("Overall Statistics")
        print("=" * 80)
        
        stats = manager.get_statistics()
        for key, value in stats.items():
            print(f"{key.replace('_', ' ').title()}: {value}")
        
        # Show details for each PDF
        print("\n" + "=" * 80)
        print("Per-PDF Details")
        print("=" * 80)
        
        for pdf in pdfs:
            manifest_path = manager.get_pdf_output_dir(pdf) / "manifest.json"
            manifest = manager.load_manifest(manifest_path)
            
            print(f"\n{pdf}:")
            print(f"  Processed: {manifest['processed_at']}")
            print(f"  Pages: {manifest['total_pages']}")
            print(f"  Graphics: {manifest['total_graphics']}")
            
            summary = manifest.get('summary', {})
            if summary.get('by_type'):
                print(f"  By type: {dict(summary['by_type'])}")
            if manifest.get('duplicates'):
                print(f"  Duplicates: {len(manifest['duplicates'])} groups")
    else:
        print("\nNo processed PDFs found in this directory.")
