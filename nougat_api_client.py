#!/usr/bin/env python3
"""
Nougat API client - uses hosted Nougat service instead of local installation.
Supports multiple API providers for Nougat OCR.
"""

import os
import requests
from typing import Dict, List, Tuple, Optional
from dotenv import load_dotenv

load_dotenv()


def process_pdf_with_nougat_api(pdf_path: str, api_provider: str = "huggingface") -> Dict:
    """
    Process PDF using hosted Nougat API instead of local installation.
    
    Args:
        pdf_path: Path to PDF file
        api_provider: Which API to use ('huggingface', 'replicate', or 'custom')
    
    Returns:
        Dictionary with 'text' and 'figures' (same format as local nougat_processor)
    """
    if api_provider == "huggingface":
        return _process_with_huggingface(pdf_path)
    elif api_provider == "replicate":
        return _process_with_replicate(pdf_path)
    elif api_provider == "custom":
        return _process_with_custom_api(pdf_path)
    else:
        raise ValueError(f"Unknown API provider: {api_provider}")


def _process_with_huggingface(pdf_path: str) -> Dict:
    """
    Use Hugging Face Inference API for Nougat.
    Free tier available, no local installation needed.
    """
    import fitz  # PyMuPDF
    import io
    from PIL import Image
    import requests
    import base64

    api_url = "https://router.huggingface.co/hf-inference/models/facebook/nougat-small"
    hf_token = os.getenv('HUGGINGFACE_API_TOKEN')
    
    if not hf_token:
        raise ValueError(
            "HUGGINGFACE_API_TOKEN not found. Get one free at https://huggingface.co/settings/tokens"
        )
    
    headers = {
        "Authorization": f"Bearer {hf_token}"
    }

    # Open PDF with PyMuPDF
    doc = fitz.open(pdf_path)
    full_markdown = ""
    
    print(f"Processing {len(doc)} pages with Hugging Face API (nougat-small)...")
    
    for page_num, page in enumerate(doc):
        print(f"  - Page {page_num + 1}/{len(doc)}...")
        
        # Render page to image
        pix = page.get_pixmap(dpi=96)
        img_bytes = pix.tobytes("png")
        img_base64 = base64.b64encode(img_bytes).decode('utf-8')
        
        try:
            # Send to API as JSON
            payload = {"inputs": img_base64}
            response = requests.post(
                api_url, 
                headers=headers, 
                json=payload, 
                timeout=120
            )
            
            if response.status_code != 200:
                print(f"    API Error on page {page_num+1}: {response.status_code} - {response.text}")
                response.raise_for_status()
                
            # Result is a list of dicts or dict
            result = response.json()
            if isinstance(result, list):
                text = result[0].get('generated_text', '')
            else:
                text = result.get('generated_text', '')
                
            full_markdown += text + "\n\n"
            
        except Exception as e:
            print(f"    Error on page {page_num+1}: {e}")
            # Continue to next page or raise?
            # For now, let's raise to see the error
            raise

    # Parse markdown to extract figures
    figures = _extract_figures_from_markdown(full_markdown)
    
    return {
        'text': full_markdown,
        'figures': figures,
        'mmd_path': None
    }


def _process_with_replicate(pdf_path: str) -> Dict:
    """
    Use Replicate API for Nougat.
    Pay-per-use, very reliable.
    """
    import replicate
    
    replicate_token = os.getenv('REPLICATE_API_TOKEN')
    if not replicate_token:
        raise ValueError(
            "REPLICATE_API_TOKEN not found. Get one at https://replicate.com/account/api-tokens"
        )
    
    os.environ['REPLICATE_API_TOKEN'] = replicate_token
    
    print(f"Sending PDF to Replicate Nougat API...")
    
    with open(pdf_path, "rb") as f:
        output = replicate.run(
            "meta/nougat:latest",
            input={"pdf": f}
        )
    
    markdown_text = output
    figures = _extract_figures_from_markdown(markdown_text)
    
    return {
        'text': markdown_text,
        'figures': figures,
        'mmd_path': None
    }


def _process_with_custom_api(pdf_path: str) -> Dict:
    """
    Use custom hosted Nougat API endpoint (e.g., Modal deployment).
    Set NOUGAT_API_URL in .env
    
    Handles Modal's JSON format:
    - Request: {"pdf": "base64_encoded_bytes"}
    - Response: {"success": true, "markdown": "...", "figures": [...]}
    """
    import base64
    import time
    
    api_url = os.getenv('NOUGAT_API_URL')
    if not api_url:
        raise ValueError("NOUGAT_API_URL not set in .env file")
    
    # Read and encode PDF
    with open(pdf_path, "rb") as f:
        pdf_bytes = f.read()
    
    pdf_base64 = base64.b64encode(pdf_bytes).decode('utf-8')
    
    print(f"Sending PDF to custom Nougat API ({api_url})...")
    print(f"PDF size: {len(pdf_bytes)} bytes")
    
    # Prepare request
    payload = {"pdf": pdf_base64}
    headers = {"Content-Type": "application/json"}
    
    # Retry logic for cold starts
    max_retries = 3
    for attempt in range(max_retries):
        try:
            response = requests.post(
                api_url,
                json=payload,
                headers=headers,
                timeout=600  # 10 minute timeout for processing
            )
            
            response.raise_for_status()
            result = response.json()
            
            # Check if processing was successful
            if not result.get('success', False):
                error_msg = result.get('error', 'Unknown error')
                raise RuntimeError(f"API returned error: {error_msg}")
            
            # Extract data
            markdown_text = result.get('markdown', '')
            figures = result.get('figures', [])
            processing_time = result.get('processing_time', 0)
            
            print(f"✓ Successfully processed PDF in {processing_time:.2f}s")
            print(f"  - Markdown length: {len(markdown_text)} chars")
            print(f"  - Figures found: {len(figures)}")
            
            return {
                'text': markdown_text,
                'figures': figures,
                'mmd_path': None,
                'processing_time': processing_time,
                'stats': result.get('stats', {})
            }
            
        except requests.exceptions.Timeout:
            if attempt < max_retries - 1:
                wait_time = 10 * (attempt + 1)
                print(f"Request timed out, retrying in {wait_time}s... (attempt {attempt + 1}/{max_retries})")
                time.sleep(wait_time)
            else:
                raise RuntimeError("API request timed out after multiple retries")
        
        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 503 and attempt < max_retries - 1:
                # Service unavailable (cold start), retry
                wait_time = 15 * (attempt + 1)
                print(f"API cold start detected, waiting {wait_time}s... (attempt {attempt + 1}/{max_retries})")
                time.sleep(wait_time)
            else:
                raise RuntimeError(f"API request failed: {e.response.status_code} - {e.response.text}")
        
        except Exception as e:
            if attempt < max_retries - 1:
                wait_time = 10 * (attempt + 1)
                print(f"Error: {str(e)}, retrying in {wait_time}s... (attempt {attempt + 1}/{max_retries})")
                time.sleep(wait_time)
            else:
                raise
    
    raise RuntimeError("Failed to process PDF after multiple retries")



def _extract_figures_from_markdown(markdown: str) -> List[Dict]:
    """
    Extract figure references from Nougat markdown output.
    """
    import re
    
    figures = []
    
    # Look for markdown image syntax: ![caption](reference)
    pattern = r'!\[(.*?)\]\((.*?)\)'
    for i, match in enumerate(re.finditer(pattern, markdown)):
        caption = match.group(1).strip()
        reference = match.group(2).strip()
        
        figures.append({
            'id': f'FIGURE_{i + 1}',
            'caption': caption or f'Figure {i + 1}',
            'reference': reference,
            'position': match.start(),
            'image_bytes': None,  # API doesn't extract actual images
            'image_ext': None
        })
    
    # Also look for Figure/Table captions
    caption_pattern = r'(Figure|Fig\.|Table)\s+(\d+)[:\.]?\s*([^\n]+)'
    for match in re.finditer(caption_pattern, markdown, re.IGNORECASE):
        caption_type = match.group(1)
        number = match.group(2)
        caption_text = match.group(3).strip()
        full_caption = f"{caption_type} {number}: {caption_text}"
        
        # Check if we already have this
        if not any(fig['caption'] == full_caption for fig in figures):
            figures.append({
                'id': f'FIGURE_{len(figures) + 1}',
                'caption': full_caption,
                'reference': None,
                'position': match.start(),
                'image_bytes': None,
                'image_ext': None
            })
    
    return figures


# Backwards compatibility - make it work as drop-in replacement
def process_pdf_with_nougat(pdf_path: str, output_dir: Optional[str] = None, model: str = "0.1.0-small") -> Dict:
    """
    Drop-in replacement for local nougat_processor.
    Uses API by default, falls back to local if API fails.
    """
    api_provider = os.getenv('NOUGAT_API_PROVIDER', 'huggingface')
    
    try:
        return process_pdf_with_nougat_api(pdf_path, api_provider)
    except Exception as e:
        print(f"API processing failed: {e}")
        print("Falling back to local Nougat (if installed)...")
        # Try to import and use local version
        try:
            from nougat_processor_local import process_pdf_with_nougat as local_process
            return local_process(pdf_path, output_dir, model)
        except ImportError:
            raise RuntimeError(
                "Both API and local Nougat failed. "
                "Set HUGGINGFACE_API_TOKEN or REPLICATE_API_TOKEN in .env"
            )


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python nougat_api_client.py <pdf_path>")
        print("\nSupported API providers (set NOUGAT_API_PROVIDER in .env):")
        print("  - huggingface (free, requires HUGGINGFACE_API_TOKEN)")
        print("  - replicate (paid, requires REPLICATE_API_TOKEN)")
        print("  - custom (requires NOUGAT_API_URL)")
        sys.exit(1)
    
    pdf_path = sys.argv[1]
    
    try:
        result = process_pdf_with_nougat(pdf_path)
        print(f"\n{'='*80}")
        print("NOUGAT API PROCESSING RESULTS")
        print(f"{'='*80}")
        print(f"Text length: {len(result['text'])} characters")
        print(f"Figures found: {len(result['figures'])}")
        
        if result['figures']:
            print(f"\n{'='*80}")
            print("FIGURES:")
            print(f"{'='*80}")
            for fig in result['figures']:
                print(f"\n{fig['id']}: {fig['caption']}")
        
        print(f"\n{'='*80}")
        print("TEXT PREVIEW (first 500 chars):")
        print(f"{'='*80}")
        print(result['text'][:500])
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
