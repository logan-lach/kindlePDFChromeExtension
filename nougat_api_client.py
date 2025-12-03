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
    api_url = "https://api-inference.huggingface.co/models/facebook/nougat-base"
    hf_token = os.getenv('HUGGINGFACE_API_TOKEN')
    
    if not hf_token:
        raise ValueError(
            "HUGGINGFACE_API_TOKEN not found. Get one free at https://huggingface.co/settings/tokens"
        )
    
    headers = {"Authorization": f"Bearer {hf_token}"}
    
    with open(pdf_path, "rb") as f:
        pdf_bytes = f.read()
    
    print(f"Sending PDF to Hugging Face Nougat API...")
    response = requests.post(api_url, headers=headers, data=pdf_bytes, timeout=300)
    
    if response.status_code == 503:
        # Model is loading, wait and retry
        print("Model loading, waiting 20 seconds...")
        import time
        time.sleep(20)
        response = requests.post(api_url, headers=headers, data=pdf_bytes, timeout=300)
    
    response.raise_for_status()
    
    # Hugging Face returns the markdown text directly
    markdown_text = response.json()[0]['generated_text'] if isinstance(response.json(), list) else response.json()['generated_text']
    
    # Parse markdown to extract figures (simplified - just look for image references)
    figures = _extract_figures_from_markdown(markdown_text)
    
    return {
        'text': markdown_text,
        'figures': figures,
        'mmd_path': None  # API doesn't save to file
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
    Use custom hosted Nougat API endpoint.
    Set NOUGAT_API_URL in .env
    """
    api_url = os.getenv('NOUGAT_API_URL')
    if not api_url:
        raise ValueError("NOUGAT_API_URL not set in .env file")
    
    with open(pdf_path, "rb") as f:
        files = {'file': f}
        response = requests.post(api_url, files=files, timeout=300)
    
    response.raise_for_status()
    result = response.json()
    
    return {
        'text': result.get('text', result.get('markdown', '')),
        'figures': result.get('figures', []),
        'mmd_path': None
    }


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
