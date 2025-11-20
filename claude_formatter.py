#!/usr/bin/env python3
"""
Claude API integration for reformatting academic text for Kindle displays.
Uses Anthropic's Claude API to intelligently reformat text while preserving
figure markers and content structure.
"""

import os
import re
import time
from typing import Dict, List, Tuple, Optional
from anthropic import Anthropic
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


def create_system_prompt() -> str:
    """
    Create the system prompt for Claude to reformat text for Kindle.
    
    Returns:
        System prompt string
    """
    return """You are reformatting academic text for a 6-inch Kindle e-reader (Kindle Paperwhite).

Your task is to make the text more readable on a small screen while preserving all content and meaning.

CRITICAL RULES:
1. Preserve ALL content - do not summarize or omit anything
2. Keep figure markers like [FIGURE_1], [FIGURE_2], etc. EXACTLY as they appear
3. Break very long paragraphs into shorter ones for readability
4. Maintain the logical flow and structure of the document - keep the paper's original structure
5. Keep section headings and structure clear

The goal is to make the text comfortable to read on a small screen while maintaining academic rigor and completeness."""


def insert_figure_markers(text: str, figures: List[Dict]) -> Tuple[str, Dict]:
    """
    Insert standardized figure markers into text at appropriate positions.
    
    Args:
        text: The text content from Nougat
        figures: List of figure metadata dicts with 'id', 'caption', 'reference'
    
    Returns:
        Tuple of (text_with_markers, marker_to_figure_map)
    """
    marker_map = {}
    modified_text = text
    
    # Sort figures by position in text (if available)
    sorted_figures = sorted(figures, key=lambda f: f.get('position', 0))
    
    for i, figure in enumerate(sorted_figures):
        marker = f"[FIGURE_{i + 1}]"
        marker_map[marker] = figure
        
        # Try to find where to insert the marker
        # Look for the figure's caption or reference in the text
        caption = figure.get('caption', '')
        reference = figure.get('reference', '')
        
        # Try to find the caption in text
        if caption:
            # Escape special regex characters in caption
            escaped_caption = re.escape(caption)
            pattern = re.compile(escaped_caption, re.IGNORECASE)
            
            # Replace the caption with caption + marker
            if pattern.search(modified_text):
                modified_text = pattern.sub(f"{caption}\n{marker}\n", modified_text, count=1)
                continue
        
        # If caption not found, try the markdown image syntax
        if reference:
            img_pattern = rf'!\[.*?\]\({re.escape(reference)}\)'
            if re.search(img_pattern, modified_text):
                modified_text = re.sub(img_pattern, marker, modified_text, count=1)
                continue
        
        # If still not found, insert at the figure's position
        if 'position' in figure and figure['position'] < len(modified_text):
            pos = figure['position']
            modified_text = modified_text[:pos] + f"\n{marker}\n" + modified_text[pos:]
    
    return modified_text, marker_map


def format_text_for_kindle(
    text: str,
    api_key: Optional[str] = None,
    model: str = "claude-sonnet-4-20250514",
    max_retries: int = 3
) -> str:
    """
    Format text for Kindle display using Claude API.
    
    Args:
        text: Text to format (with figure markers already inserted)
        api_key: Anthropic API key (uses env var if None)
        model: Claude model to use
        max_retries: Maximum number of retry attempts
    
    Returns:
        Reformatted text
    """
    # Get API key
    if api_key is None:
        api_key = os.getenv('ANTHROPIC_API_KEY')
    
    if not api_key:
        raise ValueError(
            "Anthropic API key not found. Set ANTHROPIC_API_KEY environment variable "
            "or pass api_key parameter."
        )
    
    # Initialize client
    client = Anthropic(api_key=api_key)
    
    # Split text into chunks if too long (Claude has token limits)
    # Approximate: 1 token ≈ 4 characters, max input ~200k tokens for Sonnet
    # We'll use conservative 100k chars per chunk to be safe
    max_chunk_size = 100000
    
    if len(text) <= max_chunk_size:
        chunks = [text]
    else:
        # Split on paragraph boundaries
        chunks = split_text_into_chunks(text, max_chunk_size)
    
    formatted_chunks = []
    
    for i, chunk in enumerate(chunks):
        print(f"Formatting chunk {i + 1}/{len(chunks)} with Claude API...")
        
        # Retry logic with exponential backoff and failure detection
        for attempt in range(max_retries):
            try:
                response = client.messages.create(
                    model=model,
                    max_tokens=4096,
                    temperature=0.3,
                    system=create_system_prompt(),
                    messages=[
                        {
                            "role": "user",
                            "content": f"Please reformat the following academic text for a 6-inch Kindle display:\n\n{chunk}"
                        }
                    ]
                )
                
                formatted_text = response.content[0].text
                formatted_chunks.append(formatted_text)
                break
                
            except Exception as e:
                error_str = str(e).lower()
                # Check for permanent failures (don't retry these)
                if "invalid_api_key" in error_str or "authentication" in error_str:
                    raise RuntimeError(f"Authentication failed: {e}. Check your ANTHROPIC_API_KEY.")
                
                if attempt < max_retries - 1:
                    wait_time = 2 ** attempt  # Exponential backoff: 1s, 2s, 4s
                    print(f"API error (attempt {attempt + 1}/{max_retries}): {e}")
                    print(f"Retrying in {wait_time} seconds...")
                    time.sleep(wait_time)
                else:
                    raise RuntimeError(f"Claude API failed after {max_retries} attempts: {e}")
    
    # Combine chunks
    result = "\n\n".join(formatted_chunks)
    
    print(f"Claude formatting complete")
    return result


def split_text_into_chunks(text: str, max_size: int) -> List[str]:
    """
    Split text into chunks at paragraph boundaries.
    
    Args:
        text: Text to split
        max_size: Maximum size per chunk in characters
    
    Returns:
        List of text chunks
    """
    # Split on double newlines (paragraph boundaries)
    paragraphs = text.split('\n\n')
    
    chunks = []
    current_chunk = []
    current_size = 0
    
    for para in paragraphs:
        para_size = len(para) + 2  # +2 for the \n\n
        
        if current_size + para_size > max_size and current_chunk:
            # Save current chunk and start new one
            chunks.append('\n\n'.join(current_chunk))
            current_chunk = [para]
            current_size = para_size
        else:
            current_chunk.append(para)
            current_size += para_size
    
    # Add final chunk
    if current_chunk:
        chunks.append('\n\n'.join(current_chunk))
    
    return chunks


def test_api_connection(api_key: Optional[str] = None) -> bool:
    """
    Test the Claude API connection.
    
    Args:
        api_key: Anthropic API key (uses env var if None)
    
    Returns:
        True if connection successful, False otherwise
    """
    try:
        if api_key is None:
            api_key = os.getenv('ANTHROPIC_API_KEY')
        
        if not api_key:
            print("Error: ANTHROPIC_API_KEY not found in environment")
            return False
        
        client = Anthropic(api_key=api_key)
        
        # Make a minimal API call
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=10,
            messages=[
                {"role": "user", "content": "Hello"}
            ]
        )
        
        print("✓ Claude API connection successful")
        return True
        
    except Exception as e:
        print(f"✗ Claude API connection failed: {e}")
        return False


if __name__ == "__main__":
    # Test the module
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--test-connection":
        # Test API connection
        success = test_api_connection()
        sys.exit(0 if success else 1)
    
    # Test with sample text
    sample_text = """
    This is a sample academic text with complex sentences that might benefit from 
    reformatting for a smaller display device such as a Kindle e-reader.
    
    Figure 1: Sample Figure
    [FIGURE_1]
    
    The aforementioned figure demonstrates the utilization of markers for indicating 
    the placement of visual elements within the reformatted document structure.
    
    Mathematical equations such as $E = mc^2$ should be preserved in their original form.
    """
    
    print("Testing Claude formatter with sample text...")
    print(f"\n{'='*80}")
    print("ORIGINAL TEXT:")
    print(f"{'='*80}")
    print(sample_text)
    
    try:
        formatted = format_text_for_kindle(sample_text)
        print(f"\n{'='*80}")
        print("FORMATTED TEXT:")
        print(f"{'='*80}")
        print(formatted)
    except Exception as e:
        print(f"\nError: {e}")
        print("\nNote: Make sure ANTHROPIC_API_KEY is set in your environment")
        sys.exit(1)
