#!/usr/bin/env python3
"""
PDF to Kindle converter with column detection using PyMuPDF (fitz).
Extracts text from PDF files, maintains proper reading order across columns,
and generates a Kindle-optimized PDF with larger text and better spacing.
"""

import sys
import os
import re
import fitz  # PyMuPDF


class TextBlock:
    """Represents a text block with position and content."""

    def __init__(self, x0, y0, x1, y1, text, block_type):
        self.x0 = x0  # left
        self.y0 = y0  # top
        self.x1 = x1  # right
        self.y1 = y1  # bottom
        self.text = text.strip()
        self.block_type = block_type

    @property
    def width(self):
        return self.x1 - self.x0

    @property
    def height(self):
        return self.y1 - self.y0

    @property
    def center_x(self):
        return (self.x0 + self.x1) / 2

    @property
    def center_y(self):
        return (self.y0 + self.y1) / 2

    def __repr__(self):
        return f"TextBlock(x={self.x0:.1f}-{self.x1:.1f}, y={self.y0:.1f}-{self.y1:.1f}, text='{self.text[:30]}...')"


def extract_blocks(page):
    """
    Extract text blocks with position data from a PDF page.

    Args:
        page: PyMuPDF page object

    Returns:
        list[TextBlock]: List of text blocks with position information
    """
    blocks = []
    # get_text("blocks") returns list of tuples: (x0, y0, x1, y1, "text", block_no, block_type)
    # block_type: 0 = text, 1 = image
    raw_blocks = page.get_text("blocks")

    for block in raw_blocks:
        x0, y0, x1, y1, text, block_no, block_type = block
        # Only process text blocks (type 0)
        if block_type == 0 and text.strip():
            blocks.append(TextBlock(x0, y0, x1, y1, text, block_type))

    return blocks


def detect_columns(blocks, min_column_width=100, gap_threshold=30):
    """
    Detect columns in a list of text blocks using gap-based analysis.

    Args:
        blocks (list[TextBlock]): List of text blocks from a page
        min_column_width (float): Minimum width for a valid text block (filters outliers)
        gap_threshold (float): Minimum horizontal gap to consider a column boundary

    Returns:
        list[int]: Column assignment for each block (0, 1, 2, etc.)
    """
    if not blocks:
        return []

    # Filter out very narrow blocks (likely page numbers or margin notes)
    valid_blocks = [b for b in blocks if b.width >= min_column_width]

    if not valid_blocks:
        # If all blocks are narrow, just use them all
        valid_blocks = blocks

    # Collect left edges (x0) of all blocks
    left_edges = sorted([b.x0 for b in valid_blocks])

    # Find gaps in the horizontal distribution
    gaps = []
    for i in range(len(left_edges) - 1):
        gap_size = left_edges[i + 1] - left_edges[i]
        if gap_size >= gap_threshold:
            # Store the midpoint of the gap as a column boundary
            boundary = (left_edges[i] + left_edges[i + 1]) / 2
            gaps.append(boundary)

    # Column boundaries divide the page into regions
    # Sort boundaries to create column ranges
    boundaries = sorted(gaps)

    # Assign each block to a column based on its center_x position
    column_assignments = []
    for block in blocks:
        # Find which column this block belongs to
        column = 0
        for boundary in boundaries:
            if block.center_x > boundary:
                column += 1
            else:
                break
        column_assignments.append(column)

    return column_assignments


def classify_blocks(blocks, page_height, page_width):
    """
    Classify blocks into categories: header, footer, body, or outlier.

    Args:
        blocks (list[TextBlock]): List of text blocks
        page_height (float): Height of the page
        page_width (float): Width of the page

    Returns:
        dict: Dictionary with keys 'header', 'footer', 'body', 'outliers' containing block lists
    """
    if not blocks:
        return {'header': [], 'footer': [], 'body': [], 'outliers': []}

    # Thresholds for classification
    header_threshold = page_height * 0.12  # Top 12% of page
    footer_threshold = page_height * 0.88  # Bottom 12% of page
    min_body_width = page_width * 0.15     # Blocks narrower than 15% are likely outliers
    max_outlier_height = 30                # Very short blocks (like page numbers)

    classified = {
        'header': [],
        'footer': [],
        'body': [],
        'outliers': []
    }

    for block in blocks:
        # Check if block is very narrow or very short (likely page number or margin note)
        if block.width < min_body_width or block.height < max_outlier_height:
            classified['outliers'].append(block)
        # Check if block is in header region
        elif block.y0 < header_threshold:
            classified['header'].append(block)
        # Check if block is in footer region
        elif block.y1 > footer_threshold:
            classified['footer'].append(block)
        # Otherwise it's body text
        else:
            classified['body'].append(block)

    # Sort headers and footers by y-position
    classified['header'].sort(key=lambda b: b.y0)
    classified['footer'].sort(key=lambda b: b.y0)

    return classified


def sort_blocks_by_reading_order(blocks, column_assignments):
    """
    Sort text blocks in proper reading order: left-to-right across columns,
    top-to-bottom within each column.

    Args:
        blocks (list[TextBlock]): List of text blocks
        column_assignments (list[int]): Column number for each block

    Returns:
        list[TextBlock]: Blocks sorted in reading order
    """
    if not blocks:
        return []

    # Pair each block with its column assignment
    block_column_pairs = list(zip(blocks, column_assignments))

    # Group blocks by column
    columns = {}
    for block, col in block_column_pairs:
        if col not in columns:
            columns[col] = []
        columns[col].append(block)

    # Sort blocks within each column by Y-coordinate (top to bottom)
    for col in columns:
        columns[col].sort(key=lambda b: b.y0)

    # Combine columns in left-to-right order
    sorted_blocks = []
    for col in sorted(columns.keys()):
        sorted_blocks.extend(columns[col])

    return sorted_blocks


def format_for_kindle(text):
    """
    Clean and format extracted text for optimal Kindle reading.

    Args:
        text (str): Raw extracted text

    Returns:
        str: Cleaned and formatted text
    """
    # Handle hyphenation: rejoin words split across lines
    # Match pattern: word- \n word (common in academic PDFs)
    text = re.sub(r'(\w+)-\s*\n\s*(\w+)', r'\1\2', text)

    # Remove excessive whitespace while preserving paragraph breaks
    # Replace multiple spaces with single space
    text = re.sub(r' {2,}', ' ', text)

    # Normalize line breaks: remove single line breaks within paragraphs
    # but preserve double line breaks (paragraph separators)
    # This is tricky - we want to join lines that are part of the same paragraph
    lines = text.split('\n')
    formatted_lines = []
    i = 0

    while i < len(lines):
        line = lines[i].strip()

        # Keep page markers and debug info as-is
        if line.startswith('---') or line.startswith('[DEBUG]'):
            formatted_lines.append(line)
            i += 1
            continue

        # Skip empty lines but track them
        if not line:
            formatted_lines.append('')
            i += 1
            continue

        # Start building a paragraph
        paragraph = line

        # Look ahead to join lines that are part of the same paragraph
        j = i + 1
        while j < len(lines):
            next_line = lines[j].strip()

            # Stop at empty line (paragraph break)
            if not next_line:
                break

            # Stop at page markers or debug info
            if next_line.startswith('---') or next_line.startswith('[DEBUG]'):
                break

            # Join this line to the paragraph
            # Add space between lines unless previous line ends with hyphen
            if paragraph.endswith('-'):
                paragraph = paragraph[:-1] + next_line
            else:
                paragraph += ' ' + next_line

            j += 1

        formatted_lines.append(paragraph)
        i = j if j > i + 1 else i + 1

    # Join lines with single newline, then clean up multiple blank lines
    result = '\n'.join(formatted_lines)

    # Replace 3+ newlines with just 2 (max one blank line between paragraphs)
    result = re.sub(r'\n{3,}', '\n\n', result)

    return result


def generate_kindle_pdf(text, output_path, metadata=None):
    """
    Generate a Kindle-optimized PDF from extracted text.

    Args:
        text (str): Formatted text from pdf_to_text()
        output_path (str): Path to save the output PDF
        metadata (dict): Optional metadata (title, author, subject)
    """
    from reportlab.lib.pagesizes import inch
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.enums import TA_CENTER
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
    from reportlab.lib.units import inch

    # Page setup for Kindle Paperwhite (4.5" x 6.5")
    page_width = 4.5 * inch
    page_height = 6.5 * inch
    margin = 0.4 * inch

    # Create PDF document
    doc = SimpleDocTemplate(
        output_path,
        pagesize=(page_width, page_height),
        leftMargin=margin,
        rightMargin=margin,
        topMargin=margin,
        bottomMargin=margin,
    )

    # Set metadata
    if metadata:
        doc.title = metadata.get('title', '')
        doc.author = metadata.get('author', '')
        doc.subject = metadata.get('subject', '')

    # Create styles
    styles = getSampleStyleSheet()

    # Body text style - 13pt with generous spacing
    body_style = ParagraphStyle(
        'KindleBody',
        parent=styles['Normal'],
        fontName='Times-Roman',
        fontSize=13,
        leading=22,  # 1.7x line spacing
        spaceBefore=0,
        spaceAfter=18,  # 18pt between paragraphs
        alignment=0,  # Left align
    )

    # Page marker style - smaller, centered
    marker_style = ParagraphStyle(
        'PageMarker',
        parent=styles['Normal'],
        fontName='Times-Roman',
        fontSize=10,
        leading=12,
        spaceBefore=24,
        spaceAfter=24,
        alignment=TA_CENTER,
    )

    # Build content
    story = []

    # Parse text into paragraphs
    lines = text.split('\n')
    current_paragraph = []

    for line in lines:
        line = line.strip()

        # Check if it's a page marker
        if line.startswith('---') and 'Page' in line:
            # Add any accumulated paragraph first
            if current_paragraph:
                para_text = ' '.join(current_paragraph)
                if para_text:
                    story.append(Paragraph(para_text, body_style))
                current_paragraph = []

            # Add page marker with styling
            story.append(Paragraph(line, marker_style))
            continue

        # Skip debug lines
        if line.startswith('[DEBUG]'):
            continue

        # Empty line indicates paragraph break
        if not line:
            if current_paragraph:
                para_text = ' '.join(current_paragraph)
                if para_text:
                    story.append(Paragraph(para_text, body_style))
                current_paragraph = []
            continue

        # Accumulate lines into paragraph
        current_paragraph.append(line)

    # Add final paragraph if any
    if current_paragraph:
        para_text = ' '.join(current_paragraph)
        if para_text:
            story.append(Paragraph(para_text, body_style))

    # Build PDF
    doc.build(story)


def pdf_to_text(pdf_path, debug=False, format_output=True):
    """
    Extract text from a PDF file with position-aware block extraction.

    Args:
        pdf_path (str): Path to the PDF file
        debug (bool): If True, print debug information about blocks
        format_output (bool): If True, apply Kindle-optimized formatting

    Returns:
        str: Extracted text from all pages
    """
    try:
        # Open the PDF file
        doc = fitz.open(pdf_path)

        # Extract text from all pages
        text = ""
        for page_num in range(len(doc)):
            page = doc[page_num]
            text += f"\n--- Page {page_num + 1} ---\n"

            # Get page dimensions
            page_rect = page.rect
            page_width = page_rect.width
            page_height = page_rect.height

            # Extract blocks with position data
            blocks = extract_blocks(page)

            if not blocks:
                continue

            # Classify blocks into header, footer, body, outliers
            classified = classify_blocks(blocks, page_height, page_width)

            if debug:
                text += f"\n[DEBUG] Page dimensions: {page_width:.1f} x {page_height:.1f}\n"
                text += f"[DEBUG] Headers: {len(classified['header'])}, "
                text += f"Body: {len(classified['body'])}, "
                text += f"Footers: {len(classified['footer'])}, "
                text += f"Outliers: {len(classified['outliers'])}\n"

            # Process body text with column detection
            body_blocks = classified['body']
            if body_blocks:
                # Detect columns in body text only
                column_assignments = detect_columns(body_blocks)
                # Sort body blocks in proper reading order
                sorted_body = sort_blocks_by_reading_order(body_blocks, column_assignments)

                if debug:
                    num_columns = len(set(column_assignments))
                    text += f"[DEBUG] Detected {num_columns} column(s) in body text\n\n"
            else:
                sorted_body = []

            # Output in reading order: headers → body → footers
            # Headers first
            for block in classified['header']:
                text += block.text + "\n"

            if classified['header'] and sorted_body:
                text += "\n"  # Separator between header and body

            # Body text (with proper column ordering)
            for block in sorted_body:
                text += block.text + "\n"

            if sorted_body and classified['footer']:
                text += "\n"  # Separator between body and footer

            # Footers last
            for block in classified['footer']:
                text += block.text + "\n"

            # Optionally include outliers in debug mode
            if debug and classified['outliers']:
                text += "\n[DEBUG] Outliers (likely page numbers/margin notes):\n"
                for block in classified['outliers']:
                    text += f"  {block.text}\n"

        doc.close()

        # Apply Kindle-optimized formatting if requested
        if format_output and not debug:
            text = format_for_kindle(text)

        return text

    except FileNotFoundError:
        print(f"Error: File '{pdf_path}' not found.", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error processing PDF: {str(e)}", file=sys.stderr)
        sys.exit(1)


def main():
    """Main entry point for the script."""
    if len(sys.argv) < 2:
        print("Usage: python pdf_to_text.py <path_to_pdf> [--debug]", file=sys.stderr)
        print("  --debug: Show debug information about block detection", file=sys.stderr)
        print("  Output: Creates <input>_kindle.pdf optimized for Kindle Paperwhite", file=sys.stderr)
        sys.exit(1)

    pdf_path = sys.argv[1]
    debug = "--debug" in sys.argv

    # Generate output filename: input.pdf -> input_kindle.pdf
    base_name = os.path.splitext(pdf_path)[0]
    output_path = f"{base_name}_kindle.pdf"

    # Extract metadata from filename
    title = os.path.basename(base_name).replace('_', ' ').replace('-', ' ')
    metadata = {'title': title}

    # Extract text from PDF
    print(f"Extracting text from: {pdf_path}")
    text = pdf_to_text(pdf_path, debug=debug, format_output=True)

    # If debug mode, print text to stdout for inspection
    if debug:
        print("\n" + "="*80)
        print("EXTRACTED TEXT:")
        print("="*80)
        print(text)
        print("="*80 + "\n")

    # Generate Kindle-optimized PDF
    print(f"Generating Kindle-optimized PDF: {output_path}")
    try:
        generate_kindle_pdf(text, output_path, metadata=metadata)
        print(f"✓ Successfully created: {output_path}")
    except Exception as e:
        print(f"Error generating PDF: {str(e)}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
