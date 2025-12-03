#!/usr/bin/env python3
"""
PDF to Kindle converter with column detection using PyMuPDF (fitz).
Extracts text from PDF files, maintains proper reading order across columns,
and generates a Kindle-optimized PDF with larger text and better spacing.
"""

import sys
import os
import re
import io
import fitz  # PyMuPDF
from PIL import Image as PILImage

# Import Nougat pipeline modules (commented out - not needed for PyMuPDF extraction)
# import nougat_processor
import claude_formatter
import figure_matcher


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


class ImageBlock(TextBlock):
    """Represents an image block with extraction data."""

    def __init__(self, x0, y0, x1, y1, xref, block_type=1):
        super().__init__(x0, y0, x1, y1, "", block_type)
        self.xref = xref  # PyMuPDF image reference number
        self.image_data = None  # Will store extracted/optimized image bytes
        self.caption = None  # Will store associated caption text
        self.image_type = None  # 'figure', 'equation', or 'other'

    def extract_image(self, doc):
        """
        Extract image from PDF at original quality.

        Args:
            doc: PyMuPDF document object

        Returns:
            dict: Image data dictionary with 'image' (bytes), 'ext' (format), dimensions
        """
        try:
            img_dict = doc.extract_image(self.xref)
            self.image_data = img_dict["image"]
            return img_dict
        except Exception as e:
            print(f"Warning: Failed to extract image {self.xref}: {e}")
            return None

    def __repr__(self):
        img_type = self.image_type or 'unknown'
        return f"ImageBlock(x={self.x0:.1f}-{self.x1:.1f}, y={self.y0:.1f}-{self.y1:.1f}, type={img_type})"


def extract_blocks(page):
    """
    Extract both text and image blocks with position data from a PDF page.

    Args:
        page: PyMuPDF page object

    Returns:
        list: List of TextBlock and ImageBlock objects with position information
    """
    blocks = []

    # Use get_text("dict") for richer metadata including images
    page_dict = page.get_text("dict")

    # Also get image list to map xref numbers
    image_list = page.get_images()
    image_xrefs = {img[7]: img[0] for img in image_list}  # bbox hash -> xref mapping

    for block in page_dict["blocks"]:
        bbox = block["bbox"]  # (x0, y0, x1, y1)

        if block["type"] == 0:  # Text block
            # Extract text from lines and spans
            text_parts = []
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    text_parts.append(span.get("text", ""))

            text = " ".join(text_parts)
            if text.strip():
                blocks.append(TextBlock(
                    bbox[0], bbox[1], bbox[2], bbox[3],
                    text, block_type=0
                ))

        elif block["type"] == 1:  # Image block
            # Get image xref from the block's image reference
            xref = block.get("image", None)
            if xref is not None:
                blocks.append(ImageBlock(
                    bbox[0], bbox[1], bbox[2], bbox[3],
                    xref, block_type=1
                ))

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


def is_likely_figure(img_block, page_width, page_height):
    """
    Determine if an image block is likely a figure (vs decorative element).

    Args:
        img_block (ImageBlock): Image block to evaluate
        page_width (float): Width of the page
        page_height (float): Height of the page

    Returns:
        bool: True if likely a figure, False otherwise
    """
    # Size filters
    min_size = 50  # pixels - too small likely icon/decoration
    if img_block.width < min_size or img_block.height < min_size:
        return False

    # Aspect ratio filter - extreme ratios likely banners/decorations
    aspect_ratio = img_block.width / img_block.height if img_block.height > 0 else 0
    if aspect_ratio > 5 or aspect_ratio < 0.2:
        return False

    # Relative size filter - must be at least 2% of page area
    area_ratio = (img_block.width * img_block.height) / (page_width * page_height)
    if area_ratio < 0.02:
        return False

    # Position filter - avoid header/footer regions (top/bottom 10%)
    center_y = img_block.center_y
    if center_y < page_height * 0.1 or center_y > page_height * 0.9:
        return False

    return True


def is_likely_equation(img_block, text_blocks):
    """
    Determine if an image block is likely an equation.

    Equations tend to be:
    - Wide and short (high aspect ratio)
    - Positioned inline with text
    - Relatively small in height

    Args:
        img_block (ImageBlock): Image block to evaluate
        text_blocks (list): List of text blocks for context

    Returns:
        bool: True if likely an equation, False otherwise
    """
    # Equations tend to be wide and short
    aspect_ratio = img_block.width / img_block.height if img_block.height > 0 else 0
    if not (1.5 < aspect_ratio < 10):
        return False

    # Equations are usually not very tall (inline with text)
    if img_block.height > 100:  # Tall images likely figures, not equations
        return False

    # Check if positioned inline with text (similar y-position to nearby text)
    for text_block in text_blocks:
        # Check vertical alignment - within 20 pixels suggests inline
        if abs(text_block.center_y - img_block.center_y) < 20:
            return True

    # If aspect ratio is extreme (very wide), still might be equation
    if aspect_ratio > 4:
        return True

    return False


def find_caption_for_image(img_block, text_blocks, search_distance=80):
    """
    Search for a caption near an image block.

    Captions typically appear below (or sometimes above) figures and start
    with keywords like "Figure", "Fig.", "Table", "Equation", etc.

    Args:
        img_block (ImageBlock): Image block to find caption for
        text_blocks (list[TextBlock]): List of text blocks to search
        search_distance (float): Maximum distance in pixels to search

    Returns:
        str or None: Caption text if found, None otherwise
    """
    caption_keywords = ['Figure', 'Fig.', 'Fig', 'TABLE', 'Table', 'Equation', 'Eq.']

    candidates = []

    for text_block in text_blocks:
        # Calculate vertical distance (below or above image)
        # Positive means text is below image
        vertical_dist = text_block.y0 - img_block.y1

        # Also check if above (negative distance)
        if vertical_dist < -search_distance:
            continue  # Too far above
        if vertical_dist > search_distance:
            continue  # Too far below

        # Check horizontal alignment - caption should overlap or be close
        horizontal_overlap = min(img_block.x1, text_block.x1) - max(img_block.x0, text_block.x0)
        if horizontal_overlap < 0 and abs(horizontal_overlap) > 50:
            continue  # Too far horizontally

        # Check for caption keywords
        text = text_block.text.strip()
        for keyword in caption_keywords:
            if text.startswith(keyword):
                candidates.append((abs(vertical_dist), text_block.text))
                break

    # Return the closest caption if any found
    if candidates:
        candidates.sort(key=lambda x: x[0])  # Sort by distance
        return candidates[0][1]

    return None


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


def process_image_for_kindle(img_bytes, img_ext, is_equation=False, max_width_px=1200):
    """
    Process image for Kindle display using k2pdfopt philosophy:
    - Preserve quality (minimal compression)
    - Scale to fit Kindle screen width
    - Use high quality for equations

    Args:
        img_bytes (bytes): Image data
        img_ext (str): Image format extension ('png', 'jpeg', etc.)
        is_equation (bool): True if this is an equation (use higher quality)
        max_width_px (int): Maximum width in pixels (default 1200 for 4" width at 300dpi)

    Returns:
        bytes: Processed image data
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
        if img_ext.lower() in ['jpeg', 'jpg']:
            # High quality JPEG (85% for figures, 90% for equations)
            quality = 90 if is_equation else 85
            img.save(output, format='JPEG', quality=quality, optimize=True)
        else:
            # PNG for diagrams/equations - preserves crisp lines
            img.save(output, format='PNG', optimize=True)

        return output.getvalue()
    except Exception as e:
        print(f"Warning: Failed to process image: {e}")
        return img_bytes  # Return original if processing fails


def generate_kindle_pdf(elements, output_path, metadata=None):
    """
    Generate a Kindle-optimized PDF from extracted text and images.

    Args:
        elements (list): List of tuples ('text', text_str) or ('image', img_data_dict)
        output_path (str): Path to save the output PDF
        metadata (dict): Optional metadata (title, author, subject)
    """
    from reportlab.lib.pagesizes import inch
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.enums import TA_CENTER
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, KeepTogether
    from reportlab.lib.units import inch

    # Page setup for Kindle Paperwhite (4.5" x 6.5")
    page_width = 4.5 * inch
    page_height = 6.5 * inch
    margin = 0.4 * inch
    available_width = page_width - (2 * margin)  # 3.7 inches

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

    # Caption style - italic, centered, smaller
    caption_style = ParagraphStyle(
        'FigureCaption',
        parent=styles['Normal'],
        fontName='Times-Italic',
        fontSize=11,
        leading=14,
        spaceBefore=6,
        spaceAfter=12,
        alignment=TA_CENTER,
    )

    # Build content
    story = []

    for elem_type, elem_data in elements:
        if elem_type == 'text':
            # Parse text into paragraphs
            lines = elem_data.split('\n')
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

        elif elem_type == 'image':
            # Add image with optional caption
            img_bytes = elem_data['bytes']
            caption = elem_data.get('caption', None)
            img_type = elem_data.get('type', 'figure')

            # Create image object with aspect ratio preservation
            img_buffer = io.BytesIO(img_bytes)
            img = Image(img_buffer)

            # Get image dimensions
            img_width, img_height = img.imageWidth, img.imageHeight

            # Scale to fit available width while preserving aspect ratio
            if img_width > 0:
                aspect = img_height / img_width
                # For equations, use slightly smaller width to inline better
                if img_type == 'equation':
                    target_width = min(available_width * 0.9, img_width)
                else:
                    target_width = available_width

                img.drawWidth = target_width
                img.drawHeight = target_width * aspect
            else:
                img.drawWidth = available_width
                img.drawHeight = 100  # fallback

            # Build figure package with spacing and optional caption
            fig_elements = [Spacer(1, 0.15 * inch), img]

            if caption:
                fig_elements.append(Spacer(1, 0.08 * inch))
                fig_elements.append(Paragraph(caption, caption_style))

            fig_elements.append(Spacer(1, 0.15 * inch))

            # Keep figure and caption together
            story.append(KeepTogether(fig_elements))

    # Build PDF
    doc.build(story)


def process_pdf_to_kindle(pdf_path, output_path, debug=False):
    """
    Process PDF using Nougat + Claude API pipeline.
    
    Args:
        pdf_path: Path to input PDF
        output_path: Path to output Kindle PDF
        debug: Enable debug output
    """
    
    print(f"\n{'='*80}")
    print("NOUGAT + CLAUDE API PIPELINE")
    print(f"{'='*80}\n")
    
    # Step 1: Process with Nougat
    print("Step 1/5: Processing PDF with Nougat...")
    try:
        nougat_data = nougat_processor.process_pdf_with_nougat(pdf_path)
        print(f"  ✓ Extracted {len(nougat_data['text'])} characters")
        print(f"  ✓ Found {len(nougat_data['figures'])} figures")
    except Exception as e:
        print(f"  ✗ Nougat processing failed: {e}")
        if debug:
            import traceback
            traceback.print_exc()
        sys.exit(1)
    
    # Step 2: Insert figure markers
    print("\nStep 2/5: Inserting figure markers...")
    try:
        text_with_markers, marker_map = claude_formatter.insert_figure_markers(
            nougat_data['text'],
            nougat_data['figures']
        )
        print(f"  ✓ Inserted {len(marker_map)} figure markers")
    except Exception as e:
        print(f"  ✗ Marker insertion failed: {e}")
        if debug:
            import traceback
            traceback.print_exc()
        sys.exit(1)
    
    # Step 3: Format with Claude API
    print("\nStep 3/5: Reformatting text with Claude API...")
    print("  (This may take a minute for long documents)")
    try:
        formatted_text = claude_formatter.format_text_for_kindle(text_with_markers)
        print(f"  ✓ Text reformatted ({len(formatted_text)} characters)")
    except Exception as e:
        print(f"  ✗ Claude API formatting failed: {e}")
        print("\n  Make sure ANTHROPIC_API_KEY is set in your environment")
        print("  You can set it with: export ANTHROPIC_API_KEY=your_key_here")
        if debug:
            import traceback
            traceback.print_exc()
        sys.exit(1)
    
    # Step 4: Match figures to markers
    print("\nStep 4/5: Matching figures to markers...")
    try:
        matched_figures = figure_matcher.match_figures_to_markers(
            formatted_text,
            nougat_data['figures']
        )
        print(f"  ✓ Matched {len(matched_figures)} figures")
    except Exception as e:
        print(f"  ✗ Figure matching failed: {e}")
        if debug:
            import traceback
            traceback.print_exc()
        sys.exit(1)
    
    # Step 5: Generate PDF
    print("\nStep 5/5: Generating Kindle-optimized PDF...")
    try:
        # Extract metadata from filename
        title = os.path.basename(os.path.splitext(pdf_path)[0]).replace('_', ' ').replace('-', ' ')
        metadata = {'title': title}
        
        figure_matcher.generate_kindle_pdf_with_figures(
            formatted_text,
            matched_figures,
            output_path,
            metadata
        )
        print(f"  ✓ PDF generated: {output_path}")
    except Exception as e:
        print(f"  ✗ PDF generation failed: {e}")
        if debug:
            import traceback
            traceback.print_exc()
        sys.exit(1)
    
    print(f"\n{'='*80}")
    print("PIPELINE COMPLETE")
    print(f"{'='*80}\n")


def pdf_to_text(pdf_path, debug=False, format_output=True):
    """
    Extract text and images from a PDF file with position-aware block extraction.

    Args:
        pdf_path (str): Path to the PDF file
        debug (bool): If True, print debug information about blocks
        format_output (bool): If True, apply Kindle-optimized formatting

    Returns:
        list: List of tuples ('text', text_str) or ('image', img_data_dict)
    """
    try:
        # Open the PDF file
        doc = fitz.open(pdf_path)

        # Collect elements (text and images) for PDF generation
        elements = []
        debug_text = ""  # Separate debug output

        for page_num in range(len(doc)):
            page = doc[page_num]
            page_marker = f"\n--- Page {page_num + 1} ---\n"

            # Get page dimensions
            page_rect = page.rect
            page_width = page_rect.width
            page_height = page_rect.height

            # Extract blocks with position data (includes text and images)
            all_blocks = extract_blocks(page)

            if not all_blocks:
                elements.append(('text', page_marker))
                continue

            # Separate text blocks and image blocks
            text_blocks = [b for b in all_blocks if isinstance(b, TextBlock) and not isinstance(b, ImageBlock)]
            image_blocks = [b for b in all_blocks if isinstance(b, ImageBlock)]

            # Classify text blocks into header, footer, body, outliers
            classified = classify_blocks(text_blocks, page_height, page_width)

            if debug:
                debug_text += f"\n[DEBUG] Page {page_num + 1} dimensions: {page_width:.1f} x {page_height:.1f}\n"
                debug_text += f"[DEBUG] Headers: {len(classified['header'])}, "
                debug_text += f"Body: {len(classified['body'])}, "
                debug_text += f"Footers: {len(classified['footer'])}, "
                debug_text += f"Outliers: {len(classified['outliers'])}\n"
                debug_text += f"[DEBUG] Images found: {len(image_blocks)}\n"

            # Process and classify images
            figures_and_equations = []
            for img_block in image_blocks:
                # Check if it's a likely figure
                if is_likely_figure(img_block, page_width, page_height):
                    # Classify as equation or figure
                    if is_likely_equation(img_block, text_blocks):
                        img_block.image_type = 'equation'
                    else:
                        img_block.image_type = 'figure'

                    # Find caption
                    img_block.caption = find_caption_for_image(img_block, text_blocks)

                    # Extract image data
                    img_dict = img_block.extract_image(doc)
                    if img_dict:
                        # Process image for Kindle
                        is_eq = (img_block.image_type == 'equation')
                        processed_img = process_image_for_kindle(
                            img_dict['image'],
                            img_dict['ext'],
                            is_equation=is_eq
                        )

                        img_block.image_data = processed_img
                        figures_and_equations.append(img_block)

                        if debug:
                            debug_text += f"[DEBUG]   - {img_block.image_type}: {img_block.width:.1f}x{img_block.height:.1f} "
                            if img_block.caption:
                                debug_text += f"Caption: {img_block.caption[:50]}...\n"
                            else:
                                debug_text += "No caption\n"

            # Process body text with column detection
            body_blocks = classified['body']
            if body_blocks:
                # Detect columns in body text only
                column_assignments = detect_columns(body_blocks)
                # Sort body blocks in proper reading order
                sorted_body = sort_blocks_by_reading_order(body_blocks, column_assignments)

                if debug:
                    num_columns = len(set(column_assignments))
                    debug_text += f"[DEBUG] Detected {num_columns} column(s) in body text\n\n"
            else:
                sorted_body = []

            # Combine text and images in reading order
            page_text = page_marker

            # Headers first
            for block in classified['header']:
                page_text += block.text + "\n"

            if classified['header'] and (sorted_body or figures_and_equations):
                page_text += "\n"

            # Merge body text and images by position
            all_content = sorted_body + figures_and_equations
            all_content.sort(key=lambda b: (b.y0, b.x0))  # Sort by position

            current_text = ""
            for block in all_content:
                if isinstance(block, ImageBlock):
                    # Flush accumulated text before image
                    if current_text.strip():
                        elements.append(('text', current_text))
                        current_text = ""

                    # Add image element
                    elements.append(('image', {
                        'bytes': block.image_data,
                        'caption': block.caption,
                        'type': block.image_type
                    }))
                else:
                    # Accumulate text
                    current_text += block.text + "\n"

            # Flush remaining text
            if current_text.strip():
                page_text += current_text

            # Add footers
            if sorted_body and classified['footer']:
                page_text += "\n"
            for block in classified['footer']:
                page_text += block.text + "\n"

            # Add page text if any
            if page_text.strip():
                elements.append(('text', page_text))

            # Optionally include outliers in debug mode
            if debug and classified['outliers']:
                debug_text += "\n[DEBUG] Outliers (likely page numbers/margin notes):\n"
                for block in classified['outliers']:
                    debug_text += f"  {block.text}\n"

        doc.close()

        # Print debug info if requested
        if debug:
            print(debug_text)

        # Apply Kindle-optimized formatting to text elements if requested
        if format_output and not debug:
            formatted_elements = []
            for elem_type, elem_data in elements:
                if elem_type == 'text':
                    formatted_elements.append(('text', format_for_kindle(elem_data)))
                else:
                    formatted_elements.append((elem_type, elem_data))
            return formatted_elements

        return elements

    except FileNotFoundError:
        print(f"Error: File '{pdf_path}' not found.", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error processing PDF: {str(e)}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


def main():
    """Main entry point for the script."""
    if len(sys.argv) < 2:
        print("Usage: python pdf_to_text.py <path_to_pdf> [--debug]", file=sys.stderr)
        print("  --debug: Show debug information about processing pipeline", file=sys.stderr)
        print("  Output: Creates <input>_kindle.pdf optimized for Kindle Paperwhite", file=sys.stderr)
        sys.exit(1)

    pdf_path = sys.argv[1]
    debug = "--debug" in sys.argv

    # Generate output filename: input.pdf -> input_kindle.pdf
    base_name = os.path.splitext(pdf_path)[0]
    output_path = f"{base_name}_kindle.pdf"
    
    # Process with Nougat + Claude API pipeline
    process_pdf_to_kindle(pdf_path, output_path, debug)


if __name__ == "__main__":
    main()
