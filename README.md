# Kindle PDF Converter

A Python project to convert arXiv PDFs into more readable formats optimized for 6-inch Kindle screens.

## Problem

Standard PDF files don't display well on Kindle devices due to:
- Small 6-inch screen size
- Multi-column layouts that don't reflow
- Text sizing not optimized for e-readers

## Solution

This tool leverages Meta's Nougat for intelligent figure extraction and Claude API for text reformatting:
- **Nougat**: Vision transformer model trained on academic documents, accurately extracts figures, tables, and equations
- **Claude API**: Intelligently reformats text for 6" display while preserving all content
- **Smart Assembly**: Matches extracted figures to text and generates optimized PDF

## Current Status

**Nougat + Claude API pipeline fully implemented!** The tool now:
- Uses Meta's Nougat for intelligent document understanding
- Leverages Claude 4.5 Sonnet for text reformatting
- Intelligently extracts and matches figures, tables, and equations
- Generates Kindle-optimized PDFs with:
  - 13pt font (larger and more readable)
  - 1.7× line spacing for comfortable reading
  - Generous paragraph spacing (18pt between paragraphs)
  - Custom page size (4.5" × 6.5") with proper margins

## Setup

1. Create and activate virtual environment:
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Set up Anthropic API key:
```bash
# Copy the example env file
cp .env.example .env

# Edit .env and add your API key
# Get your key from: https://console.anthropic.com/
ANTHROPIC_API_KEY=your_api_key_here
```

4. Verify Nougat installation:
```bash
nougat --help
```

## Usage

Convert a PDF to Kindle-optimized format:
```bash
python pdf_to_text.py /path/to/your/document.pdf
```

This creates `document_kindle.pdf` in the same directory as the input file.

**Note**: First run will download Nougat model weights (~500MB). Requires `ANTHROPIC_API_KEY` in environment.

### Example
```bash
python pdf_to_text.py paper.pdf
# Creates: paper_kindle.pdf
```

### Debug Mode
See detailed information about processing:
```bash
python pdf_to_text.py /path/to/your/document.pdf --debug
```

### Transfer to Kindle
Once the `_kindle.pdf` file is generated, transfer it to your Kindle via:
- USB cable (drag and drop to Documents folder)
- Email to your Kindle address
- Send to Kindle app


- Automatically detects single, double, and multi-column layouts
- Uses gap-based analysis to identify column boundaries
- Handles varying column widths

### 2. Reading Order Reconstruction
- Maintains proper left-to-right, top-to-bottom reading flow
- Sorts text blocks within columns correctly
- Handles mixed layouts (some pages with columns, others without)

### 3. Smart Text Classification
- Separates headers (titles, authors) from body text
- Identifies footers (page numbers, citations)
- Filters out margin notes and page numbers
- Processes each section in logical order

### 4. Kindle-Optimized PDF Generation
- Rejoins hyphenated words split across lines
- Removes excessive whitespace
- Combines fragmented paragraphs
- Maintains paragraph breaks for readability
- Generates PDF with:
  - 13pt serif font for better readability
  - 1.7× line spacing (generous leading)
  - 18pt spacing between paragraphs
  - Custom 4.5" × 6.5" page size for Kindle Paperwhite
  - Proper margins (0.4" all sides)
  - Embedded metadata (title from filename)

## How It Works

1. **Block Extraction**: Uses PyMuPDF to extract text blocks with position data (x, y coordinates)
2. **Classification**: Separates blocks into headers, footers, body text, and outliers based on position
3. **Column Detection**: Analyzes horizontal gaps between blocks to identify column boundaries
4. **Reading Order**: Sorts blocks by column (left-to-right) and position within column (top-to-bottom)
5. **Text Formatting**: Applies text cleanup and paragraph reconstruction
6. **PDF Generation**: Uses ReportLab to create a new PDF with Kindle-optimized layout, font size, and spacing

## Next Steps

- ✅ ~~Analyze raw text output to understand PDF structure~~
- ✅ ~~Implement text formatting optimizations for Kindle~~
- ✅ ~~Handle multi-column layouts~~
- ✅ ~~Generate Kindle-optimized PDF with larger text and better spacing~~
- ✅ ~~Add support for figures and equations (image extraction/placeholders)~~
- ✅ ~~Integrate Nougat for intelligent figure extraction~~
- ✅ ~~Integrate Claude API for text reformatting~~
- Test Nougat pipeline with various academic papers
- Add configuration options for different Kindle models
- Performance optimization for large documents
- Deploy as Google Cloud Function
- Create Chrome extension interface

## Technologies

- Python 3.14
- Meta's Nougat OCR for intelligent document understanding
- Anthropic Claude 4.5 Sonnet for text reformatting
- PyMuPDF for image extraction
- ReportLab for PDF generation
- Future: Google Cloud Functions for deployment
