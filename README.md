# Kindle PDF Converter

A Python project to convert arXiv PDFs into more readable formats optimized for 6-inch Kindle screens.

## Problem

Standard PDF files don't display well on Kindle devices due to:
- Small 6-inch screen size
- Multi-column layouts that don't reflow
- Text sizing not optimized for e-readers

## Solution

This tool will parse PDF files, extract their content, and reformat it for optimal Kindle reading.

## Current Status

Initial scaffolding phase: basic PDF text extraction using PyMuPDF (fitz library).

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

## Usage

Run the conversion script with a PDF file path:
```bash
python pdf_to_text.py /path/to/your/document.pdf
```

This will extract and print all text from the PDF to stdout.

## Next Steps

- Analyze raw text output to understand PDF structure
- Implement text formatting optimizations for Kindle
- Handle multi-column layouts
- Adjust font sizes and line spacing
- Deploy as Google Cloud Function
- Create Chrome extension interface

## Technologies

- Python 3.14
- PyMuPDF (fitz) for PDF parsing
- Future: Google Cloud Functions for deployment
