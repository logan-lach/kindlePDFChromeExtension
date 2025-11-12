#!/usr/bin/env python3
"""
Simple PDF to text converter using PyMuPDF (fitz).
Extracts raw text from a PDF file and prints it to stdout.
"""

import sys
import fitz  # PyMuPDF


def pdf_to_text(pdf_path):
    """
    Extract text from a PDF file.

    Args:
        pdf_path (str): Path to the PDF file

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
            text += page.get_text()

        doc.close()
        return text

    except FileNotFoundError:
        print(f"Error: File '{pdf_path}' not found.", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error processing PDF: {str(e)}", file=sys.stderr)
        sys.exit(1)


def main():
    """Main entry point for the script."""
    if len(sys.argv) != 2:
        print("Usage: python pdf_to_text.py <path_to_pdf>", file=sys.stderr)
        sys.exit(1)

    pdf_path = sys.argv[1]
    text = pdf_to_text(pdf_path)
    print(text)


if __name__ == "__main__":
    main()
