# extracts texts from handwritten PDFs using OCR
import os
from pathlib import Path
from pdf2image import convert_from_path
import pytesseract
from PIL import Image

# Optional: point to Tesseract binary if not on PATH
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

def extract_text_from_pdf(pdf_path, dpi=300, lang="eng", poppler_path=None):
    """
    Extract text from a handwritten or scanned PDF using OCR.
    Returns a single string of all recognized text.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    # Convert PDF pages to images
    pages = convert_from_path(pdf_path, dpi=dpi, poppler_path=poppler_path)

    all_text = []
    for idx, page in enumerate(pages):
        # Convert to grayscale (better OCR for handwriting sometimes)
        gray_page = page.convert("L")
        # Run Tesseract OCR
        text = pytesseract.image_to_string(gray_page, lang=lang, config="--psm 6")
        all_text.append(text)
        print(f"[DEBUG] OCR page {idx+1}/{len(pages)} done.")

    return "\n\n".join(all_text)

def extract_to_txt(pdf_path, output_dir="outputs/ocr_text", poppler_path=None):
    """
    Extract text from PDF and save to a .txt file in output_dir.
    """
    pdf_path = Path(pdf_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    text = extract_text_from_pdf(pdf_path, poppler_path=poppler_path)
    output_file = output_dir / (pdf_path.stem + ".txt")

    with open(output_file, "w", encoding="utf-8") as f:
        f.write(text)

    print(f"OCR text saved to {output_file}")
    return output_file

if __name__ == "__main__":
    # Example usage
    pdf_path = "C:/Users/sammi/CS182-autotext/data/lecture_6/lecture_6_notes.pdf"  # change to your PDF path
    poppler_path = "C:/Users/sammi/poppler-24.08.0/poppler-24.08.0/Library/bin"
    pages = convert_from_path(pdf_path, dpi=300, poppler_path=poppler_path)

    extract_to_txt(pdf_path, poppler_path=poppler_path)