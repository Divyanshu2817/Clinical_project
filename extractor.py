"""Extract raw text from uploaded PDF or image medical reports."""
from __future__ import annotations
import io
from typing import Union

import pdfplumber
import pytesseract
from PIL import Image
from pdf2image import convert_from_bytes


def extract_from_image(file_bytes: bytes) -> str:
    image = Image.open(io.BytesIO(file_bytes))
    return pytesseract.image_to_string(image)


def extract_from_pdf(file_bytes: bytes) -> str:
    text_parts: list[str] = []
    # 1) Try native text extraction
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text() or ""
            text_parts.append(page_text)
    joined = "\n".join(text_parts).strip()

    # 2) Fallback to OCR if the PDF is scanned
    if len(joined) < 40:
        text_parts = []
        images = convert_from_bytes(file_bytes, dpi=250)
        for img in images:
            text_parts.append(pytesseract.image_to_string(img))
        joined = "\n".join(text_parts).strip()
    return joined


def extract_text(filename: str, file_bytes: bytes) -> str:
    name = filename.lower()
    if name.endswith(".pdf"):
        return extract_from_pdf(file_bytes)
    if name.endswith((".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp")):
        return extract_from_image(file_bytes)
    raise ValueError("Unsupported file type. Upload PDF or image.")
