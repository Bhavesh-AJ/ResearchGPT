"""PDF ingestion with text extraction + OCR fallback for scanned PDFs."""
from __future__ import annotations
import pytesseract

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
from dataclasses import dataclass
from pathlib import Path
import logging
import re
from typing import BinaryIO

import fitz  # PyMuPDF

logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class PageText:
    source_id:   str
    page_number: int
    text:        str

def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"-\s*\n\s*", "", text)
    text = re.sub(r"\s*\n\s*", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def _ocr_page(page: fitz.Page) -> str:
    """Render page to image and run Tesseract OCR on it."""
    try:
        import pytesseract
        from PIL import Image
        import io

        # Point to Tesseract binary on Windows
        pytesseract.pytesseract.tesseract_cmd = (
            r"C:\Program Files\Tesseract-OCR\tesseract.exe"
        )

        mat  = fitz.Matrix(2.0, 2.0)  # 2x zoom for better OCR accuracy
        pix  = page.get_pixmap(matrix=mat, colorspace=fitz.csRGB)
        img  = Image.open(io.BytesIO(pix.tobytes("png")))
        text = pytesseract.image_to_string(img, lang="eng")
        return clean_text(text)
    except ImportError:
        raise RuntimeError(
            "OCR failed: install pytesseract and Pillow (`pip install pytesseract pillow`) "
            "and install Tesseract from https://github.com/UB-Mannheim/tesseract/wiki"
        )
    except Exception as exc:
        logger.warning("OCR failed on page: %s", exc)
        return ""

def extract_text_from_pdf(
    file: BinaryIO | bytes | str | Path,
    source_id: str | None = None,
) -> list[PageText]:
    try:
        if isinstance(file, (str, Path)):
            doc = fitz.open(str(file))
            resolved_source = source_id or Path(file).name
        else:
            pdf_bytes = file if isinstance(file, bytes) else file.read()
            doc = fitz.open(stream=pdf_bytes, filetype="pdf")
            resolved_source = source_id or "uploaded.pdf"
    except Exception as exc:
        raise ValueError(f"Unable to open PDF: {exc}") from exc

    pages: list[PageText] = []
    ocr_used = False

    try:
        for idx, page in enumerate(doc, start=1):
            text = clean_text(page.get_text("text"))

            # If page has no selectable text, fall back to OCR
            if not text or len(text.strip()) < 20:
                logger.info("Page %d has no text — running OCR…", idx)
                text = _ocr_page(page)
                ocr_used = True

            if text:
                pages.append(PageText(
                    source_id=resolved_source,
                    page_number=idx,
                    text=text,
                ))
    finally:
        doc.close()

    if not pages:
        raise ValueError(
            "No text could be extracted even with OCR. "
            "Check that Tesseract is installed correctly."
        )

    if ocr_used:
        logger.info("OCR was used for one or more pages in %s", resolved_source)

    logger.info("Extracted %d pages from %s", len(pages), resolved_source)
    return pages

def combine_pages(pages: list[PageText], max_chars: int | None = None) -> str:
    parts = [f"[{p.source_id}, page {p.page_number}]\n{p.text}" for p in pages]
    combined = "\n\n".join(parts)
    return combined[:max_chars] if max_chars else combined