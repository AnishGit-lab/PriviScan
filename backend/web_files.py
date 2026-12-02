"""Bounded file decoding and non-public preview/sample helpers."""
from __future__ import annotations

import io
import math
import re
import warnings
from pathlib import Path

import fitz
from fastapi import HTTPException
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_DOWNLOAD_BYTES = 32 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
MAX_IMAGE_SIDE = 10_000
MAX_PDF_PAGES = 50
MAX_PDF_SIDE_POINTS = 2_000
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS


def safe_name(raw: str | None) -> str:
    raw = (raw or "document").replace("\\", "/").split("/")[-1]
    name = re.sub(r"[\x00-\x1f\x7f]", "", raw).strip().strip(".")
    return (name or "document")[:120]


def inspect_upload(path: Path) -> tuple[Path, str, dict]:
    """Sniff content; canonicalize image orientation and rotated PDF coordinates."""
    with path.open("rb") as stream:
        is_pdf = stream.read(1024).lstrip().startswith(b"%PDF-")
    if is_pdf:
        canonical = path.with_name("source.pdf")
        try:
            with fitz.open(path) as document:
                if document.needs_pass:
                    raise HTTPException(422, "Encrypted PDFs are not supported. Upload an unlocked PDF.")
                if not 1 <= len(document) <= MAX_PDF_PAGES:
                    raise HTTPException(422, f"PDFs must contain 1–{MAX_PDF_PAGES} pages.")
                page_sizes = []
                for page in document:
                    if max(page.rect.width, page.rect.height) > MAX_PDF_SIDE_POINTS:
                        raise HTTPException(422, "A PDF page is too large. Maximum page side is 2,000 PDF points.")
                    # OCR render coordinates and selectable-text coordinates must agree.
                    if page.rotation:
                        page.remove_rotation()
                    page_sizes.append({"width": round(page.rect.width, 2), "height": round(page.rect.height, 2)})
                document.save(canonical, garbage=4, deflate=True)
            return canonical, "PDF", {"page_count": len(page_sizes), "page_sizes": page_sizes,
                                       "coordinate_units": "pdf_points"}
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(422, "This PDF cannot be read. Try exporting it as a new, unlocked PDF.") from exc
    canonical = path.with_name("source.png")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(path) as image:
                if image.format not in {"PNG", "JPEG", "WEBP", "TIFF", "BMP"}:
                    raise HTTPException(415, "Unsupported image. Use PNG, JPG, WebP, TIFF, BMP, or PDF.")
                if getattr(image, "n_frames", 1) != 1:
                    raise HTTPException(422, "Animated or multipage images are not supported. Upload a single image or a PDF.")
                w, h = image.size
                if w * h > MAX_IMAGE_PIXELS or max(w, h) > MAX_IMAGE_SIDE:
                    raise HTTPException(422, "Image is too large. Limit: 25 megapixels and 10,000 pixels per side.")
                image = ImageOps.exif_transpose(image)
                # Composite alpha onto white rather than exposing hidden transparent pixels.
                rgba = image.convert("RGBA")
                background = Image.new("RGBA", rgba.size, "white")
                background.alpha_composite(rgba)
                rgb = background.convert("RGB")
                rgb.save(canonical, "PNG")
                w, h = rgb.size
        return canonical, "IMAGE", {"page_count": 1, "image_width": w, "image_height": h,
                                     "page_sizes": [{"width": w, "height": h}],
                                     "coordinate_units": "image_pixels"}
    except HTTPException:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise HTTPException(422, "Image is too large. Limit: 25 megapixels and 10,000 pixels per side.") from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(415, "This file is not a readable supported image or PDF.") from exc


def make_preview(source: Path, file_type: str) -> bytes:
    if file_type == "PDF":
        with fitz.open(source) as document:
            page = document[0]
            zoom = min(1.5, 1200 / max(page.rect.width, page.rect.height))
            return page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False).tobytes("png")
    with Image.open(source) as image:
        image.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        image.save(buffer, "PNG")
        return buffer.getvalue()


def generate_sample(destination: Path) -> None:
    """Machine-generated test document, not a real person's uploaded material."""
    with fitz.open() as document:
        page = document.new_page(width=595, height=842)
        lines = [
            "PriviScan — FICTIONAL SAMPLE", "All contact details below are invented for testing.",
            "Name: Avery Example", "Email: avery@example.com", "Phone: +1 202-555-0142",
            "Student ID: 2024-CS-0123", "Address: 123 Fictional Lane, Example City",
            "Password: DemoOnly!2026", "", "Never use these fictional values as real contact or login details.",
            "Review detections, choose a protection method, then download the result.",
        ]
        for index, line in enumerate(lines):
            page.insert_text((48, 66 + index * 35), line, fontsize=16 if index == 0 else 12)
        document.set_metadata({"title": "PriviScan fictional privacy demonstration"})
        document.save(destination, deflate=True)


def has_real_box(detection: dict) -> bool:
    if detection.get("box_kind") == "offset":
        return False
    candidates = detection.get("boxes") or [detection.get("box")]
    for box in candidates:
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        try:
            x0, y0, x1, y1 = map(float, box)
            if all(math.isfinite(n) for n in (x0, y0, x1, y1)) and x1 > x0 and y1 > y0:
                return True
        except (ValueError, TypeError):
            pass
    return False
