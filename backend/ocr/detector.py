"""Lightweight web deployment adapter for the original PriviScan OCR contract.

Tesseract replaces PaddleOCR explicitly; no neural OCR models are downloaded.
The original detector classifies complete OCR lines, so words are grouped by
Tesseract block/paragraph/line. Boxes are [left, top, right, bottom] in ORIGINAL
image pixels, confidence is the word-length-weighted mean in [0, 1].
"""
from __future__ import annotations

import os
import time
from collections import OrderedDict
from typing import Any

from PIL import Image
import pytesseract

OCR_MAX_SIDE = int(os.environ.get("PRIVISCAN_OCR_MAX_SIDE", "3200"))
LAST_TIMINGS: dict[str, Any] = {}


def extract_text(image_path: str) -> list[dict[str, Any]]:
    started = time.perf_counter()
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    width, height = image.size
    scale = min(1.0, OCR_MAX_SIDE / max(width, height)) if OCR_MAX_SIDE > 0 else 1.0
    if scale < 1:
        image = image.resize((round(width * scale), round(height * scale)), Image.Resampling.LANCZOS)
    # Use actual rounded dimensions, not the nominal scale, for exact mapping.
    sx, sy = width / image.width, height / image.height
    data = pytesseract.image_to_data(
        image, lang="eng", config="--psm 3", output_type=pytesseract.Output.DICT,
        timeout=60,
    )
    lines: OrderedDict[tuple, list] = OrderedDict()
    for index, raw in enumerate(data["text"]):
        text = str(raw).strip()
        confidence = float(data["conf"][index])
        if not text or confidence < 0:
            continue
        key = tuple(data[k][index] for k in ("block_num", "par_num", "line_num"))
        x, y, w, h = (int(data[k][index]) for k in ("left", "top", "width", "height"))
        lines.setdefault(key, []).append((text, confidence, x, y, x + w, y + h))
    output = []
    for words in lines.values():
        weight = sum(len(word[0]) for word in words)
        output.append({
            "text": " ".join(word[0] for word in words),
            "confidence": round(sum(word[1] * len(word[0]) for word in words) / weight / 100, 4),
            "box": [max(0, round(min(w[2] for w in words) * sx) - 1),
                    max(0, round(min(w[3] for w in words) * sy) - 1),
                    min(width, round(max(w[4] for w in words) * sx) + 1),
                    min(height, round(max(w[5] for w in words) * sy) + 1)],
        })
    LAST_TIMINGS.clear()
    LAST_TIMINGS.update(engine="tesseract", total=round(time.perf_counter() - started, 3),
                        lines=len(output), original_size=[width, height],
                        size_sent_to_model=list(image.size))
    return output


def warm_up() -> None:
    pytesseract.get_tesseract_version()


def get_full_text(ocr_results: list[dict]) -> str:
    return "\n".join(item["text"] for item in ocr_results if item.get("text"))
