"""Backend regression tests. All documents are fictional and generated in memory."""
from __future__ import annotations

import io
import json
import time
from pathlib import Path

import cv2
import fitz
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import scanner_api as api
from backend.ocr.detector import extract_text
from backend.risk.scoring import calculate_document_risk
from backend.web_files import inspect_upload

METHODS = ["blur", "blackout", "star", "hashtag", "random_alphabet"]


def fictional_pdf(*, scanned=False, rotate=False, repeated=False) -> bytes:
    with fitz.open() as document:
        page = document.new_page(width=700, height=650)
        for index, line in enumerate([
            "FICTIONAL TEST DOCUMENT", "Name: Avery Example", "Email: avery@example.com",
            "Phone: +1 202-555-0142", "Student ID: 2024-CS-0123", "Password: DemoOnly!2026",
            "This synthetic example contains no real personal information.",
        ]):
            page.insert_text((55, 65 + index * 50), line, fontsize=20)
        if repeated:
            page.insert_text((55, 465), "Email: avery@example.com", fontsize=20)
        document.set_metadata({"author": "PRIVATE-METADATA-DO-NOT-RETAIN"})
        document.embfile_add("private.txt", b"PRIVATE-ATTACHMENT-DO-NOT-RETAIN")
        if rotate:
            page.set_rotation(90)
        if not scanned:
            return document.tobytes()
        pixmap = page.get_pixmap(matrix=fitz.Matrix(1.6, 1.6), alpha=False)
        with fitz.open() as output:
            image_page = output.new_page(width=page.rect.width, height=page.rect.height)
            image_page.insert_image(image_page.rect, stream=pixmap.tobytes("png"))
            return output.tobytes()


def fictional_image() -> bytes:
    with fitz.open(stream=fictional_pdf(), filetype="pdf") as document:
        return document[0].get_pixmap(matrix=fitz.Matrix(1.6, 1.6), alpha=False).tobytes("png")


@pytest.fixture
def client(monkeypatch):
    # Local TestClient does not go through the authenticated loopback proxy.
    monkeypatch.delenv("PRIVISCAN_INTERNAL_KEY", raising=False)
    monkeypatch.delenv("PRIVISCAN_PARENT_PID", raising=False)
    with TestClient(api.app, raise_server_exceptions=False) as client:
        yield client


def upload(client, data: bytes, name="fictional.pdf") -> dict:
    response = client.post("/api/scanner/analyze", files={"file": (name, data)})
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["source_filename"] != name
    assert len(result["source_filename"]) == 43
    assert "/home/" not in response.text and "/tmp/" not in response.text
    assert result["engine"]["ocr_adapter"] == "tesseract"
    return result


def export(client, source, method, mode="automatic", selected=None):
    return client.post("/api/scanner/protect", data={
        "source_filename": source, "mode": mode, "method": method,
        "selected_indices": json.dumps(selected or []),
    })


def test_status_and_fictional_sample(client):
    response = client.get("/api/scanner/status")
    assert response.status_code == 200 and response.json()["ready"]
    assert response.json()["engine"]["gliner_active"] is False
    assert response.json()["limits"]["pdf_pages"] == 50
    assert "httponly" in response.headers["set-cookie"].lower()
    assert "samesite=strict" in response.headers["set-cookie"].lower()
    response = client.get("/api/scanner/sample")
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"
    with fitz.open(stream=response.content, filetype="pdf") as document:
        text = document[0].get_text()
        assert "FICTIONAL" in text and "avery@example.com" in text
    assert not api.app.state.store.sessions  # sample is deleted after reading


@pytest.mark.parametrize("kind", ["image", "pdf", "scanned_pdf"])
def test_analyze_and_all_five_methods(client, kind):
    payload = fictional_image() if kind == "image" else fictional_pdf(scanned=kind == "scanned_pdf")
    result = upload(client, payload, "fictional.png" if kind == "image" else "fictional.pdf")
    assert result["risk_score"] == 100  # original credential confidence override
    assert result["risk_level"] == "CRITICAL"
    assert result["credential_override"] is True
    assert any(d["type"] == "EMAIL" and d["protectable"] for d in result["detections"])
    assert any(d["type"] == "PASSWORD" for d in result["detections"])
    assert all(d["index"] == i for i, d in enumerate(result["detections"]))
    assert result["risk_score"] == calculate_document_risk(result["detections"])["risk_score"]
    if kind == "image":
        assert result["coordinate_units"] == "image_pixels"
        width, height = result["image_width"], result["image_height"]
        for item in result["ocr_results"]:
            x0, y0, x1, y1 = item["box"]
            assert 0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height
            assert 0 <= item["confidence"] <= 1
    else:
        assert result["coordinate_units"] == "pdf_points"
        if kind == "scanned_pdf":
            assert result["text_source"]["ocr_pages"] == 1
    preview = client.get(result["preview_url"])
    assert preview.status_code == 200 and preview.content.startswith(b"\x89PNG")
    for method in METHODS:
        response = export(client, result["source_filename"], method)
        assert response.status_code == 200, response.text
        protected = response.json()
        assert protected["redactions_applied"] > 0
        assert protected["size_bytes"] < 32 * 1024 * 1024
        download = client.get(protected["download_url"])
        assert download.status_code == 200
        assert download.headers["cache-control"] == "no-store, private"
        assert "attachment" in download.headers["content-disposition"]
        if kind == "image":
            original = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
            image = cv2.imdecode(np.frombuffer(download.content, np.uint8), cv2.IMREAD_COLOR)
            assert image is not None and image.shape == original.shape
            assert not np.array_equal(original, image)
            # Unselected outside content is unchanged.
            assert np.array_equal(original[:30, :30], image[:30, :30])
            if method == "blackout":
                email = next(d for d in result["detections"] if d["type"] == "EMAIL")
                x0, y0, x1, y1 = map(int, email["box"])
                assert image[y0:y1, x0:x1].max() == 0
        else:
            with fitz.open(stream=download.content, filetype="pdf") as document:
                text = " ".join(page.get_text() for page in document)
                assert "avery@example.com" not in text and "DemoOnly!2026" not in text
                assert not document.embfile_names()
                assert not document.metadata.get("author")
                if kind == "pdf":
                    assert "FICTIONAL TEST DOCUMENT" in text
                # A valid protected PDF still renders.
                assert document[0].get_pixmap().width > 0


def test_manual_only_selected_and_ignores_client_detections(client):
    result = upload(client, fictional_pdf(repeated=True))
    email = next(d for d in result["detections"] if d["type"] == "EMAIL")
    assert len(email["boxes"]) == 2
    response = client.post("/api/scanner/protect", data={
        "source_filename": result["source_filename"], "mode": "manual", "method": "blackout",
        "selected_indices": json.dumps([email["index"]]),
        "detections": json.dumps([{"type": "SECRET", "box": [0, 0, 700, 650]}]),
    })
    assert response.status_code == 200, response.text
    assert response.json()["redactions_applied"] == 2
    with fitz.open(stream=client.get(response.json()["download_url"]).content, filetype="pdf") as document:
        text = document[0].get_text()
        assert "avery@example.com" not in text
        assert "Avery Example" in text and "DemoOnly!2026" in text


def test_image_manual_selection(client):
    result = upload(client, fictional_image(), "fictional.png")
    email = next(d for d in result["detections"] if d["type"] == "EMAIL")
    response = export(client, result["source_filename"], "blackout", "manual", [email["index"]])
    assert response.status_code == 200
    assert response.json()["selected_detections"] == 1
    assert response.json()["redactions_applied"] == 1


def test_rotated_pdf_coordinates(client):
    result = upload(client, fictional_pdf(rotate=True))
    assert result["page_sizes"][0] == {"width": 650, "height": 700}
    email = next(d for d in result["detections"] if d["type"] == "EMAIL")
    assert email["protectable"]
    response = export(client, result["source_filename"], "blackout")
    assert response.status_code == 200, response.text
    with fitz.open(stream=client.get(response.json()["download_url"]).content, filetype="pdf") as document:
        assert "avery@example.com" not in document[0].get_text()
        assert document[0].rotation == 0


def test_session_isolation_discard_and_traversal(client):
    result = upload(client, fictional_pdf(), "../../fictional.pdf")
    assert result["original_name"] == "fictional.pdf"
    protected = export(client, result["source_filename"], "blackout").json()
    original_cookie = client.cookies.get(api.COOKIE)
    client.cookies.clear()
    assert client.get(result["preview_url"]).status_code == 404
    assert client.get(protected["download_url"]).status_code == 404
    assert export(client, result["source_filename"], "blackout").status_code == 404
    assert client.get("/api/scanner/download/..%2F..%2Fetc%2Fpasswd").status_code == 404
    client.cookies.clear()
    client.cookies.set(api.COOKIE, original_cookie)
    assert client.get(result["preview_url"]).status_code == 200
    directory = api.app.state.store.sessions[result["source_filename"]].directory
    response = client.post("/api/scanner/discard", data={"source_filename": result["source_filename"]})
    assert response.status_code == 200 and response.json()["discarded"]
    assert not directory.exists()
    assert client.get(result["preview_url"]).status_code == 404
    assert client.get(protected["download_url"]).status_code == 404


def test_one_hour_retention(client):
    result = upload(client, fictional_pdf())
    session = api.app.state.store.sessions[result["source_filename"]]
    assert 3590 < session.expires_at - time.time() <= 3600
    session.expires_at = time.time() - 1
    assert client.get(result["preview_url"]).status_code == 404
    assert not session.directory.exists()


@pytest.mark.parametrize("mode,method,indices", [
    ("magic", "blackout", "[]"), ("automatic", "white", "[]"),
    ("manual", "blackout", "[]"), ("manual", "blackout", "[999]"),
    ("manual", "blackout", "[true]"), ("manual", "blackout", "[-1]"),
    ("manual", "blackout", "not-json"), ("manual", "blackout", "{}"),
])
def test_invalid_protection_arguments(client, mode, method, indices):
    result = upload(client, fictional_pdf())
    response = client.post("/api/scanner/protect", data={
        "source_filename": result["source_filename"], "mode": mode, "method": method,
        "selected_indices": indices,
    })
    assert response.status_code == 422
    assert "detail" in response.json() and "/tmp/" not in response.text


def test_no_valid_redactions(client):
    with fitz.open() as document:
        page = document.new_page()
        page.insert_text((50, 60), "hello world this page has no sensitive values", fontsize=16)
        payload = document.tobytes()
    result = upload(client, payload)
    response = export(client, result["source_filename"], "blackout")
    assert response.status_code == 422
    assert "No valid redactions" in response.json()["detail"]


def test_empty_invalid_encrypted_and_page_limits(client):
    for data in (b"", b"not-an-image", b"%PDF-corrupt"):
        response = client.post("/api/scanner/analyze", files={"file": ("input.pdf", data)})
        assert response.status_code in {415, 422}
        assert "/tmp/" not in response.text
    with fitz.open() as document:
        document.new_page()
        encrypted = document.tobytes(encryption=fitz.PDF_ENCRYPT_AES_256, owner_pw="owner", user_pw="locked")
    response = client.post("/api/scanner/analyze", files={"file": ("locked.pdf", encrypted)})
    assert response.status_code == 422 and "Encrypted" in response.json()["detail"]
    with fitz.open() as document:
        for _ in range(51):
            document.new_page()
        payload = document.tobytes()
    response = client.post("/api/scanner/analyze", files={"file": ("long.pdf", payload)})
    assert response.status_code == 422 and "50" in response.json()["detail"]
    assert not api.app.state.store.sessions


def test_image_dimension_limit(client):
    buffer = io.BytesIO()
    Image.new("RGB", (10001, 1), "white").save(buffer, "PNG")
    response = client.post("/api/scanner/analyze", files={"file": ("wide.png", buffer.getvalue())})
    assert response.status_code == 422 and "10,000" in response.json()["detail"]


def test_body_file_and_download_limits(client, monkeypatch):
    response = client.post("/api/scanner/analyze", content=b"x", headers={"content-length": str(52 * 1024 * 1024)})
    assert response.status_code == 413
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 10)
    response = client.post("/api/scanner/analyze", files={"file": ("input.pdf", b"x" * 11)})
    assert response.status_code == 413
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 50 * 1024 * 1024)
    result = upload(client, fictional_pdf())
    monkeypatch.setattr(api, "MAX_DOWNLOAD_BYTES", 10)
    response = export(client, result["source_filename"], "blackout")
    assert response.status_code == 413
    assert not api.app.state.store.sessions[result["source_filename"]].downloads


def test_engine_unavailable_and_busy(client):
    api.app.state.ocr_available = False
    assert client.get("/api/scanner/status").status_code == 503
    assert client.post("/api/scanner/analyze", files={"file": ("sample.pdf", fictional_pdf())}).status_code == 503
    api.app.state.ocr_available = True
    api.PROCESSING.acquire()
    try:
        response = client.post("/api/scanner/analyze", files={"file": ("sample.pdf", fictional_pdf())})
        assert response.status_code == 429
    finally:
        api.PROCESSING.release()


def test_internal_proxy_authentication(client, monkeypatch):
    monkeypatch.setenv("PRIVISCAN_INTERNAL_KEY", "test-key")
    assert client.get("/api/scanner/status").status_code == 403
    assert client.get("/api/scanner/status", headers={"x-priviscan-internal-key": "test-key"}).status_code == 200


def test_ocr_boxes_scale_back_to_original(tmp_path, monkeypatch):
    import backend.ocr.detector as detector
    monkeypatch.setattr(detector, "OCR_MAX_SIDE", 800)
    path = tmp_path / "fictional.png"
    path.write_bytes(fictional_image())
    items = extract_text(str(path))
    with Image.open(path) as image:
        width, height = image.size
    assert any("avery@example.com" in item["text"] for item in items)
    for item in items:
        x0, y0, x1, y1 = item["box"]
        assert 0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height
    # Lower document lines retain their original location, not the shrunken coordinates.
    password = next(item for item in items if "Password" in item["text"])
    assert password["box"][1] > height * 0.4


def test_exif_orientation_is_normalized(tmp_path):
    source = tmp_path / "upload.bin"
    image = Image.new("RGB", (150, 80), "white")
    exif = image.getexif()
    exif[274] = 6
    image.save(source, "JPEG", exif=exif)
    canonical, kind, metadata = inspect_upload(source)
    assert kind == "IMAGE" and metadata["image_width"] == 80 and metadata["image_height"] == 150
    with Image.open(canonical) as normalized:
        assert not normalized.getexif()
