# PriviScan — Privacy Scanner Website

PriviScan is a responsive web application for checking images and PDFs for potentially sensitive information, reviewing privacy-risk findings, and creating a protected copy before sharing.

## Website features

- Drag-and-drop or browse-to-upload for PNG, JPG/JPEG, BMP, WEBP, TIFF, and PDF files (up to 50 MiB; see the API contract for image/PDF limits).
- Text extraction and OCR, rule-based sensitive-information detection, and face/QR visual checks.
- Document-level and per-finding privacy risk scores using the supplied PriviScan scoring implementation.
- Findings review with confidence, risk, page, and location details.
- Automatic protection or manual selection, with blackout, blur, stars, hashtags, and random-letter replacement.
- Download of protected PDF/image output.
- Browser-local scan history, About page, and workflow guidance.

## Run locally (Ubuntu/Debian)

### 1. Install system dependencies

```bash
sudo apt-get update
sudo apt-get install -y python3 python3-venv tesseract-ocr tesseract-ocr-eng
```

Install Node.js 22.21.x (or a compatible Node 22 release) and enable Corepack:

```bash
corepack enable
corepack prepare pnpm@10.18.0 --activate
```

### 2. Install application dependencies

From the project root:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-web.txt
pnpm install --frozen-lockfile
```

### 3. Start the website

```bash
pnpm dev
```

Open `http://localhost:3000` (or the port shown in the terminal). The Node server starts the private Python scanner service automatically. The browser talks to it through same-origin `/api/scanner` routes; do not expose the Python service directly.

## Docker deployment

The included Dockerfile builds the frontend/server and installs the Python OCR runtime. From the project root:

```bash
docker build -t priviscan .
docker run --rm -p 3000:3000 --init --name priviscan priviscan
```

Then open `http://localhost:3000`. For a hosted deployment, use a platform that supports Docker containers and persistent outbound/inbound HTTP on the configured application port. Put TLS/HTTPS in front of the container for public use.

## Important implementation notes

- The lightweight web runtime uses Tesseract OCR instead of PaddleOCR. This substitution is disclosed in the scanner status/analysis output and About page.
- The optional GLiNER model is disabled by default; no model is downloaded automatically.
- Uploaded source files and generated exports are stored in private temporary storage and expire after one hour (or earlier when discarded/restarted). Scan history stores summary metadata in the current browser only.
- Automated detection can miss sensitive information or produce false positives. Review the source and downloaded output before sharing. Blackout/replacement is recommended for secrets; blur is not guaranteed to prevent inference.
- This is a privacy-assistance tool, not a certified security assessment.

## API and limits

See [`backend/API_CONTRACT.md`](backend/API_CONTRACT.md) for the scanner endpoints, accepted formats, coordinate behavior, security model, expiry, file limits, and detection limitations.

## Checks

```bash
pnpm check
pnpm test
.venv/bin/python -m pytest tests/test_scanner_api.py backend/risk/test_scoring.py -q
```
