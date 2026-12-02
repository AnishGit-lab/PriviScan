# PriviScan website

- [ ] Responsive PriviScan interface with a clear upload, analyze, review, and protect workflow.
- [ ] Drag-and-drop or browse-to-upload support for PNG, JPG, JPEG, BMP, WEBP, and PDF files, with file validation and the existing 50 MB limit.
- [ ] Image and PDF analysis using the uploaded project's text extraction and sensitive-information detection pipeline.
- [ ] Analysis progress, elapsed time, actionable errors, and an option to stop waiting for an analysis.
- [ ] Detailed findings showing detected information, category, confidence, individual risk, page, and location when available.
- [ ] Document-level risk score and severity using the supplied scoring implementation, with clear explanations and detection limitations.
- [ ] Automatic protection of detected information or manual selection of findings to protect.
- [ ] Protection-method controls for blur, blackout, stars, hashtags, and random letters, preserving the source project's image and PDF capabilities.
- [ ] Downloadable protected files with a reminder to review the output before sharing.
- [ ] An About section explaining PriviScan's detection pipeline, supported formats, and risk-scoring methodology.

Implementation direction: retain the original PriviScan identity and teal/cyan privacy theme, refining it into a calm, light document-security workspace with a persistent sidebar, fine borders, and dark teal accent panels. Reuse the uploaded Python detection, risk, vision and protection implementation. Clearly disclose any runtime-specific OCR/model substitution.
