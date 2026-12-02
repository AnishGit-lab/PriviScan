import { useEffect, useRef, useState } from "react";
import { HISTORY_KEY, parseResponse, readHistory, scoreOf, type HistoryItem, type ScanResult } from "@/lib/scanner";

export function useScanner() {
  const [file, setFile] = useState<File | null>(null);
  const [result, setResult] = useState<ScanResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [sampleBusy, setSampleBusy] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [history, setHistory] = useState<HistoryItem[]>(readHistory);
  const [preview, setPreview] = useState("");
  const controller = useRef<AbortController | null>(null);
  const sampleController = useRef<AbortController | null>(null);
  const sampleGeneration = useRef(0);
  const generation = useRef(0);
  const busyRef = useRef(false);
  useEffect(() => {
    if (!file || file.name.toLowerCase().endsWith(".pdf")) { setPreview(""); return; }
    const url = URL.createObjectURL(file); setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);
  useEffect(() => {
    if (!busy) return;
    const start = Date.now();
    const timer = window.setInterval(() => setElapsed(Math.floor((Date.now() - start) / 1000)), 1000);
    return () => window.clearInterval(timer);
  }, [busy]);
  useEffect(() => () => { controller.current?.abort(); sampleController.current?.abort(); }, []);

  const discard = (token?: string) => {
    if (!token) return;
    const form = new FormData(); form.append("source_filename", token);
    void fetch("/api/scanner/discard", { method: "POST", body: form }).catch(() => {});
  };
  const cancelSample = () => {
    sampleGeneration.current += 1;
    sampleController.current?.abort(); sampleController.current = null; setSampleBusy(false);
  };
  const chooseFile = (next: File) => {
    if (busyRef.current) return;
    cancelSample(); setError(""); setNotice("");
    if (!/\.(png|jpe?g|bmp|webp|pdf)$/i.test(next.name)) { setError("Choose a PNG, JPG, JPEG, BMP, WEBP, or PDF file."); return; }
    if (!next.size) { setError("This file is empty. Please choose another file."); return; }
    if (next.size > 50 * 1024 * 1024) { setError("This file is too large. The maximum upload size is 50 MB."); return; }
    discard(result?.source_filename);
    generation.current += 1; setResult(null); setFile(next);
  };
  const reset = () => {
    cancelSample(); generation.current += 1;
    controller.current?.abort(); busyRef.current = false;
    discard(result?.source_filename);
    setFile(null); setResult(null); setError(""); setNotice(""); setBusy(false); setElapsed(0);
  };
  const analyze = async () => {
    if (!file || busyRef.current) return;
    cancelSample(); busyRef.current = true;
    setError(""); setNotice(""); setElapsed(0); setBusy(true);
    const request = new AbortController(); controller.current = request;
    const run = ++generation.current;
    try {
      const body = new FormData(); body.append("file", file);
      const response = await fetch("/api/scanner/analyze", { method: "POST", body, signal: request.signal });
      const data: ScanResult = await parseResponse(response);
      if (run !== generation.current) { discard(data.source_filename); return; }
      setResult(data);
      const item: HistoryItem = { id: crypto.randomUUID(), name: file.name, type: data.file_type, date: new Date().toISOString(), score: scoreOf(data), level: data.risk_level, count: data.total_detections };
      const next = [item, ...readHistory()].slice(0, 50); setHistory(next);
      try { localStorage.setItem(HISTORY_KEY, JSON.stringify(next)); } catch { /* Storage can be disabled. */ }
    } catch (err) {
      if (run !== generation.current) return;
      if (request.signal.aborted) setNotice("You stopped waiting for this scan. The server may finish processing; temporary files expire automatically.");
      else setError(err instanceof Error ? err.message : "Analysis failed. Please try again.");
    } finally {
      if (run === generation.current) { busyRef.current = false; setBusy(false); controller.current = null; }
    }
  };
  const sample = async () => {
    if (busyRef.current) return;
    cancelSample();
    const run = ++sampleGeneration.current;
    const request = new AbortController(); sampleController.current = request;
    setSampleBusy(true); setError("");
    try {
      const response = await fetch("/api/scanner/sample", { signal: request.signal });
      if (!response.ok) throw new Error("The sample is not ready yet. Please try again in a moment.");
      const blob = await response.blob();
      if (run !== sampleGeneration.current || busyRef.current) return;
      chooseFile(new File([blob], "sample-contact-card.pdf", { type: "application/pdf" }));
      setNotice("Sample loaded with fictional details. Select Analyze file to see PriviScan in action.");
    } catch (err) {
      if (!request.signal.aborted && run === sampleGeneration.current) setError(err instanceof Error ? err.message : "Could not load the sample.");
    } finally {
      if (run === sampleGeneration.current) { setSampleBusy(false); sampleController.current = null; }
    }
  };
  const clearHistory = () => { try { localStorage.removeItem(HISTORY_KEY); } catch { /* Keep the current workspace usable. */ } setHistory([]); };
  return { file, result, busy, sampleBusy, elapsed, error, notice, history, preview, chooseFile, reset, analyze, sample, stop: () => controller.current?.abort(), clearHistory };
}
