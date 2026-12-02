import { useRef, useState } from "react";
import { ArrowRight, Check, FileImage, FileText, FolderOpen, Loader2, LockKeyhole, MousePointer2, ScanLine, ShieldCheck, Sparkles, Upload, X } from "lucide-react";
import { fileSize } from "@/lib/scanner";
import type { useScanner } from "@/hooks/useScanner";

type Scanner = ReturnType<typeof useScanner>;
export default function UploadPanel({ scanner }: { scanner: Scanner }) {
  const input = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const { file, busy, sampleBusy, preview, elapsed } = scanner;
  return <div className="scanner-grid">
    <section className="upload-panel surface">
      <div className="panel-heading"><div><h2>Start with a file</h2><p>A quick check before you share.</p></div><span className="tiny-label"><span className="live-dot" /> READY TO SCAN</span></div>
      <input ref={input} type="file" accept=".png,.jpg,.jpeg,.bmp,.webp,.pdf" className="visually-hidden" aria-label="Choose an image or PDF" onChange={e => { const next = e.target.files?.[0]; if (next) scanner.chooseFile(next); e.target.value = ""; }} disabled={busy} />
      {!file ? <div className={`drop-zone ${dragging ? "dragging" : ""}`} onDragOver={e => { e.preventDefault(); setDragging(true); }} onDragLeave={() => setDragging(false)} onDrop={e => { e.preventDefault(); setDragging(false); const next = e.dataTransfer.files[0]; if (next) scanner.chooseFile(next); }}>
        <div className="upload-art"><div className="art-back" /><div className="art-file"><FileText size={31} strokeWidth={1.3} /><span /><span /></div><div className="art-badge"><Upload size={20} strokeWidth={1.8} /></div></div>
        <h3>Drop your file here</h3><p>or choose one from your device</p>
        <button className="button button-primary" onClick={() => input.current?.click()}><FolderOpen size={17} /> Browse files <ArrowRight size={16} /></button>
        <div className="upload-formats"><span>PNG</span><span>JPG</span><span>WEBP</span><span>PDF</span><span className="more-formats" title="BMP and JPEG are also supported">+2</span></div>
        <span className="upload-limit">Up to 50 MB per file</span>
      </div> : <div className={`selected-file ${busy ? "scanning-file" : ""}`}>
        <div className="selected-preview">{preview ? <img src={preview} alt="Selected file preview" /> : <div className="pdf-placeholder"><FileText size={53} strokeWidth={1.15} /><span>PDF DOCUMENT</span></div>}{busy && <div className="scan-sweep" />}</div>
        <div className="selected-file-info"><div className="file-icon">{file.name.endsWith(".pdf") ? <FileText size={20} /> : <FileImage size={20} />}</div><div><strong>{file.name}</strong><span>{fileSize(file.size)} · {file.name.split(".").pop()?.toUpperCase()}</span></div>{!busy && <button className="icon-button" aria-label="Remove selected file" onClick={scanner.reset}><X size={18} /></button>}</div>
        {busy ? <div className="progress-area" role="status" aria-live="polite"><div className="progress-text"><span><Loader2 size={15} className="spin" /> Analyzing your file</span><span>{elapsed}s elapsed</span></div><div className="indeterminate-progress"><span /></div><p>Finding sensitive details and assessing their risk. Larger files can take longer.</p><button className="text-button" onClick={scanner.stop}>Stop waiting</button></div> : <button className="button button-primary analyze-button" onClick={scanner.analyze}><ScanLine size={18} /> Analyze file <ArrowRight size={17} /></button>}
      </div>}
      <div className="sample-strip"><div className="sample-symbol"><FileText size={19} /></div><div><strong>Just looking around?</strong><p>See how it works with a fictional sample.</p></div><button className="text-button" disabled={sampleBusy || busy} onClick={scanner.sample}>{sampleBusy ? <Loader2 size={15} className="spin" /> : <>Try a sample <ArrowRight size={15} /></>}</button></div>
      <div className="upload-note"><LockKeyhole size={13} /><span>Processed on the server. Temporary files expire after 1 hour.</span></div>
    </section>
    <aside className="scanner-aside">
      <div className="privacy-card"><div className="privacy-card-top"><span className="overline">A LITTLE PEACE OF MIND</span><div className="shield-orbit"><ShieldCheck size={39} strokeWidth={1.25} /><span /><span /></div></div><h2>Some things are<br />better kept private.</h2><p>A screenshot can say more than you think. Find the details you didn’t mean to share.</p><div className="privacy-check"><Check size={15} /><span>Spot personal information</span></div><div className="privacy-check"><Check size={15} /><span>Understand the exposure</span></div><div className="privacy-check"><Check size={15} /><span>Choose what stays private</span></div><div className="card-bottom"><LockKeyhole size={13} /> YOUR CONTENT. YOUR CONTROL.</div></div>
      <div className="risk-guide surface"><div className="risk-guide-heading"><h3>Know your risk</h3><span>0–100</span></div><p>Every scan turns potential exposure into a clearer picture.</p><div className="risk-spectrum"><span /><span /><span /><span /></div><div className="risk-labels"><span>Low</span><span>Medium</span><span>High</span><span>Critical</span></div></div>
    </aside>
    <section className="below-upload"><div className="section-intro"><span className="overline">SMALL CHECK. BIG DIFFERENCE.</span><h2>More confidence in every share.</h2></div><div className="benefits"><article><span className="benefit-icon"><ScanLine size={20} /></span><div><h3>Catch the little details</h3><p>Emails, phone numbers, IDs, faces, and more. Even the ones hiding in plain sight.</p></div></article><article><span className="benefit-icon"><Sparkles size={20} /></span><div><h3>Make sense of the risk</h3><p>Go beyond detection with a clear risk score and an item-by-item breakdown.</p></div></article><article><span className="benefit-icon"><MousePointer2 size={20} /></span><div><h3>Stay in the driver’s seat</h3><p>Protect everything automatically, or select exactly what you want to hide.</p></div></article></div></section>
  </div>;
}
