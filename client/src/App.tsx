import { useEffect, useState } from "react";
import { ArrowRight, ArrowUpRight, Check, ChevronRight, CircleHelp, Clock3, FileCheck2, Info, Menu, Plus, ScanLine, ShieldCheck, X } from "lucide-react";
import { Link, useLocation } from "wouter";
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import ErrorBoundary from "@/components/ErrorBoundary";
import { useScanner } from "@/hooks/useScanner";
import UploadPanel from "@/components/scanner/UploadPanel";
import ScanReport from "@/components/scanner/ScanReport";
import { AboutPage, HistoryPage } from "@/components/scanner/InfoPages";
import NotFound from "@/pages/NotFound";

function Workspace() {
  const [location, navigate] = useLocation();
  const scanner = useScanner();
  const [mobileNav, setMobileNav] = useState(false);
  const [help, setHelp] = useState(false);
  const [protectedReady, setProtectedReady] = useState(false);
  const [status, setStatus] = useState("connecting");
  useEffect(() => { setProtectedReady(false); }, [scanner.result]);
  useEffect(() => { setMobileNav(false); }, [location]);
  useEffect(() => {
    let mounted = true;
    const check = async () => {
      try { const response = await fetch("/api/scanner/status"); const data = await response.json(); if (mounted) setStatus(response.ok && !["starting", "initializing", "unavailable"].includes(data.status) ? "ready" : "starting"); }
      catch { if (mounted) setStatus("offline"); }
    };
    void check(); const timer = window.setInterval(check, 30000);
    return () => { mounted = false; window.clearInterval(timer); };
  }, []);
  const newScan = () => { scanner.reset(); setProtectedReady(false); navigate("/"); setMobileNav(false); };
  const pageName = location === "/history" ? "Scan history" : location === "/about" ? "About PriviScan" : "Privacy scanner";
  const stage = scanner.result ? protectedReady ? 3 : 2 : 1;
  return <div className="app-shell">
    {mobileNav && <button className="mobile-scrim" aria-label="Close navigation" onClick={() => setMobileNav(false)} />}
    <aside className={`sidebar ${mobileNav ? "is-open" : ""}`}>
      <Link href="/" className="brand"><span className="brand-logo"><ShieldCheck size={25} strokeWidth={1.65} /></span><span>privi<span>scan</span><span className="brand-period">.</span></span></Link>
      <div className="workspace-label"><span className="workspace-avatar">P</span><div><strong>Personal workspace</strong><span>A safer space to share</span></div></div>
      <div className="sidebar-section-label">WORKSPACE</div>
      <nav className="sidebar-nav"><Link href="/" className={location === "/" ? "active" : ""}><ScanLine size={18} /><span>Privacy scanner</span>{location === "/" && <span className="nav-active-dot" />}</Link><Link href="/history" className={location === "/history" ? "active" : ""}><Clock3 size={18} /><span>Scan history</span>{scanner.history.length > 0 && <span className="nav-count">{scanner.history.length}</span>}</Link><Link href="/about" className={location === "/about" ? "active" : ""}><Info size={18} /><span>About PriviScan</span></Link></nav>
      <button className="new-scan-button" onClick={newScan}><Plus size={17} /> New scan <span>↗</span></button>
      <div className="sidebar-bottom"><div className="sidebar-privacy"><ShieldCheck size={23} strokeWidth={1.4} /><h3>Think before you share.</h3><p>A small step for a little more peace of mind.</p><button onClick={() => setHelp(true)}>How it works <ArrowUpRight size={14} /></button></div><div className="sidebar-footer"><span className="mini-brand"><ShieldCheck size={13} /> BUILT FOR YOUR PRIVACY</span><span>PriviScan · v2.0</span></div></div>
    </aside>
    <div className="main-shell"><header className="topbar"><div className="breadcrumb"><button className="icon-button mobile-menu" aria-label="Open navigation" onClick={() => setMobileNav(true)}><Menu size={20} /></button><span className="breadcrumb-workspace">Workspace</span><ChevronRight size={13} /><strong>{pageName}</strong></div><div className="topbar-right"><div className={`service-status ${status === "ready" ? "ready" : ""}`}><span />{status === "ready" ? "Scanner online" : status === "connecting" ? "Connecting…" : status === "starting" ? "Scanner warming up" : "Scanner unavailable"}</div><span className="topbar-divider" /><button className="icon-button" aria-label="How PriviScan works" onClick={() => setHelp(true)}><CircleHelp size={19} /></button><span className="user-avatar" aria-label="Personal workspace">P</span></div></header>
      <main className={`main-content ${location === "/about" ? "about-content" : ""}`}>
        {location === "/" ? <><div className="page-heading scanner-heading"><div><div className="eyebrow"><span /> A LITTLE CHECK BEFORE YOU SHARE</div><h1>Share with confidence.<br /><span>Keep the private things private.</span></h1><p>Find sensitive details. Understand the risk. Protect what matters.</p></div><button className="button button-secondary how-button" onClick={() => setHelp(true)}><CircleHelp size={16} /> How it works <ArrowUpRight size={14} /></button></div>
        <div className="workflow-steps" aria-label="Scan progress">{[{ number: 1, title: "Upload content", sub: "Choose an image or PDF" }, { number: 2, title: "Review findings", sub: "See what needs attention" }, { number: 3, title: "Protect & share", sub: "Keep sensitive details safe" }].map((s, i) => <div key={s.number} className={`workflow-step ${stage === s.number ? "current" : stage > s.number ? "completed" : ""}`}><span className="step-number">{stage > s.number ? <Check size={16} /> : `0${s.number}`}</span><div><strong>{s.title}</strong><span>{s.sub}</span></div>{i < 2 && <ChevronRight size={17} className="step-chevron" />}</div>)}</div>
        {scanner.error && <div className="message error-message" role="alert"><Info size={18} /><div><strong>Let’s try that again.</strong><p>{scanner.error}</p></div></div>}{scanner.notice && <div className="message notice-message" role="status"><Info size={18} /><p>{scanner.notice}</p></div>}
        {scanner.result ? <ScanReport key={scanner.result.source_filename} result={scanner.result} onReset={newScan} onProtected={() => setProtectedReady(true)} /> : <UploadPanel scanner={scanner} />}
        </> : location === "/history" ? <HistoryPage history={scanner.history} clearHistory={scanner.clearHistory} /> : location === "/about" ? <AboutPage /> : <NotFound />}
        <footer className="main-footer"><span>© {new Date().getFullYear()} PriviScan. A little more private.</span><Link href="/about">Privacy by design <ArrowUpRight size={12} /></Link></footer>
      </main>
    </div>
    <Dialog open={help} onOpenChange={setHelp}><DialogContent className="how-dialog"><DialogHeader><span className="dialog-icon"><ShieldCheck size={27} /></span><DialogTitle>A little check. A safer share.</DialogTitle><DialogDescription>Four simple steps to stay in control of what you share.</DialogDescription></DialogHeader><div className="help-steps">{[{ icon: Plus, title: "Choose a file", text: "Upload an image or PDF up to 50 MB. For a quick tour, try the fictional sample." }, { icon: ScanLine, title: "Run a privacy scan", text: "The server extracts text, detects supported sensitive details, and calculates privacy risk." }, { icon: FileCheck2, title: "Review and protect", text: "Check the findings. Protect all located items automatically or select your own. Blackout is recommended." }, { icon: ShieldCheck, title: "Check before you share", text: "Download and inspect the protected file. Automated detection can miss information, so your review matters." }].map(s => <article key={s.title}><span><s.icon size={20} /></span><div><h3>{s.title}</h3><p>{s.text}</p></div></article>)}</div><div className="help-privacy"><Info size={16} /><p>Files are processed on the server and expire after one hour. Scan history stays in this browser and contains summary metrics only.</p></div><button className="button button-primary" onClick={() => { setHelp(false); if (location !== "/") navigate("/"); }}>Sounds good <ArrowRight size={16} /></button></DialogContent></Dialog>
  </div>;
}

export default function App() { return <ErrorBoundary><Workspace /></ErrorBoundary>; }
