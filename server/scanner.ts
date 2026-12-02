import type { Express, Request, Response } from "express";
import { spawn, type ChildProcess } from "node:child_process";
import { existsSync } from "node:fs";
import { request as httpRequest } from "node:http";
import { randomBytes } from "node:crypto";
import path from "node:path";
import { Transform } from "node:stream";

const INTERNAL_PORT = 8001;
const INTERNAL_KEY = randomBytes(32).toString("hex");
const MAX_BODY = 51 * 1024 * 1024; // file limit is separately enforced at 50MiB
const registered = new WeakSet<Express>();
let child: ChildProcess | undefined;
let phase: "initializing" | "ready" | "unavailable" = "initializing";
let restartCount = 0;
let stopping = false;
let restartTimer: ReturnType<typeof setTimeout> | undefined;
let cleanupRegistered = false;

function pythonExecutable(): string {
  if (process.env.SCANNER_PYTHON) return process.env.SCANNER_PYTHON;
  const local = path.resolve(process.cwd(), ".venv/bin/python");
  return existsSync(local) ? local : "python3";
}

function startScanner(): void {
  if (child || stopping) return;
  phase = "initializing";
  const processHandle = spawn(
    pythonExecutable(),
    ["-m", "uvicorn", "scanner_api:app", "--host", "127.0.0.1", "--port", String(INTERNAL_PORT),
      "--workers", "1", "--no-access-log", "--log-level", "warning"],
    {
      cwd: process.cwd(),
      env: {
        ...process.env,
        PYTHONUNBUFFERED: "1",
        PRIVISCAN_USE_GLINER: process.env.PRIVISCAN_USE_GLINER || "0",
        PRIVISCAN_INTERNAL_KEY: INTERNAL_KEY,
        PRIVISCAN_PARENT_PID: String(process.pid),
        OMP_THREAD_LIMIT: "2",
      },
      stdio: ["ignore", "pipe", "pipe"],
    },
  );
  child = processHandle;
  processHandle.stdout?.on("data", (data: Buffer) => {
    console.log(`[scanner] ${data.toString().trim().slice(0, 2000)}`);
  });
  processHandle.stderr?.on("data", (data: Buffer) => {
    console.warn(`[scanner] ${data.toString().trim().slice(0, 2000)}`);
  });
  let settled = false;
  const failed = () => {
    if (settled) return;
    settled = true;
    if (child === processHandle) child = undefined;
    phase = "unavailable";
    if (!stopping && restartCount < 3) {
      const delay = 1000 * 2 ** restartCount++;
      restartTimer = setTimeout(startScanner, delay);
      restartTimer.unref();
    }
  };
  processHandle.once("error", (error) => {
    console.error(`[scanner] Python runtime could not start: ${error.name}`);
    failed();
  });
  processHandle.once("exit", failed);
}

function stopScanner(): void {
  stopping = true;
  if (restartTimer) clearTimeout(restartTimer);
  child?.kill("SIGTERM");
}

function unavailable(res: Response, statusRoute: boolean): void {
  if (res.headersSent || res.destroyed) return;
  res.setHeader("Cache-Control", "no-store, private");
  const initializing = phase === "initializing";
  res.status(initializing && statusRoute ? 200 : 503).json({
    status: initializing ? "initializing" : "unavailable",
    ready: false,
    detail: initializing
      ? "Scanner is initializing. Please try again in a few seconds."
      : "Scanner runtime is unavailable. Please retry later or check server dependencies.",
  });
}

const HOP_HEADERS = new Set([
  "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
  "te", "trailer", "transfer-encoding", "upgrade",
]);

/** Register before Vite/static fallback. Multipart streams must not be body-parsed. */
export function registerScannerRoutes(app: Express): void {
  if (registered.has(app)) return;
  registered.add(app);
  startScanner();
  if (!cleanupRegistered) {
    cleanupRegistered = true;
    process.once("exit", stopScanner);
    for (const signal of ["SIGTERM", "SIGINT"] as const) {
      process.once(signal, () => {
        stopScanner();
        process.exit(0);
      });
    }
  }

  app.use("/api/scanner", (req: Request, res: Response) => {
    const route = req.path;
    const validGet = req.method === "GET" && (
      route === "/status" || route === "/sample" ||
      /^\/(download|preview)\/[A-Za-z0-9_-]{43}$/.test(route)
    );
    const validPost = req.method === "POST" && ["/analyze", "/protect", "/discard"].includes(route);
    if (!validGet && !validPost) {
      res.status(404).json({ detail: "Scanner endpoint not found." });
      return;
    }
    if (validPost && !req.is("multipart/form-data")) {
      res.status(415).json({ detail: "Use multipart/form-data for scanner uploads and actions." });
      return;
    }
    const contentLength = Number(req.headers["content-length"] || 0);
    if (!Number.isFinite(contentLength) || contentLength < 0 || contentLength > MAX_BODY) {
      res.status(413).json({ detail: "Upload exceeds the 50MB file limit." });
      return;
    }
    if (!child) {
      unavailable(res, route === "/status");
      return;
    }
    const headers: Record<string, string> = {
      "x-priviscan-internal-key": INTERNAL_KEY,
      "accept-encoding": "identity",
    };
    for (const name of ["content-type", "content-length", "cookie", "accept"]) {
      const value = req.headers[name];
      if (typeof value === "string") headers[name] = value;
    }
    const upstream = httpRequest({
      hostname: "127.0.0.1", port: INTERNAL_PORT,
      path: `/api/scanner${route}`, method: req.method, headers,
    }, (incoming) => {
      if (res.destroyed || res.headersSent) {
        incoming.destroy();
        return;
      }
      if (route === "/status" && incoming.statusCode === 200) phase = "ready";
      res.status(incoming.statusCode || 502);
      for (const [name, value] of Object.entries(incoming.headers)) {
        if (value !== undefined && !HOP_HEADERS.has(name)) res.setHeader(name, value);
      }
      incoming.on("error", () => res.destroy());
      incoming.pipe(res);
    });
    upstream.setTimeout(route === "/status" ? 2500 : 10 * 60 * 1000, () => {
      upstream.destroy(new Error("Scanner timeout"));
    });
    upstream.on("error", () => unavailable(res, route === "/status"));
    let bytes = 0;
    const limiter = new Transform({
      transform(chunk: Buffer, _encoding, callback) {
        bytes += chunk.length;
        if (bytes > MAX_BODY) {
          if (!res.headersSent) res.status(413).json({ detail: "Upload exceeds the 50MB file limit." });
          upstream.destroy();
          callback(new Error("Upload too large"));
          return;
        }
        callback(null, chunk);
      },
    });
    limiter.on("error", () => { req.unpipe(limiter); upstream.destroy(); });
    req.on("aborted", () => upstream.destroy());
    res.on("close", () => { if (!res.writableEnded) upstream.destroy(); });
    req.pipe(limiter).pipe(upstream);
  });
}
