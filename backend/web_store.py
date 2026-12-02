"""Private, process-local file registry. No user filenames become filesystem paths."""
from __future__ import annotations

import secrets
import shutil
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import HTTPException

RETENTION_SECONDS = 3600


@dataclass
class ScanSession:
    owner: str
    token: str
    directory: Path
    original_name: str
    expires_at: float
    source: Path | None = None
    file_type: str = ""
    result: dict[str, Any] = field(default_factory=dict)
    downloads: dict[str, tuple[Path, str, str]] = field(default_factory=dict)
    lock: Any = field(default_factory=threading.RLock)


class TransientStore:
    def __init__(self) -> None:
        self.root = Path(tempfile.mkdtemp(prefix="priviscan-private-"))
        self.root.chmod(0o700)
        self.sessions: dict[str, ScanSession] = {}
        self.lock = threading.RLock()

    def create(self, owner: str, original_name: str) -> ScanSession:
        self.cleanup()
        with self.lock:
            if len(self.sessions) >= 100 or sum(s.owner == owner for s in self.sessions.values()) >= 10:
                raise HTTPException(429, "Temporary storage is busy. Discard a previous scan or try again later.")
            token = secrets.token_urlsafe(32)
            directory = self.root / token
            directory.mkdir(mode=0o700)
            session = ScanSession(owner, token, directory, original_name, time.time() + RETENTION_SECONDS)
            self.sessions[token] = session
            return session

    def get(self, owner: str, token: str) -> ScanSession:
        self.cleanup()
        with self.lock:
            session = self.sessions.get(token)
            if not session or not secrets.compare_digest(session.owner, owner):
                raise HTTPException(404, "File not found or expired. Upload it again.")
            return session

    def get_download(self, owner: str, token: str) -> tuple[ScanSession, Path, str, str]:
        self.cleanup()
        with self.lock:
            for session in self.sessions.values():
                if secrets.compare_digest(session.owner, owner) and token in session.downloads:
                    path, name, mime = session.downloads[token]
                    return session, path, name, mime
        raise HTTPException(404, "Download not found or expired.")

    def remove(self, session: ScanSession) -> None:
        with session.lock, self.lock:
            self.sessions.pop(session.token, None)
            shutil.rmtree(session.directory, ignore_errors=True)

    def cleanup(self) -> None:
        # Do not hold the global lock while waiting for in-flight file processing.
        with self.lock:
            expired = [s for s in self.sessions.values() if s.expires_at <= time.time()]
        for session in expired:
            self.remove(session)

    def close(self) -> None:
        with self.lock:
            sessions = list(self.sessions.values())
        for session in sessions:
            self.remove(session)
        shutil.rmtree(self.root, ignore_errors=True)
