from __future__ import annotations

import json
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

APP_DIR = Path(__file__).resolve().parent
LOG_DIR = APP_DIR / "logs"
LOG_PATH = LOG_DIR / "events.log"
_LOCK = threading.Lock()


def log_event(event: str, **details: Any) -> None:
    """Append one human-readable event line to the application log."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    payload = ""
    if details:
        payload = " " + json.dumps(details, ensure_ascii=False, default=str, separators=(",", ":"))
    line = f"{datetime.now().astimezone().isoformat(timespec='seconds')} | {event}{payload}\n"
    with _LOCK:
        with LOG_PATH.open("a", encoding="utf-8") as stream:
            stream.write(line)


def read_recent_events(limit: int = 120) -> list[str]:
    if not LOG_PATH.exists():
        return []
    try:
        with _LOCK:
            lines = LOG_PATH.read_text(encoding="utf-8", errors="replace").splitlines()
        return lines[-max(1, min(500, int(limit))):]
    except OSError:
        return []
