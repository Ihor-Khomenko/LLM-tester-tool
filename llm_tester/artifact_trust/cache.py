"""Response cache for embedder / judge keyed by (model, prompt hash)."""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Any, Dict, Optional


def prompt_hash(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def cache_key(model: str, text: str) -> str:
    return f"{model or 'unknown'}::{prompt_hash(text)}"


class ResponseCache:
    """Thread-safe JSONL-backed cache. In-memory map with optional disk path."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = Path(path) if path else None
        self._mem: Dict[str, Any] = {}
        self._lock = threading.Lock()
        if self.path and self.path.is_file():
            with self.path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    k = row.get("key")
                    if k:
                        self._mem[str(k)] = row.get("value")

    def get(self, model: str, text: str) -> Optional[Any]:
        key = cache_key(model, text)
        with self._lock:
            return self._mem.get(key)

    def set(self, model: str, text: str, value: Any) -> None:
        key = cache_key(model, text)
        with self._lock:
            self._mem[key] = value
            if self.path is not None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(
                        json.dumps({"key": key, "value": value}, ensure_ascii=False)
                        + "\n"
                    )

    def __len__(self) -> int:
        return len(self._mem)
