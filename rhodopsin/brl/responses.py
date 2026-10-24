"""Append-only, hash-chained participant response log.

Each line of ``responses/<session>.jsonl`` is a JSON record containing ``prev_hash`` (the hash of
the previous record, or 64 zeros) and ``hash`` = SHA-256 of the canonical JSON of the record
without its own hash.  Records are never rewritten: an edit, deletion or reordering breaks the
chain and is detected by ``verify``.  When the experiment is completed, ``LOCKED.json`` stores the
chain heads; nothing can be appended afterwards.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
from pathlib import Path

GENESIS = "0" * 64


class ResponseLogError(RuntimeError):
    pass


def _canon(rec: dict) -> bytes:
    return json.dumps({k: v for k, v in rec.items() if k != "hash"}, sort_keys=True, ensure_ascii=False).encode()


def now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="milliseconds")


class ResponseLog:
    def __init__(self, directory: str | Path, session_id: str):
        self.dir = Path(directory)
        self.session_id = session_id
        self.path = self.dir / f"{session_id}.jsonl"

    @property
    def lock_path(self) -> Path:
        return self.dir / "LOCKED.json"

    def locked(self) -> bool:
        return self.lock_path.exists()

    def records(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [json.loads(l) for l in self.path.read_text(encoding="utf-8").splitlines() if l.strip()]

    def head(self) -> str:
        r = self.records()
        return r[-1]["hash"] if r else GENESIS

    def append(self, kind: str, payload: dict) -> dict:
        if self.locked():
            raise ResponseLogError("Responses are locked; the experiment has been completed")
        self.dir.mkdir(parents=True, exist_ok=True)
        rec = {"kind": kind, "session_id": self.session_id, "recorded_at": now_iso(),
               "seq": len(self.records()), "prev_hash": self.head(), **payload}
        rec["hash"] = hashlib.sha256(_canon(rec)).hexdigest()
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        return rec

    def responses(self) -> list[dict]:
        return [r for r in self.records() if r["kind"] == "response"]

    def answered_trials(self) -> set[str]:
        return {r["trial_id"] for r in self.responses()}

    @staticmethod
    def verify_file(path: Path) -> tuple[bool, str, str]:
        """(ok, message, head hash)."""
        prev = GENESIS
        lines = [l for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
        for i, line in enumerate(lines):
            rec = json.loads(line)
            if rec.get("prev_hash") != prev:
                return False, f"record {i}: broken chain (prev_hash mismatch)", prev
            if hashlib.sha256(_canon(rec)).hexdigest() != rec.get("hash"):
                return False, f"record {i}: content hash mismatch (record altered)", prev
            if rec.get("seq") != i:
                return False, f"record {i}: sequence number mismatch", prev
            prev = rec["hash"]
        return True, f"{len(lines)} records, chain intact", prev


def all_sessions(directory: Path) -> list[str]:
    return sorted(p.stem for p in Path(directory).glob("*.jsonl"))
