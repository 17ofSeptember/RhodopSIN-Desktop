"""Encrypted experiment vault (authenticated encryption).

Every protected item (answer key, target words, source recordings, features, randomisation
records, operator materials) is stored as its own file::

    protected/<item>.enc  =  nonce (12 bytes) || AES-256-GCM ciphertext+tag

The key is derived from the operator passphrase with scrypt (N=2^15, r=8, p=1, 16-byte salt).
The associated data of every item is ``"<experiment id>|<item name>"``, so an item cannot be
swapped between names or experiments without failing authentication.  ``vault.json`` holds the
KDF parameters and an encrypted verifier used to check the passphrase; it contains no secrets.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import zipfile
from pathlib import Path

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

KDF_N, KDF_R, KDF_P = 2 ** 15, 8, 1
_VERIFIER = b"rhodopsin-vault-verifier-v1"
_NAME_RE = re.compile(r"^[A-Za-z0-9_.\-]+$")


class VaultError(RuntimeError):
    pass


class Vault:
    def __init__(self, experiment_dir: str | Path, experiment_id: str):
        self.root = Path(experiment_dir)
        self.dir = self.root / "protected"
        self.experiment_id = experiment_id
        self._key: bytes | None = None

    # ------------------------------------------------------------------ setup
    @property
    def meta_path(self) -> Path:
        return self.dir / "vault.json"

    def exists(self) -> bool:
        return self.meta_path.exists()

    @property
    def unlocked(self) -> bool:
        return self._key is not None

    @staticmethod
    def _derive(passphrase: str, salt: bytes) -> bytes:
        return Scrypt(salt=salt, length=32, n=KDF_N, r=KDF_R, p=KDF_P).derive(passphrase.encode("utf-8"))

    def create(self, passphrase: str) -> None:
        if self.exists():
            raise VaultError("Vault already exists")
        if len(passphrase) < 8:
            raise VaultError("Passphrase must be at least 8 characters")
        self.dir.mkdir(parents=True, exist_ok=True)
        salt = os.urandom(16)
        self._key = self._derive(passphrase, salt)
        meta = {
            "version": 1,
            "cipher": "AES-256-GCM",
            "kdf": {"name": "scrypt", "n": KDF_N, "r": KDF_R, "p": KDF_P, "salt": base64.b64encode(salt).decode()},
            "verifier": base64.b64encode(self._encrypt(_VERIFIER, "__verifier__")).decode(),
        }
        self.meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def unlock(self, passphrase: str) -> None:
        if not self.exists():
            raise VaultError("No vault in this experiment directory")
        meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        key = self._derive(passphrase, base64.b64decode(meta["kdf"]["salt"]))
        blob = base64.b64decode(meta["verifier"])
        try:
            AESGCM(key).decrypt(blob[:12], blob[12:], self._aad("__verifier__"))
        except InvalidTag:
            raise VaultError("Incorrect passphrase") from None
        self._key = key

    def lock(self) -> None:
        self._key = None

    # ------------------------------------------------------------------ crypto
    def _aad(self, name: str) -> bytes:
        return f"{self.experiment_id}|{name}".encode("utf-8")

    def _encrypt(self, data: bytes, name: str) -> bytes:
        if self._key is None:
            raise VaultError("Vault is locked (operator passphrase required)")
        nonce = os.urandom(12)
        return nonce + AESGCM(self._key).encrypt(nonce, data, self._aad(name))

    def _decrypt(self, blob: bytes, name: str) -> bytes:
        if self._key is None:
            raise VaultError("Vault is locked (operator passphrase required)")
        try:
            return AESGCM(self._key).decrypt(blob[:12], blob[12:], self._aad(name))
        except InvalidTag:
            raise VaultError(f"Vault item '{name}' failed authentication (tampered or wrong key)") from None

    # ------------------------------------------------------------------ items
    def _path(self, name: str) -> Path:
        if not _NAME_RE.match(name):
            raise VaultError(f"Invalid vault item name '{name}'")
        return self.dir / f"{name}.enc"

    def has(self, name: str) -> bool:
        return self._path(name).exists()

    def names(self) -> list[str]:
        return sorted(p.name[:-4] for p in self.dir.glob("*.enc"))

    def put_bytes(self, name: str, data: bytes, overwrite: bool = True) -> None:
        p = self._path(name)
        if p.exists() and not overwrite:
            raise VaultError(f"Vault item '{name}' already exists")
        tmp = p.with_suffix(".tmp")
        tmp.write_bytes(self._encrypt(data, name))
        os.replace(tmp, p)

    def get_bytes(self, name: str) -> bytes:
        p = self._path(name)
        if not p.exists():
            raise VaultError(f"Vault item '{name}' not found")
        return self._decrypt(p.read_bytes(), name)

    def put_json(self, name: str, obj, overwrite: bool = True) -> None:
        self.put_bytes(name, json.dumps(obj, indent=1, sort_keys=True).encode("utf-8"), overwrite)

    def get_json(self, name: str, default=None):
        if default is not None and not self.has(name):
            return default
        return json.loads(self.get_bytes(name).decode("utf-8"))

    def put_dir(self, name: str, directory: Path) -> int:
        buf = io.BytesIO()
        n = 0
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for p in sorted(Path(directory).rglob("*")):
                if p.is_file():
                    z.write(p, p.relative_to(directory).as_posix())
                    n += 1
        self.put_bytes(name, buf.getvalue())
        return n

    def get_dir(self, name: str, destination: Path) -> None:
        with zipfile.ZipFile(io.BytesIO(self.get_bytes(name))) as z:
            z.extractall(destination)

    def ciphertext_hashes(self) -> dict[str, str]:
        """SHA-256 of every encrypted item (public commitments; reveal nothing)."""
        return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(self.dir.glob("*.enc"))}

    def verify_all(self) -> dict[str, bool]:
        out = {}
        for n in self.names():
            try:
                self.get_bytes(n)
                out[n] = True
            except VaultError:
                out[n] = False
        return out
