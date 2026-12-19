"""Encrypted, resumable, piece-verified transfer of purchased data between the cloud workspace and the Mac.

    pack   : files -> one deterministic archive -> fixed-size pieces, each sealed with AES-256-GCM under a key
             derived from the owner's passphrase (scrypt). The manifest lists every piece's SHA-256.
    send   : copy pieces to a transport, verifying each after it lands; a re-run skips verified pieces.
    receive: the reverse, with the same checks.
    unpack : open every piece (a wrong passphrase or a damaged piece fails authentication), rebuild the archive,
             and verify every file against the sealed file list before it is written.

The transport is anything with put/get/exists/sha256: a local or mounted folder (used for the workspace download
route), or the owner's private Google Drive folder once it is connected. No market data ever goes to GitHub.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import tarfile
from pathlib import Path

FORMAT = "quantterm-private-transfer/1"
PIECE_BYTES = 8 * 1024 * 1024
SCRYPT_N, SCRYPT_R, SCRYPT_P = 2 ** 15, 8, 1


class TransferError(RuntimeError):
    pass


def _key(passphrase: str, salt: bytes) -> bytes:
    from cryptography.hazmat.primitives.kdf.scrypt import Scrypt
    if len(passphrase) < 12:
        raise TransferError("the transfer passphrase must be at least 12 characters")
    return Scrypt(salt=salt, length=32, n=SCRYPT_N, r=SCRYPT_R, p=SCRYPT_P).derive(passphrase.encode())


def _seal(key: bytes, index: int, data: bytes, bundle: str) -> bytes:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    nonce = os.urandom(12)
    return nonce + AESGCM(key).encrypt(nonce, data, f"{bundle}:{index}".encode())


def _open(key: bytes, index: int, blob: bytes, bundle: str) -> bytes:
    from cryptography.exceptions import InvalidTag
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    try:
        return AESGCM(key).decrypt(blob[:12], blob[12:], f"{bundle}:{index}".encode())
    except InvalidTag as exc:
        raise TransferError(f"piece {index} failed authentication: wrong passphrase or damaged piece") from exc


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def pack(files: dict[str, Path], outbox: Path, passphrase: str, *, bundle: str, piece_bytes: int = PIECE_BYTES) -> dict:
    """files: archive name -> path. Writes pieces and manifest.json into outbox. Returns the manifest."""
    outbox = Path(outbox)
    outbox.mkdir(parents=True, exist_ok=True)
    listing, buf = [], io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for name in sorted(files):
            data = Path(files[name]).read_bytes()
            listing.append({"name": name, "bytes": len(data), "sha256": _sha(data)})
            info = tarfile.TarInfo(name)
            info.size, info.mtime = len(data), 0
            tar.addfile(info, io.BytesIO(data))
    inner = json.dumps({"files": listing}, sort_keys=True).encode()
    stream = len(inner).to_bytes(8, "big") + inner + buf.getvalue()
    salt = os.urandom(16)
    key = _key(passphrase, salt)
    pieces = []
    for i in range(0, max(1, -(-len(stream) // piece_bytes))):
        blob = _seal(key, i, stream[i * piece_bytes:(i + 1) * piece_bytes], bundle)
        name = f"{bundle}.{i:05d}.piece"
        tmp = outbox / (name + ".tmp")
        tmp.write_bytes(blob)
        os.replace(tmp, outbox / name)
        pieces.append({"name": name, "bytes": len(blob), "sha256": _sha(blob)})
    manifest = {"format": FORMAT, "bundle": bundle, "salt": salt.hex(), "kdf": {"name": "scrypt", "n": SCRYPT_N, "r": SCRYPT_R, "p": SCRYPT_P},
                "cipher": "AES-256-GCM", "piece_bytes": piece_bytes, "pieces": pieces, "files": len(listing),
                "plain_bytes": len(stream), "note": "file names and contents are inside the sealed pieces"}
    (outbox / f"{bundle}.manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest


class FolderTransport:
    """A local or mounted folder. Also the fallback 'download from this workspace' route."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)

    def exists(self, name: str) -> bool:
        return (self.path / name).exists()

    def put(self, name: str, data: bytes) -> None:
        tmp = self.path / (name + ".part")
        tmp.write_bytes(data)
        os.replace(tmp, self.path / name)

    def get(self, name: str) -> bytes:
        return (self.path / name).read_bytes()

    def sha256(self, name: str) -> str:
        return _sha(self.get(name))


def _move(manifest: dict, read, write, verify, state_path: Path) -> dict:
    state = json.loads(state_path.read_text()) if state_path.exists() else {"done": {}}
    moved = skipped = 0
    for p in manifest["pieces"]:
        if state["done"].get(p["name"]) == p["sha256"]:
            skipped += 1
            continue
        data = read(p["name"])
        if _sha(data) != p["sha256"]:
            raise TransferError(f"{p['name']}: the source piece does not match the manifest")
        write(p["name"], data)
        if verify(p["name"]) != p["sha256"]:
            raise TransferError(f"{p['name']}: the piece did not arrive intact; run again to retry it")
        state["done"][p["name"]] = p["sha256"]
        from core.atomic_io import atomic_write_text
        atomic_write_text(state_path, json.dumps(state))                           # progress survives an interruption after every piece
        moved += 1
    return {"pieces": len(manifest["pieces"]), "moved": moved, "already_verified": skipped, "complete": True}


def send(outbox: Path, transport, *, bundle: str) -> dict:
    outbox = Path(outbox)
    manifest = json.loads((outbox / f"{bundle}.manifest.json").read_text())
    rep = _move(manifest, lambda n: (outbox / n).read_bytes(), transport.put, transport.sha256, outbox / f"{bundle}.sent.json")
    transport.put(f"{bundle}.manifest.json", json.dumps(manifest, indent=1).encode())
    return rep


def receive(transport, inbox: Path, *, bundle: str) -> dict:
    inbox = Path(inbox)
    inbox.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(transport.get(f"{bundle}.manifest.json"))
    if manifest.get("format") != FORMAT:
        raise TransferError("unknown transfer format")
    (inbox / f"{bundle}.manifest.json").write_text(json.dumps(manifest, indent=1))
    local = FolderTransport(inbox)
    return _move(manifest, transport.get, local.put, local.sha256, inbox / f"{bundle}.received.json")


def unpack(inbox: Path, passphrase: str, dest: Path, *, bundle: str) -> dict:
    inbox, dest = Path(inbox), Path(dest)
    manifest = json.loads((inbox / f"{bundle}.manifest.json").read_text())
    key = _key(passphrase, bytes.fromhex(manifest["salt"]))
    stream = bytearray()
    for i, p in enumerate(manifest["pieces"]):
        blob = (inbox / p["name"]).read_bytes()
        if _sha(blob) != p["sha256"]:
            raise TransferError(f"{p['name']}: piece is damaged on disk; receive it again")
        stream += _open(key, i, blob, bundle)
    n = int.from_bytes(stream[:8], "big")
    listing = {f["name"]: f for f in json.loads(bytes(stream[8:8 + n]))["files"]}
    written = 0
    with tarfile.open(fileobj=io.BytesIO(bytes(stream[8 + n:])), mode="r") as tar:
        for m in tar.getmembers():
            target = (dest / m.name).resolve()
            if not m.isfile() or m.name not in listing or dest.resolve() not in target.parents:
                raise TransferError(f"unexpected archive member {m.name!r}")
            data = tar.extractfile(m).read()
            if _sha(data) != listing[m.name]["sha256"]:
                raise TransferError(f"{m.name}: content does not match the sealed file list")
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(target.name + ".part")
            tmp.write_bytes(data)
            os.replace(tmp, target)
            written += 1
    if written != len(listing):
        raise TransferError("the archive is missing files named in the sealed list")
    return {"files": written, "bytes": sum(f["bytes"] for f in listing.values()), "verified": True}


def purchased_files(ledger_root: Path, machine: str = "cloud") -> dict[str, Path]:
    """Every purchased response body and request ledger this machine owns (never the imported ledgers)."""
    out = {}
    for led in sorted(Path(ledger_root).glob("dalalos-*/requests.jsonl")):
        if (led.parent / "IMPORTED_FROM").exists():
            continue
        out[f"{led.parent.name}/requests.jsonl"] = led
        for raw in sorted((led.parent / "raw").glob("*.json.gz")):
            out[f"{led.parent.name}/raw/{raw.name}"] = raw
    return out
