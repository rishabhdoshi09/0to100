"""Collect only approved model state and numerical summaries inside the original workspace.
Transfer privately. No access to prices, broker state, logs, keys or the network.
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import zipfile

DOC = "docs/research/alpha_release_2026-12/"
MODELS = "product/adaptive/"
REQUIRED = [MODELS + n + ".json" for n in ("seed_state", "fill_model", "lead_ALR-L1")] + [
    DOC + n + ".json" for n in ("data_sufficiency", "allocator_queue", "scorecard_replay")]
OPTIONAL = [DOC + n + ".json" for n in (
    "economic_diagnosis", "prediction_summary", "prediction_summary_lead_policy", "scorecard_synthetic",
    "synthetic_pipeline_faults", "integrated_replay_summary", "alpha_lab_summary", "replay_limitations")]


def pack(repo, output):
    repo, output = repo.resolve(), output.resolve()
    if repo in output.parents:
        raise ValueError("Keep the private bundle outside the checkout")
    missing = [n for n in REQUIRED if not (repo / n).is_file()]
    if missing:
        raise ValueError("Missing originals: " + ", ".join(missing))
    blobs = {}
    for n in REQUIRED + OPTIONAL:
        p = repo / n
        if not p.exists():
            continue
        if p.resolve() != p or p.stat().st_size > 20_000_000:
            raise ValueError("Unexpected file " + n)
        b = p.read_bytes()
        obj = json.loads(b)
        if not isinstance(obj, dict) or not obj:
            raise ValueError("Empty or invalid summary " + n)
        if n.endswith("lead_ALR-L1.json"):
            digest = obj.pop("sha256")
            if (obj["lane"] != "SHADOW" or obj["id"] != "ALR-L1"
                    or hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest() != digest):
                raise ValueError("Original shadow registration failed integrity check")
        blobs[n] = b
    with os.fdopen(os.open(output, os.O_CREAT | os.O_WRONLY | os.O_EXCL, 0o600), "wb") as stream:
        with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for n, b in blobs.items():
                z.writestr(n, b)
            z.writestr("sha256.json", json.dumps({n: hashlib.sha256(b).hexdigest() for n, b in blobs.items()}))
    print("Private archive", output, "files", len(blobs))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("From the original repo root run python3 scripts/pack_alpha_evidence.py /private/path/alpha.zip")
    pack(Path.cwd(), Path(sys.argv[1]))
