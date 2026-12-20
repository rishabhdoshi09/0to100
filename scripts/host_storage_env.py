#!/usr/bin/env python3
"""Print the macOS storage settings from the host env file as KEY=VALUE lines (never secrets).

The launchd service reads its storage identity (which sparsebundle backs the runtime) from the
host .env. A plain shell does not have it, and scripts/quantterm_storage_preflight.sh then falls
back to the OLD default image: with the working image mounted the identity check fails closed,
and with the volume absent it attaches the wrong image (16 Nov 2026). Release and setup wrappers
export these lines before the preflight so every path uses the same configured image.

Only the allow-listed storage keys are ever printed. Parsing matches
product.host_entrypoint.load_env_file: a value already in the environment wins, then the first
occurrence in the file. Python 3.8 compatible (setup_mac.sh runs the system python3).
"""
import os
import sys

STORAGE_KEYS = (
    "QT_STORAGE_EXTERNAL_VOLUME",
    "QT_STORAGE_BUNDLE",
    "QT_STORAGE_MOUNT",
    "QT_STORAGE_RUNTIME",
    "QT_RUNTIME_LINK",
    "QT_STORAGE_PREFLIGHT_REQUIRED",
    "QT_STORAGE_PREFLIGHT_STALE_DETACH",
)


def storage_exports(path, environ=None):
    """[(key, value)] for storage keys present in ``path`` and absent from ``environ``."""
    environ = os.environ if environ is None else environ
    try:
        with open(path, encoding="utf-8") as fh:
            rows = fh.read().splitlines()
    except FileNotFoundError:
        return []
    out, seen = [], set()
    for raw in rows:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key not in STORAGE_KEYS or key in seen or key in environ:
            continue
        seen.add(key)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if "\n" in value or "\0" in value:
            raise ValueError("invalid storage setting " + key)
        out.append((key, value))
    return out


def main(argv):
    if len(argv) != 2:
        print("usage: host_storage_env.py <host-env-file>", file=sys.stderr)
        return 2
    for key, value in storage_exports(argv[1]):
        print(key + "=" + value)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
