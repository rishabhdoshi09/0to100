"""The release and setup wrappers use the host's configured storage image, never the old default.

A plain shell lacks QT_STORAGE_BUNDLE (it lives in the host .env). Without it the storage
preflight falls back to ``$EXTERNAL_VOLUME/QuantTermStorage.sparsebundle``: with the working image
mounted, verify/rollback fail closed every time; with the volume absent, it attaches the wrong image
(the 16 Nov 2026 incident). Every host command here is a stub: nothing is attached, stopped or started.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from host_storage_env import STORAGE_KEYS, storage_exports  # noqa: E402

WORKING = "/Volumes/Expansion/QuantTermStorage_WORKING_20261107.sparsebundle"


def _env_file(tmp_path: Path, text: str) -> Path:
    path = tmp_path / ".env"
    path.write_text(text, encoding="utf-8")
    return path


def test_only_storage_keys_are_exported_and_parsing_matches_the_service(tmp_path):
    env = _env_file(tmp_path, "\n".join([
        "# comment",
        "KITE_API_SECRET=never-printed",
        "TELEGRAM_BOT_TOKEN=never-printed",
        f"export QT_STORAGE_BUNDLE='{WORKING}'",
        "QT_STORAGE_BUNDLE=/second/occurrence/ignored.sparsebundle",
        'QT_RUNTIME_LINK="/Users/x/Library/Application Support/QuantTerm/runtime"',
        "QT_STORAGE_MOUNT=/Volumes/QuantTermStorage",
        "QT_STORAGE_PREFLIGHT_STALE_DETACH=1",
        "not a setting",
    ]))
    out = dict(storage_exports(env, environ={}))
    assert out == {
        "QT_STORAGE_BUNDLE": WORKING,
        "QT_RUNTIME_LINK": "/Users/x/Library/Application Support/QuantTerm/runtime",
        "QT_STORAGE_MOUNT": "/Volumes/QuantTermStorage",
        "QT_STORAGE_PREFLIGHT_STALE_DETACH": "1",
    }
    assert set(out) <= set(STORAGE_KEYS)
    # A value the caller already exported wins, exactly like product.host_entrypoint.load_env_file.
    assert "QT_STORAGE_BUNDLE" not in dict(storage_exports(env, environ={"QT_STORAGE_BUNDLE": "/explicit"}))
    assert storage_exports(tmp_path / "absent", environ={}) == []


def test_cli_never_prints_secrets(tmp_path):
    env = _env_file(tmp_path, f"KITE_ACCESS_TOKEN=tok-123\nQT_STORAGE_BUNDLE={WORKING}\n")
    proc = subprocess.run([sys.executable, str(ROOT / "scripts" / "host_storage_env.py"), str(env)],
                          capture_output=True, text=True, env={"PATH": os.environ.get("PATH", "")}, timeout=30)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.splitlines() == [f"QT_STORAGE_BUNDLE={WORKING}"]
    assert "tok-123" not in proc.stdout + proc.stderr


def _stub_bin(tmp_path: Path) -> Path:
    """uname says Darwin; every host mutator is a recording failure, never the real tool."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stubs = {"uname": "echo Darwin"}
    for tool in ("launchctl", "hdiutil", "diskutil", "pkill", "killall", "pmset", "git", "curl"):
        stubs[tool] = f'echo "{tool} $*" >> "{tmp_path}/host-calls.log"; exit 97'
    for name, body in stubs.items():
        path = bin_dir / name
        path.write_text("#!/bin/bash\n" + body + "\n")
        path.chmod(0o700)
    return bin_dir


def _recording_preflight(scripts: Path, tmp_path: Path) -> None:
    # Records which image it was asked to verify and the keys it received, then fails closed (78)
    # so nothing after the preflight can run.
    (scripts / "quantterm_storage_preflight.sh").write_text(
        f'echo "$QT_STORAGE_BUNDLE" > "{tmp_path}/preflight-bundle"\n'
        f'env > "{tmp_path}/preflight-env"\n'
        "exit 78\n")


def _clean_env(tmp_path: Path, bin_dir: Path) -> dict:
    keep = {k: v for k, v in os.environ.items() if k in ("HOME", "LANG", "LC_ALL", "TMPDIR")}
    keep.update(PATH=str(bin_dir) + os.pathsep + os.environ.get("PATH", ""), PYTHONPATH="")
    return keep


@pytest.mark.parametrize("configured", [True, False])
def test_release_wrapper_preflights_the_configured_image_or_refuses(tmp_path, configured):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    shutil.copy2(ROOT / "scripts" / "quantterm_release.sh", scripts)
    shutil.copy2(ROOT / "scripts" / "host_storage_env.py", scripts)
    _recording_preflight(scripts, tmp_path)
    _env_file(tmp_path, "KITE_API_SECRET=never-exported\n"
                        + (f"QT_STORAGE_BUNDLE={WORKING}\n" if configured else "QT_STORAGE_MOUNT=/Volumes/QuantTermStorage\n"))
    bin_dir = _stub_bin(tmp_path)
    env = _clean_env(tmp_path, bin_dir)
    env["PYTHON"] = sys.executable
    for cmd in ("verify", "rollback"):
        (tmp_path / "preflight-bundle").unlink(missing_ok=True)
        proc = subprocess.run(["bash", "scripts/quantterm_release.sh", cmd, str(tmp_path / "backup")],
                              cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30)
        if configured:
            assert proc.returncode == 78, proc.stderr
            assert (tmp_path / "preflight-bundle").read_text().strip() == WORKING
            assert "never-exported" not in (tmp_path / "preflight-env").read_text()
        else:
            assert proc.returncode == 1, proc.stderr
            assert "refusing to guess the storage image" in proc.stderr
            assert not (tmp_path / "preflight-bundle").exists()
    assert not (tmp_path / "host-calls.log").exists()


def test_setup_mac_uses_the_configured_image_from_env(tmp_path):
    app = tmp_path / "app"
    (app / "deploy").mkdir(parents=True)
    (app / "scripts").mkdir()
    shutil.copy2(ROOT / "deploy" / "setup_mac.sh", app / "deploy")
    shutil.copy2(ROOT / "scripts" / "host_storage_env.py", app / "scripts")
    _recording_preflight(app / "scripts", tmp_path)
    # A decoy launchd controller: if setup ever got past the preflight it would record, never act.
    (app / "product").mkdir()
    (app / "product" / "__init__.py").touch()
    (app / "product" / "launchd_control.py").write_text(
        f"open({str(tmp_path / 'reached-launchd')!r}, 'w').close()\nraise SystemExit(99)\n")
    _env_file(app, f"KITE_API_SECRET=never-exported\nQT_STORAGE_BUNDLE={WORKING}\n")
    bin_dir = _stub_bin(tmp_path)
    env = _clean_env(tmp_path, bin_dir)
    env["QT_SYSTEM_PYTHON"] = sys.executable
    proc = subprocess.run(["bash", str(app / "deploy" / "setup_mac.sh")], cwd=tmp_path, env=env,
                          capture_output=True, text=True, timeout=30)
    assert proc.returncode == 78, proc.stderr
    assert (tmp_path / "preflight-bundle").read_text().strip() == WORKING
    assert "never-exported" not in (tmp_path / "preflight-env").read_text()
    assert not (tmp_path / "reached-launchd").exists()
    assert not (tmp_path / "host-calls.log").exists()
