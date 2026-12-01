"""Code identity of a registered prospective process: every first-party module it can execute.

Generalises the research ledger's identity (``shadow_research.code_closure``, fixed at 67413c82 after the
1 Dec review) to any entry module: the transitive imports read from the SOURCE (``ast``), every dotted prefix
included (importing ``a.b.c`` runs ``a/__init__.py`` and ``a/b/__init__.py``), relative imports resolved
against the importing package. Third-party packages do not resolve under the repository root and are excluded;
the interpreter and numerical-library versions are RECORDED by ``environment`` (not hashed).

The v3 ledger keeps its own copy (its registered identity must not move); new ledgers use this module.
"""
from __future__ import annotations

import ast
import functools
import hashlib
import platform
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _module_file(root: Path, name: str) -> Path | None:
    p = root.joinpath(*name.split("."))
    if p.with_suffix(".py").is_file():
        return p.with_suffix(".py")
    return p / "__init__.py" if (p / "__init__.py").is_file() else None


def _prefixes(name: str) -> list[str]:
    parts = name.split(".")
    return [".".join(parts[:i]) for i in range(1, len(parts) + 1)]


@functools.lru_cache(maxsize=8192)
def _imports(path: str, mtime_ns: int, ctime_ns: int, size: int) -> tuple:
    out = []
    for node in ast.walk(ast.parse(Path(path).read_bytes())):
        if isinstance(node, ast.ImportFrom):
            out.append((node.level, node.module or "", tuple(a.name for a in node.names)))
        elif isinstance(node, ast.Import):
            out.extend((0, a.name, ()) for a in node.names)
    return tuple(out)


def closure(entry: str, root: Path | None = None) -> list[str]:
    root = Path(root) if root is not None else REPO
    seen: dict[str, None] = {}
    todo = _prefixes(entry)
    while todo:
        name = todo.pop()
        f = _module_file(root, name)
        if f is None or str(f) in seen:
            continue
        seen[str(f)] = None
        package = name if f.name == "__init__.py" else name.rpartition(".")[0]
        st = f.stat()
        for level, module, names in _imports(str(f), st.st_mtime_ns, st.st_ctime_ns, st.st_size):
            if level:
                parts = package.split(".") if package else []
                mod = ".".join(parts[:len(parts) - (level - 1)] + ([module] if module else []))
            else:
                mod = module
            if mod:
                todo += _prefixes(mod) + [f"{mod}.{n}" for n in names]
    return sorted(str(Path(f).relative_to(root)) for f in seen)


def sha256(entry: str, root: Path | None = None) -> str:
    root = Path(root) if root is not None else REPO
    h = hashlib.sha256()
    for rel in closure(entry, root):
        h.update(rel.encode() + b"\0" + (root / rel).read_bytes() + b"\0")
    return h.hexdigest()


def environment() -> dict:
    import numpy as np
    import pandas as pd
    env = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__}
    try:
        import scipy
        env["scipy"] = scipy.__version__
    except ImportError:
        env["scipy"] = None
    return env
