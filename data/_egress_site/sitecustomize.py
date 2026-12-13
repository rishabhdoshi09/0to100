"""Install QuantTerm's egress guard in every descendant Python process.

``data.egress_guard.install()`` puts this directory first on ``PYTHONPATH``, so a
child interpreter started by a guarded process (``sys.executable -m ...``, a
``-c`` probe, an isolated acquisition child) imports this module at start-up and
is guarded before any of its own code runs.

* If ``import data`` already resolves to QuantTerm's package, the canonical
  ``data.egress_guard`` is installed (one guard instance in the process).
* Otherwise the guard is loaded from this repository under a private package
  name, so a child with its own ``data`` module keeps it; ``sys.path`` is not
  changed. If that child later imports ``data.egress_guard`` from the repository,
  the import returns this installed copy (still one guard instance).
* If the guard cannot be installed, the child exits (status 70). ``site`` would
  otherwise print "Error in sitecustomize" and run the child unguarded.

This file shadows any other ``sitecustomize`` on the path, so it runs the next
one afterwards (interpreter builds often ship their own).
Not covered by this hook: ``python -I``/``-E``/``-S`` and children given an empty
environment. Those are guarded once they import QuantTerm's ``data`` package, which
installs the guard on import (13 Dec 2026), and network-capable entry points also call
``install()`` themselves.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))
_OURS = os.path.join(_REPO, "data")
_PRIVATE = "_quantterm_egress_data"


def _guard_module():
    import importlib
    import importlib.util

    spec = importlib.util.find_spec("data")
    locations = list(getattr(spec, "submodule_search_locations", None) or []) if spec else []
    if any(os.path.abspath(p) == _OURS for p in locations):
        return importlib.import_module("data.egress_guard")
    if _PRIVATE not in sys.modules:
        pspec = importlib.util.spec_from_file_location(
            _PRIVATE, os.path.join(_OURS, "__init__.py"), submodule_search_locations=[_OURS])
        pkg = importlib.util.module_from_spec(pspec)
        sys.modules[_PRIVATE] = pkg
        pspec.loader.exec_module(pkg)
    return importlib.import_module(_PRIVATE + ".egress_guard")


def _chain_next_sitecustomize() -> None:
    from importlib.machinery import PathFinder
    from importlib.util import module_from_spec

    rest = [p for p in sys.path if os.path.abspath(p or os.curdir) != _HERE]
    spec = PathFinder.find_spec("sitecustomize", rest)
    if spec is None or spec.origin is None or os.path.abspath(spec.origin) == os.path.abspath(__file__):
        return
    module = module_from_spec(spec)
    spec.loader.exec_module(module)


try:
    _guard_module().install()
except BaseException as _exc:  # noqa: BLE001 - fail closed, whatever went wrong
    sys.stderr.write(f"QuantTerm egress guard could not be installed in this child process "
                     f"({type(_exc).__name__}: {_exc}); refusing to run unguarded\n")
    sys.stderr.flush()
    os._exit(70)

_chain_next_sitecustomize()
