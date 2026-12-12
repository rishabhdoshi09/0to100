"""Install QuantTerm's egress guard in every descendant Python process.

``data.egress_guard.install()`` puts this directory first on ``PYTHONPATH``, so a
child interpreter started by a guarded process (``sys.executable -m ...``, a
``-c`` probe, an isolated acquisition child) imports this module at start-up and
is guarded before any of its own code runs. A source that is not PERMITTED is
refused in the child exactly as in the parent.

This file shadows any other ``sitecustomize`` on the path, so it runs the next
one it finds afterwards (the interpreter's own, if any). If the guard cannot be
imported, the child fails to start: an unguarded child is the defect this exists
to prevent.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))

if _REPO not in sys.path:
    sys.path.append(_REPO)

from data import egress_guard as _egress_guard  # noqa: E402

_egress_guard.install()


def _chain_next_sitecustomize() -> None:
    from importlib.machinery import PathFinder
    from importlib.util import module_from_spec

    rest = [p for p in sys.path if os.path.abspath(p or os.curdir) != _HERE]
    spec = PathFinder.find_spec("sitecustomize", rest)
    if spec is None or spec.origin is None or os.path.abspath(spec.origin) == os.path.abspath(__file__):
        return
    module = module_from_spec(spec)
    spec.loader.exec_module(module)


_chain_next_sitecustomize()
