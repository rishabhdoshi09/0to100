"""One DalalOS credit ledger shared by the cloud workspace and the Mac. It holds requests and costs, never market data.

Layout under the ledger root (QT_DALALOS_LEDGER_ROOT), which the existing client already sums by month:
    dalalos-<purpose>/requests.jsonl          this machine's own ledgers (written by research.sources.dalalos_client)
    dalalos-<other machine>-<purpose>/...     the other machine's ledgers, imported from its export (requests only)

Rules enforced before any purchase (authorise):
  1. No cloud purchase until the Mac's ledgers have been imported.
  2. A request the shared ledger already shows as bought is never bought again: its stored body is restored if
     it is here; if it is not here the caller must look on the other machine and in the private copy, and stop.
  3. Buying again always needs the owner's confirmation (never automatic).
  4. Budget: the Mac's unspent forward-collection reserve for the month comes first, then the monthly cap across
     both machines (17,000), then the cloud's own total (5,000).
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import tarfile
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

EXPORT_FORMAT = "quantterm-dalalos-ledger-export/2"
CLOUD_TOTAL_CAP = 5_000
MAC_FORWARD_RESERVE = 500
MAC_FORWARD_LEDGER = "dalalos-forward-delivery"
MONTHLY_CAP = 17_000
CREDIT_HEADER = "x-dalalos-credits-charged"
_LEDGER_NAME = re.compile(r"dalalos-[A-Za-z0-9_.\-]{1,60}")
_SHA = re.compile(r"[0-9a-f]{64}")

RESTORE, BUY, FIND_COPY, NEEDS_OWNER, BLOCKED, REFUSED = "RESTORE", "BUY", "FIND_COPY", "NEEDS_OWNER_CONFIRMATION", "BLOCKED", "REFUSED_BUDGET"


def ledger_root() -> Path:
    return Path(os.environ.get("QT_DALALOS_LEDGER_ROOT") or "/Users/apple/QuantTermResearch")


def machine() -> str:
    return (os.environ.get("QT_MACHINE") or ("mac" if str(ledger_root()).startswith("/Users/") else "cloud")).lower()


def fingerprint(path: str, params: dict | None) -> str:
    """Identity of a request: the route and its parameters (order-free). The key is never part of it."""
    blob = json.dumps({"path": str(path), "params": {str(k): params[k] for k in sorted(params or {})}}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def _credits(row: dict) -> int:
    for k, v in (row.get("headers") or {}).items():
        if str(k).lower() == CREDIT_HEADER and str(v).strip():
            return int(float(v))
    return int(row.get("credits") or 0)


@dataclass
class Decision:
    action: str
    reason: str
    existing: list = field(default_factory=list)
    body_path: str | None = None

    @property
    def may_buy(self) -> bool:
        return self.action == BUY


class SharedLedger:
    def __init__(self, root: Path | None = None, this_machine: str | None = None):
        self.root = Path(root) if root else ledger_root()
        self.machine = (this_machine or machine()).lower()
        self.other = "mac" if self.machine == "cloud" else "cloud"

    # ------------------------------------------------------------ reading --
    def ledgers(self) -> list[Path]:
        return sorted(self.root.glob("dalalos-*/requests.jsonl"))

    def is_imported(self, ledger: Path) -> bool:
        return (ledger.parent / "IMPORTED_FROM").exists()

    def rows(self):
        for p in self.ledgers():
            src = (p.parent / "IMPORTED_FROM").read_text().strip() if self.is_imported(p) else self.machine
            with open(p, encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        try:
                            row = json.loads(line)
                        except ValueError:
                            continue
                        yield src, p.parent.name, row

    def imported_from_other(self) -> bool:
        return any(self.is_imported(p) for p in self.ledgers())

    def month_total(self, month: str | None = None) -> int:
        month = month or datetime.now(timezone.utc).strftime("%Y-%m")
        return sum(_credits(r) for _, _, r in self.rows() if str(r.get("at", ""))[:7] == month)

    def spent_by(self, who: str, month: str | None = None) -> int:
        return sum(_credits(r) for src, _, r in self.rows() if src == who and (month is None or str(r.get("at", ""))[:7] == month))

    def mac_forward_spent(self, month: str) -> int:
        return sum(_credits(r) for src, name, r in self.rows()
                   if name.endswith(MAC_FORWARD_LEDGER.replace("dalalos-", "")) and str(r.get("at", ""))[:7] == month)

    def find(self, path: str, params: dict | None) -> list[dict]:
        """Earlier successful purchases of the same request, on either machine."""
        fp = fingerprint(path, params)
        out = []
        for src, name, r in self.rows():
            if r.get("status") != 200 or not r.get("sha256"):
                continue
            if r.get("path") == path and not r.get("withheld") and fingerprint(path, r.get("params") or {}) == fp:
                out.append({"machine": src, "ledger": name, "at": r.get("at"), "sha256": r["sha256"], "credits": _credits(r), "exact": True})
            elif r.get("withheld") and (r.get("path") in (path, None)):
                out.append({"machine": src, "ledger": name, "at": r.get("at"), "sha256": r["sha256"], "credits": _credits(r), "exact": False,
                            "note": "the other machine withheld part of this request, so it may or may not be the same one"})
        return out

    def body(self, sha: str) -> Path | None:
        """Where a purchased response is stored on this machine, if it is (own ledgers, or a restored private copy)."""
        if not _SHA.fullmatch(sha or ""):
            return None
        for d in list(self.root.glob("dalalos-*/raw")) + [self.root / "private-copy" / "raw"]:
            p = d / f"{sha}.json.gz"
            if p.exists():
                return p
        return None

    # ---------------------------------------------------------- authorise --
    def authorise(self, path: str, params: dict | None, worst_case: int, *, owner_confirmed_repurchase: bool = False,
                  now: datetime | None = None) -> Decision:
        now = now or datetime.now(timezone.utc)
        month = now.strftime("%Y-%m")
        if self.machine == "cloud" and not self.imported_from_other():
            return Decision(BLOCKED, "the Mac's request ledgers have not been imported yet; the cloud buys nothing before that")
        found = self.find(path, params)
        exact = [f for f in found if f["exact"]]
        for f in exact:
            p = self.body(f["sha256"])
            if p is not None:
                return Decision(RESTORE, f"already bought on {f['at']} ({f['machine']}); restored from the stored copy at no cost", exact, str(p))
        if exact and not owner_confirmed_repurchase:
            return Decision(FIND_COPY, f"already bought on {exact[0]['at']} ({exact[0]['machine']}) but the stored copy is not on this machine: "
                                       "bring it from the other machine or the private copy; it is not bought again", exact)
        if found and not exact and not owner_confirmed_repurchase:
            return Decision(NEEDS_OWNER, "a request on this route was bought on the other machine with parameters withheld from the export; "
                                         "buying it here needs the owner's confirmation", found)
        reserve_left = max(0, MAC_FORWARD_RESERVE - self.mac_forward_spent(month)) if self.machine == "cloud" else 0
        total = self.month_total(month)
        if total + worst_case + reserve_left > MONTHLY_CAP:
            return Decision(REFUSED, f"monthly cap {MONTHLY_CAP:,}: {total:,} spent on both machines, {reserve_left:,} reserved for the Mac's "
                                     f"forward collection, this request up to {worst_case:,}")
        if self.machine == "cloud" and self.spent_by("cloud") + worst_case > CLOUD_TOTAL_CAP:
            return Decision(REFUSED, f"cloud total cap {CLOUD_TOTAL_CAP:,}: {self.spent_by('cloud'):,} spent, this request up to {worst_case:,}")
        return Decision(BUY, "not bought before on either machine and inside every budget" if not found else "repurchase confirmed by the owner", found)

    # ------------------------------------------------------ import/export --
    def import_export(self, tar_path: str | Path) -> dict:
        """Import the other machine's ledger export (requests only). Replaces any earlier import of the same ledger."""
        with tarfile.open(tar_path, "r:gz") as tar:
            members = {m.name: m for m in tar.getmembers() if m.isfile()}
            if "MANIFEST.json" not in members:
                raise ValueError("not a QuantTerm ledger export: MANIFEST.json missing")
            manifest = json.loads(tar.extractfile(members["MANIFEST.json"]).read())
            if manifest.get("format") != EXPORT_FORMAT:
                raise ValueError(f"unsupported export format {manifest.get('format')!r}")
            report = {"format": EXPORT_FORMAT, "exported_at": manifest.get("exported_at"), "from": self.other, "ledgers": {}}
            for name, m in members.items():
                if name == "MANIFEST.json":
                    continue
                ledger, _, fname = name.partition("/")
                if fname != "requests.jsonl" or not _LEDGER_NAME.fullmatch(ledger) or m.size > 200_000_000:
                    raise ValueError(f"unexpected member in the export: {name!r}")
                rows, credits, bad = [], {}, 0
                for line in tar.extractfile(m).read().decode("utf-8", "replace").splitlines():
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except ValueError:
                        bad += 1
                        continue
                    rows.append(json.dumps(row, sort_keys=True))
                    mth = str(row.get("at") or "unknown")[:7]
                    credits[mth] = credits.get(mth, 0) + _credits(row)
                declared = (manifest.get("ledgers") or {}).get(ledger, {}).get("credits_by_month")
                if declared is not None and {k: int(v) for k, v in declared.items()} != credits:
                    raise ValueError(f"{ledger}: credits in the file do not match its manifest; nothing imported")
                dest = self.root / f"dalalos-{self.other}-{ledger[len('dalalos-'):]}"
                dest.mkdir(parents=True, exist_ok=True)
                tmp = dest / "requests.jsonl.tmp"
                tmp.write_text("\n".join(rows) + ("\n" if rows else ""))
                os.replace(tmp, dest / "requests.jsonl")
                (dest / "IMPORTED_FROM").write_text(self.other + "\n")
                report["ledgers"][ledger] = {"rows": len(rows), "unreadable": bad, "credits_by_month": credits}
        report["month_total_now"] = self.month_total()
        (self.root / "last_import.json").write_text(json.dumps(dict(report, imported_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), indent=1))
        return report

    def export(self, out: str | Path) -> dict:
        """This machine's own request ledgers for the other machine: nine fields a row, no bodies, no key."""
        keep = ("at", "path", "params", "status", "bytes", "sha256", "credits", "credits_basis")
        manifest = {"format": EXPORT_FORMAT, "exported_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "ledgers": {}}
        members = []
        for p in self.ledgers():
            if self.is_imported(p):
                continue
            lines, months = [], {}
            for line in p.read_text().splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                row = {k: r.get(k) for k in keep}
                row["headers"] = {k: v for k, v in (r.get("headers") or {}).items() if str(k).lower() == CREDIT_HEADER}
                row["withheld"] = []
                lines.append(json.dumps(row, sort_keys=True))
                mth = str(r.get("at") or "unknown")[:7]
                months[mth] = months.get(mth, 0) + _credits(r)
            members.append((p.parent.name + "/requests.jsonl", "\n".join(lines) + "\n"))
            manifest["ledgers"][p.parent.name] = {"rows": len(lines), "credits_by_month": months}
        members.append(("MANIFEST.json", json.dumps(manifest, indent=1, sort_keys=True) + "\n"))
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(out, "w:gz") as tar:
            for name, text in members:
                data = text.encode()
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
        return manifest

    def status(self) -> dict:
        month = datetime.now(timezone.utc).strftime("%Y-%m")
        own = [p.parent.name for p in self.ledgers() if not self.is_imported(p)]
        imp = [p.parent.name for p in self.ledgers() if self.is_imported(p)]
        return {"machine": self.machine, "root": str(self.root), "month": month, "month_total_both_machines": self.month_total(month),
                "monthly_cap": MONTHLY_CAP, "cloud_total_spent": self.spent_by("cloud"), "cloud_total_cap": CLOUD_TOTAL_CAP,
                "mac_forward_reserve_left": max(0, MAC_FORWARD_RESERVE - self.mac_forward_spent(month)),
                "own_ledgers": own, "imported_ledgers": imp, "other_machine_imported": bool(imp),
                "purchases_allowed": bool(imp) if self.machine == "cloud" else True,
                "holds_market_data": False}
