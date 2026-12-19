#!/usr/bin/env python3
"""Export the Mac's DalalOS request ledgers for the shared credit ledger (no key, no market data).

This is the owner-approved export command, unchanged, kept as a file so it is tested:
    python3 scripts/export_dalalos_ledgers.py
It copies nine named fields per request, withholds any parameter value not on the published list, drops
anything whose name suggests a credential, stops if a cleaned line still looks sensitive, and leaves one
small file on the Desktop. Import it in the cloud with scripts/import_ledger_export.py.
"""
import glob, io, json, os, re, tarfile, time

ROOT = os.environ.get("QT_DALALOS_LEDGER_ROOT", "/Users/apple/QuantTermResearch")
OUT = os.path.expanduser("~/Desktop/dalalos_request_ledgers.tar.gz")

# Parameter names whose values may leave this Mac: DalalOS's published spec, plus two that QuantTerm's collector sends.
SAFE_PARAMS = set("""
adjusted days limit from to fields format page_chars id status name category symbol symbols series sector kind
subject timeline from_date to_date limit_per_name include_peers include_document_coverage min_weight
only_latest_results sort_by order metric metrics direction market result_type query family role genuine_only
include_undated detail snapshot_id ttm_revision statements only_failing_condition define screen scope for
document_type from_fy to_fy include_condition_counts include_column_scales growth_caution recent min max
""".split())
KNOWN_FIELDS = {"at", "path", "params", "status", "bytes", "sha256", "credits", "credits_basis", "headers"}
BASES = {"header", "meta", "worst_case", "no_response", "unknown"}
CREDIT_HEADER = "X-Dalalos-Credits-Charged"

SENSITIVE_NAME = re.compile(r"key|token|secret|auth|passw|bearer|cookie|session|signature|credential", re.I)
SECRET_WORD = re.compile(r"\bisk_|\bsk-|bearer|authorization|api[_-]?key|password|secret", re.I)
RUN = re.compile(r"[A-Za-z0-9_]{24,}")
LONG = re.compile(r"[A-Za-z0-9_\-]{40,}")
NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_\-]{0,39}")
VALUE = re.compile(r"[A-Za-z0-9 _.,:;&|/+\-<>=()%*!']{0,2000}")
PATH = re.compile(r"/[A-Za-z0-9_.\-/&%]{0,199}")
TIME = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:\d{2})?")
SHA = re.compile(r"[0-9a-f]{64}")
NUM = re.compile(r"\d{1,6}(\.\d+)?")
LEDGER = re.compile(r"dalalos-[A-Za-z0-9_.\-]{1,60}")


def looks_secret(text):
    if SECRET_WORD.search(text) or LONG.search(text):
        return True
    return any(re.search(r"\d", run) for run in RUN.findall(text))


def printable(name):
    return bool(NAME.fullmatch(name)) and not looks_secret(name)


def whole(v):
    return isinstance(v, int) and not isinstance(v, bool)


def plain(v):
    if v is None or isinstance(v, bool):
        return True
    if isinstance(v, (int, float)):
        return v == v and abs(v) < 1e15
    return isinstance(v, str) and bool(VALUE.fullmatch(v)) and not looks_secret(v)


def clean(row, seen):
    out = {"at": None, "path": None, "params": {}, "status": None, "bytes": None, "sha256": None,
           "credits": None, "credits_basis": None, "headers": {}, "withheld": []}
    for k in row:
        if k in KNOWN_FIELDS:
            continue
        if SENSITIVE_NAME.search(k):
            seen["sensitive"] += 1
        else:
            seen["fields"].add(k if printable(k) else "<other>")
    v = row.get("at")
    if isinstance(v, str) and TIME.fullmatch(v):
        out["at"] = v
    v = row.get("path")
    if isinstance(v, str) and PATH.fullmatch(v) and not looks_secret(v):
        out["path"] = v
    elif v is not None:
        out["withheld"].append("path")
    v = row.get("status")
    if whole(v) and -1 <= v <= 599:
        out["status"] = v
    v = row.get("bytes")
    if whole(v) and 0 <= v < 10 ** 12:
        out["bytes"] = v
    v = row.get("sha256")
    if isinstance(v, str) and SHA.fullmatch(v):
        out["sha256"] = v
    v = row.get("credits")
    if isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v < 10 ** 6:
        out["credits"] = v
    v = row.get("credits_basis")
    if isinstance(v, str) and v in BASES:
        out["credits_basis"] = v
    v = row.get("headers")
    if isinstance(v, dict):
        for k, charge in v.items():
            if k.lower() == CREDIT_HEADER.lower() and NUM.fullmatch(str(charge).strip()):
                out["headers"] = {CREDIT_HEADER: str(charge).strip()}
            elif SENSITIVE_NAME.search(k):
                seen["sensitive"] += 1
    v = row.get("params")
    if isinstance(v, dict):
        for k, value in v.items():
            if SENSITIVE_NAME.search(k):
                seen["sensitive"] += 1
                out["withheld"].append("param:<sensitive>")
            elif k in SAFE_PARAMS and plain(value):
                out["params"][k] = value
            else:
                label = k if printable(k) else "<other>"
                out["withheld"].append("param:" + label)
                seen["params"].add(label)
    elif v is not None:
        out["withheld"].append("params")
    return out


def checked_line(row):
    text = json.dumps(row, sort_keys=True)
    probe = text.replace(row["sha256"], "") if row["sha256"] else text
    return None if looks_secret(probe) else text


seen = {"fields": set(), "params": set(), "sensitive": 0}
files = sorted(glob.glob(os.path.join(ROOT, "dalalos-*", "requests.jsonl")))
if not files:
    raise SystemExit("No request ledgers found under %s. Nothing exported." % ROOT)
members, skipped = [], 0
manifest = {"format": "quantterm-dalalos-ledger-export/2",
            "exported_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "ledgers": {}}
for p in files:
    folder = os.path.dirname(p)
    name = os.path.basename(folder)
    if not LEDGER.fullmatch(name) or SECRET_WORD.search(name) or os.path.islink(folder) or os.path.islink(p):
        skipped += 1
        continue
    lines, months = [], {}
    stats = {"rows": 0, "unreadable_lines": 0, "rows_with_withheld_parts": 0}
    with open(p, encoding="utf-8", errors="replace") as fh:
        for number, raw in enumerate(fh, 1):
            if not raw.strip():
                continue
            try:
                row = json.loads(raw) if len(raw) < 1000000 else None
            except ValueError:
                row = None
            if not isinstance(row, dict):
                stats["unreadable_lines"] += 1
                continue
            safe = clean(row, seen)
            text = checked_line(safe)
            if text is None:
                raise SystemExit("STOPPED: %s line %d still looked sensitive after cleaning. Nothing was written."
                                 % (name, number))
            lines.append(text)
            stats["rows"] += 1
            stats["rows_with_withheld_parts"] += bool(safe["withheld"])
            charged = safe["headers"].get(CREDIT_HEADER)
            credits = int(float(charged)) if charged is not None else int(safe["credits"] or 0)
            month = safe["at"][:7] if safe["at"] else "unknown"
            months[month] = months.get(month, 0) + credits
    members.append((name + "/requests.jsonl", "\n".join(lines) + "\n"))
    manifest["ledgers"][name] = dict(stats, credits_by_month=months)
    print("%s: %d requests, %d credits, %d with withheld parts, %d unreadable lines"
          % (name, stats["rows"], sum(months.values()), stats["rows_with_withheld_parts"], stats["unreadable_lines"]))
if not members:
    raise SystemExit("No ledger passed the checks. Nothing exported.")
manifest["parameter_values_withheld"] = sorted(seen["params"])
manifest["fields_not_exported"] = sorted(seen["fields"])
manifest["sensitive_named_fields_dropped"] = seen["sensitive"]
manifest["folders_skipped"] = skipped
summary = json.dumps(manifest, indent=1, sort_keys=True) + "\n"
probe = summary
for name in manifest["ledgers"]:
    probe = probe.replace(name, "")
if looks_secret(probe):
    raise SystemExit("STOPPED: the summary looked sensitive. Nothing was written.")
members.append(("MANIFEST.json", summary))
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with tarfile.open(OUT, "w:gz") as tar:
    for member, text in members:
        data = text.encode("utf-8")
        info = tarfile.TarInfo(member)
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
print("Parameter values withheld (names only): %s" % (", ".join(manifest["parameter_values_withheld"]) or "none"))
print("Fields not exported (names only): %s" % (", ".join(manifest["fields_not_exported"]) or "none"))
print("Sensitive-named fields dropped: %d. Folders skipped: %d." % (seen["sensitive"], skipped))
print("Exported %d ledger(s) to %s" % (len(members) - 1, OUT))
