"""DalalOS credit accounting (18 Dec 2026): case-insensitive charges, hard caps across every ledger, no key leak."""
import json

import pytest

from research.sources import dalalos_client as D


@pytest.fixture()
def env(tmp_path, monkeypatch):
    envf = tmp_path / ".env"
    envf.write_text("OTHER=1\nDALALOS_API_KEY=sk-test-SECRET\n")
    monkeypatch.setattr(D, "ENV_FILE", envf)
    monkeypatch.setattr(D, "_read_key", lambda env_file=envf: "sk-test-SECRET")
    return tmp_path


def _transport(headers, body=None, status=200):
    def t(url, params):
        return status, json.dumps(body if body is not None else {"status": "ok", "data": {}}).encode(), headers
    return t


@pytest.mark.parametrize("hdr", [{"X-Dalalos-Credits-Charged": "3"}, {"X-DalalOS-Credits-Charged": "3"},
                                 {"x-dalalos-credits-charged": "3"}])
def test_the_charge_is_read_whatever_the_header_casing(env, hdr):
    c = D.Client(env / "dalalos-a", cap=100, min_interval_s=0, root=env)
    _, _, row = c.get("/security-history/X", worst_case=5, _transport=_transport(hdr))
    assert row["credits"] == 3 and row["credits_basis"] == "header" and c.spent() == 3


def test_meta_is_the_fallback_and_an_unknown_charge_books_the_worst_case(env):
    c = D.Client(env / "dalalos-a", cap=100, min_interval_s=0, root=env)
    _, _, r1 = c.get("/x", worst_case=4, _transport=_transport({}, {"meta": {"credits_charged": 2}}))
    _, _, r2 = c.get("/x", worst_case=4, _transport=_transport({}))
    assert (r1["credits"], r1["credits_basis"]) == (2, "meta")
    assert (r2["credits"], r2["credits_basis"]) == (4, "worst_case")
    assert c.spent() == 6


def test_the_purpose_cap_refuses_before_the_call(env):
    calls = []
    c = D.Client(env / "dalalos-a", cap=5, min_interval_s=0, root=env)
    t = lambda u, p: (calls.append(u), (200, b"{}", {"X-Dalalos-Credits-Charged": "3"}))[1]
    c.get("/x", worst_case=3, _transport=t)
    with pytest.raises(D.CreditCapExceeded):
        c.get("/x", worst_case=3, _transport=t)
    assert len(calls) == 1


def test_the_monthly_cap_counts_every_ledger_including_old_undercounted_ones(env, monkeypatch):
    old = env / "dalalos-old"
    old.mkdir()
    from datetime import datetime, timezone
    now = datetime.now(timezone.utc).isoformat()
    # an old-client row: credits booked 0, header says 9
    (old / "requests.jsonl").write_text(json.dumps({"at": now, "credits": 0,
                                                    "headers": {"X-Dalalos-Credits-Charged": "9"}}) + "\n")
    assert D.month_total(env) == 9
    monkeypatch.setattr(D, "ALL_LEDGERS_MONTHLY_CAP", 10)
    c = D.Client(env / "dalalos-new", cap=100, min_interval_s=0, root=env)
    with pytest.raises(D.CreditCapExceeded, match="all DalalOS ledgers"):
        c.get("/x", worst_case=2, _transport=_transport({"X-Dalalos-Credits-Charged": "1"}))
    rec = D.reconcile(env)
    m = now[:7]
    assert rec["dalalos-old"][m] == {"booked": 0, "from_headers": 9}


def test_a_lifetime_cap_spans_months(env):
    c = D.Client(env / "dalalos-backfill", cap=4, cap_period="lifetime", min_interval_s=0, root=env)
    c.ledger.write_text(json.dumps({"at": "2026-11-30T00:00:00+00:00", "credits": 3, "headers": {}}) + "\n")
    with pytest.raises(D.CreditCapExceeded):
        c.get("/x", worst_case=2, _transport=_transport({"X-Dalalos-Credits-Charged": "2"}))


def test_the_key_never_reaches_the_ledger_or_raw_store(env):
    c = D.Client(env / "dalalos-a", cap=100, min_interval_s=0, root=env)
    def boom(u, p):
        raise ConnectionError("failed with Authorization: Bearer sk-test-SECRET")
    c.get("/x", worst_case=1, _transport=boom)
    blob = c.ledger.read_text() + "".join(p.read_bytes().decode("latin-1") for p in (c.ledger_dir / "raw").iterdir())
    import gzip
    raw = "".join(gzip.decompress(p.read_bytes()).decode() for p in (c.ledger_dir / "raw").iterdir())
    assert "sk-test-SECRET" not in blob and "sk-test-SECRET" not in raw
    assert json.loads(c.ledger.read_text().splitlines()[-1])["credits"] == 0      # no response, nothing charged


def test_a_ledger_outside_the_monthly_scan_is_refused(env):
    with pytest.raises(ValueError):
        D.Client(env / "backfill", cap=10, root=env)
