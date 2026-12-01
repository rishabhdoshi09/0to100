"""The in-tick shadow ledger v1 (spec 60e6ddcc..., deployed in collector 34ebdbb1) records only a hash of
shadow_upstox.py in its predictions and checks only its spec at run time. Any change to the files that decide
its predictions would therefore change the v1 series silently under the same identity (review 1 Dec). Until the
v1 series is retired, a collector redeploy must keep these bytes exactly; the successor with a complete
identity is a separately versioned series (docs/research/shadow_identity_migration_proposal.md)."""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V1_BYTES = {
    "research/prospective/shadow_upstox.py": "e324ac4ef4b7bbb4d1a9cbd2ce99326e3139a17951ded3608d87ba66dd5d51ba",
    "research/prospective/shadow.py": "84d8da6fe8d19d8ca594d9f8058ee986d76bfa70d47683867dc32a09cb322bac",
}
V1_SPEC_SHA256 = "60e6ddcc4546afb9d47779c6af994b1f8fc3c60281dcfe96723ec687d74ca143"


def test_v1_predictor_files_are_byte_identical_to_the_deployed_ones():
    for rel, sha in V1_BYTES.items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == sha, (
            f"{rel} changed: the in-tick v1 shadow series would change silently. Restore it, or retire v1 and "
            "start a separately versioned series (see the migration proposal).")


def test_v1_spec_is_the_registered_one():
    from research.prospective import shadow_upstox
    assert shadow_upstox.spec_sha256() == V1_SPEC_SHA256
