# Research-collector upgrade 6c88041f → 2804934b (results log: SEBI Integrated Filing)

**Owner approval required before execution.** Research-only agent
`com.quantterm.research.prospective`. No production service, ledger or
credential is touched.

## Why

The deployed collector logs results only from `corporates-financial-results`,
which has been near-silent since SEBI Integrated Filing began (12 rows for
an entire 2025 quarter). The upgrade adds paginated Integrated Filing
acquisition for a 7-day window each session, so 1 December onward is covered.
Freezes, outcomes, features, eligibility and CONFIG are unchanged.

## What changes

- New raw evidence `raw/if/<date>-pNNN-<sha12>.json.gz` (content-addressed,
  write-once) and a receipt field `if` with per-page status, digest,
  `totalCount`, unique filings, problems and `complete`. Completeness requires
  every page, a stable integer total, unique filing ids, a short final page and
  an unchanged raw page-1 re-read.
- New freeze field `identity_sha256`. `verify` follows freeze → receipt →
  every raw digest (sec, cm, ca, fr, integrated pages, identity).
- Results-log failures, malformed pages or near-deadline windows never block or
  delay a freeze. The 7-day overlap re-covers any incomplete day.

## Evidence

| Check | Result |
| --- | --- |
| Tests | 130 passed across collector, panel, events, overlay, H-INS-01, H-EAR and invariant suites |
| Independent review | 2 rounds on this upgrade: RC-01…07 and QT-RC-01…08, all reproduced and fixed; a representative disk-floor test on a backup-restored root then found a missing-`log/` crash, fixed with a test |
| Live NSE | 1,160/1,160 filings for the week to 13 Nov (12 pages + stable re-read); 21/21 to 27 Nov |
| Migration (copies of the live root and of the rehearsal root with the real 27 Nov freeze) | `verify ok` under 2804934b and under 6c88041f (rollback) in both directions |
| New-code tick on a copy of the live root | clean no-op (nothing due before Mon 18:30) |
| CI on 2804934b | see the approval message |

## Execute (after approval; any time before Mon 30 Nov 18:30 IST)

```sh
NEW=/Users/apple/QuantTermResearch/code-2804934b      # already staged, detached at 2804934b, clean
OLD=/Users/apple/QuantTermResearch/code-6c88041f
ROOT=/Users/apple/QuantTermResearch/prospective
PL=~/Library/LaunchAgents/com.quantterm.research.prospective.plist
cd $NEW && git rev-parse HEAD                          # must print 2804934b599ded35fef3fd9dd75da8b7c43200ce
cp $PL /Users/apple/QuantTermResearch/jobs/prospective.plist.6c88041f      # rollback copy
cd $NEW && PYTHONPATH=$NEW /Users/apple/0to100/.venv/bin/python -m research.prospective backup --root $ROOT \
    --dest /Volumes/Expansion/QuantTermResearch/prospective-backup
launchctl bootout gui/$(id -u)/com.quantterm.research.prospective
sed -e "s#__CODE__#$NEW#g" -e "s#__ROOT__#$ROOT#g" $NEW/deploy/launchd/com.quantterm.research.prospective.plist > $PL
plutil -lint $PL && launchctl bootstrap gui/$(id -u) $PL
# verify: first tick exit 0, no errors, verify ok
launchctl print gui/$(id -u)/com.quantterm.research.prospective | grep -E "state|last exit"
cd $NEW && PYTHONPATH=$NEW /Users/apple/0to100/.venv/bin/python -m research.prospective verify --root $ROOT
```

## Rollback

```sh
launchctl bootout gui/$(id -u)/com.quantterm.research.prospective
cp /Users/apple/QuantTermResearch/jobs/prospective.plist.6c88041f ~/Library/LaunchAgents/com.quantterm.research.prospective.plist
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.quantterm.research.prospective.plist
```

Receipts written by 2804934b remain readable and verifiable by 6c88041f (verified on copies). Limitation:
research code at 6c88041f cannot parse gzip `raw/if` pages; analyses must use ≥2804934b readers. No data
is deleted by either direction.
