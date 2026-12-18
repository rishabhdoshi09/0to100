# QuantTerm: install and daily operation (release candidate, 18 Dec 2026)

Live broker execution is locked. Everything below is paper trading and research.

## Install on the Mac (one command)

After the release is saved to GitHub as a branch (name it, for example, `e3/integration-20261218`):

```bash
cd ~/0to100 && git fetch origin && git checkout e3/integration-20261218 && bash scripts/quantterm_release.sh install
```

What it does, in order: checks the external storage, stops the desk, backs up the paper and learning state
(prints the backup folder), adds `QT_PAPER_EXPLORATION_MAX_PER_DAY=8` to `.env` if absent, installs and starts
the services, then verifies the running desk. Telegram and Zerodha settings already in `.env` are reused.

Optional settings in `.env`:

| Setting | Meaning | Default |
| --- | --- | --- |
| `QT_PAPER_EXPLORATION_MAX_PER_DAY` | Cap on exploration paper trades a day (equities and index F&O together) | 8 after install |
| `QT_NATIVE_LIFECYCLE_ROOT` | Folder of the overnight research journal, shown on the desk | not set |
| `QT_FUT_GAP_PCT` | Gap allowance added to planned futures risk, % of entry price | 0.5 |
| `QT_FNO_PAPER_UNDERLYINGS` | Underlyings the F&O paper book may trade | `NIFTY,BANKNIFTY` |

## Verify, back up, roll back

```bash
bash scripts/quantterm_release.sh verify                  # read-only checks of the running desk
bash scripts/quantterm_release.sh verify --telegram-test  # also sends ONE Telegram test message
bash scripts/quantterm_release.sh lifecycle               # fixture proof: each strategy predicts, settles, learns
bash scripts/quantterm_release.sh backup                  # prints the backup folder
bash scripts/quantterm_release.sh rollback <backup_folder>  # stop, restore state and its commit, start, verify
```

## Daily routine

| When (IST) | What happens | Your action |
| --- | --- | --- |
| 07:30 to 09:00 | Services already running; broker session check and data refresh | Open the desk (`http://127.0.0.1:5173`), press **Connect Zerodha**, log in once |
| 09:00 to 09:10 | Pre-market scan; readiness and market report on the desk and Telegram | Read; nothing to do |
| 09:30 to 15:15 | Scan every 15 minutes; top five with lane and state; qualifying exploration trades are paper traded (at most 8 a day); index F&O loop runs options then futures | None. NO TRADE is a valid day |
| 18:05 to 20:00 | After official prices are published: positions settle, the book reconciles, the scorecard settles from official closes, the day's paper P&L goes to Telegram | Read the P&L message |
| Overnight | Learning cycle, research cycle, prospective lanes (v4 to v6), native research loop | None |
| Next morning | Desk shows what was learned and rejected | Read |

If something looks wrong: `bash scripts/quantterm_release.sh status`, then `verify`. To stop: `bash scripts/quantterm_release.sh stop`.

## What the desk will and will not tell you

- **VALIDATED** lane is empty: no strategy has passed its registered test.
- **EXPLORATION** cards are unproven experimental paper trades. They show "insufficient evidence" instead of a
  probability or expectancy.
- **SHADOW** results commit no capital. Index futures whose broker margin cannot be read are recorded here as
  simulations on an assumed 13% margin.
- The top-five-versus-universe scorecard gives no verdict before 20 settled sessions.

## Index futures paper limits (owner decision, 18 Dec 2026)

Margin at most 10% of capital per index (broker margin calculator); notional at most 25% per index; gross F&O
notional (futures plus the underlying notional of open paper options) at most 50%; planned risk at most 1% a
trade including a gap allowance; 5% aggregate open risk shared with every book; new margin must fit in available
cash; positions are marked every cycle and squared off if required margin rises past the 10% cap. Stock F&O is
analysis only.
