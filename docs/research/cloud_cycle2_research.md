# Cloud cycle 2: research data and shadow engineering (12 Dec 2026)

Live trading HARD-LOCKED. No market data was downloaded, committed or read for this record.

## T2: public factor libraries: BLOCKED (permission UNRESOLVED, owner decision)

Both libraries are free to download and would give real, survivorship-aware factor history. That
would allow factor-level strategy research (volatility-managed momentum, momentum crash protection)
without touching NSE data. Neither provider publishes wording that allows automated download for a
private trading product. Under `data/source_permissions.py`'s rule ("PERMITTED only when the provider's
terms allow this automated use"), both are **UNRESOLVED**. Nothing was downloaded.

| Library | Operative wording found (read 12 Dec 2026) | Status |
| --- | --- | --- |
| IIMA "Fama French and Momentum Factors: Data Library for Indian Market" (Agarwalla, Jacob, Varma); daily and monthly, survivorship-bias adjusted, from Oct 1993 | Library page: "Please cite the source of the data as follows". The page and FAQ have no licence, terms of use or copyright notice. The 2013 working paper calls itself a step towards making the factors available "to academics and practitioners". | UNRESOLVED |
| Kenneth R. French Data Library (US, developed and emerging-market factors, momentum, daily) | data_library.html: "Copyright Eugene F. Fama and Kenneth R. French". No licence or permitted-use statement. | UNRESOLVED |

**What would settle it:**
- IIMA: the owner reads the page and the paper's "academics and practitioners" wording and decides that
  private research use, with attribution, is covered. Or the authors confirm by email (contact
  addresses are in the working paper). If approved, the switch is `QT_SOURCE_ALLOW=iima_factor_library`.
  The study can then be preregistered before any data is read.
- French: the same kind of owner decision or written confirmation.

**Change:** `data/source_permissions.py` registers both (`iima_factor_library`, `french_data_library`;
capability `factor_returns`; path-scoped, so other pages on those hosts stay unknown and fail closed).
The egress guard now refuses them by name instead of as an unknown host.
Test: `tests/test_source_permissions.py::test_factor_libraries_are_registered_and_refused_until_permission_is_settled`.

## T3: shadow-only engineering: built and tested; host runs UNVERIFIED (need the SSD store copy)

All three are research modules. None is called by the scanner's BUY gate, the paper autopilot, the
ticket or the broker. No live rule changed. Each has a host CLI that reads an SSD copy of the
production store through `research.edge_diagnosis.load_copy` (it refuses the live volume) and a
`--fixture` mode on deterministic synthetic data (`research/_fixtures.py`, every frame tagged
`FIXTURE: ... not market data`). The host CLI refuses FIXTURE frames. **No result on real data exists
yet. The fixture outputs check the pipeline only and say nothing about markets.**

| Module | What it measures | Host command |
| --- | --- | --- |
| `research/entry_timing.py` | The same detections under the production buy-stop and under a next-session-open market order. Only the entry passed to `core.evaluation_spec.simulate_trade` changes, so stops, target, trail, horizon and gap rules are identical (invariant 8). Paired net-return and net-R differences, per-detection capital return (never-filled = 0), fill rates; overlap-aware, session-clustered inference. Discovery decisions only (before the `loss_attribution` holdout, 2025-11-01). | `python -m research.entry_timing --root <ssd copy> --out entry_timing.json` |
| `research/residual_momentum.py` | Blitz-Huij-Martens residual momentum: beta from a 504-session OLS ending 21 sessions before `as_of`; residual = r − β·r_m over the 12-1 window; score = sum/std. Point in time; INSUFFICIENT_HISTORY rather than imputation. | `python -m research.residual_momentum --root <ssd copy> --as-of YYYY-MM-DD --out rm.json` |
| `research/vol_sizing.py` | Volatility-targeted shares (4% annualised per position, 60-session vol), then min(1% risk, 10% name, room under 5% open risk, production sizer). It can only shrink a position. Reports how often, and which way, it would change production sizes on detections. | `python -m research.vol_sizing --root <ssd copy> --out vs.json` |

**Verification:**
- `research/edge_diagnosis.collect` now records the production `entry/stop/target/be_pct` on each
  simulated event (additive). `tests/test_edge_diagnosis.py` replays them through the entry-timing
  buy-stop arm and reproduces the production fate and fill exactly: 96 detections, 73 fills on the
  test frames.
- Residual momentum definition fixed on synthetic data before any market data: subtracting the OLS
  intercept absorbed about half of a 231-session idiosyncratic trend (z 2.5 instead of about 6). The
  residual therefore removes market exposure only. A market rally alone gives a beta-2 stock no
  residual momentum (tested); future bars cannot change a score (tested).
- Vol sizing: a 20,000-case seeded random sweep never breaks the 1% / 10% / 5% caps or exceeds the
  production sizer; the size is monotone in volatility; invalid plans and missing volatility fail
  closed; a looser `.env` cannot widen a cap.
- These tests pass with sockets blocked (no network).

**Next step (host, owner's night queue; not done here):** run the three host commands on the SSD
copy used by the trade autopsy. Entry timing answers the autopsy's open question directly: how much
of the −0.11R is the buy-stop fill. Any later use of residual momentum as a selection rule needs a
preregistration and must not reuse the consumed 2018–2025 outcomes (master_takeover §2).
