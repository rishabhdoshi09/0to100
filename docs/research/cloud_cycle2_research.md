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

## T3: shadow-only engineering

See below (filled as each part lands).
