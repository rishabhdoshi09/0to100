# Kite login and quote-only preflight (owner hands only)

**Why:** the 29 Nov 02:36 HTTP 403 ran ~42 h after the last token write
(27 Nov 08:50). Kite invalidates access tokens at 06:00 IST. Local logs show
138,872 `TokenException` and zero `PermissionException`. **Token expiry is
strongly supported, but fresh quote access is still unverified.**

## Steps (a trading day, ideally 09:20–15:20 IST)

1. Log in with the normal flow (it writes the token into `.env`; nothing else changes):
   ```sh
   cd /Users/apple/0to100 && venv/bin/python main.py login
   ```
2. Same day, before 06:00 the next morning, run the quote-only preflight. It
   sends **one** GET to `api.kite.trade/quote` for RELIANCE and TCS, never prints
   or stores credentials or response text, and has no order surface:
   ```sh
   cd /Users/apple/QuantTermResearch/code-6c88041f && \
     /Users/apple/0to100/.venv/bin/python -m research.autonomy.kite_preflight
   ```
   (`--dry-clock` first if you only want the clock verdict, which sends zero requests.)

## Reading the verdict

| Verdict | Meaning | Next |
| --- | --- | --- |
| `QUOTES_OK` | Session valid, market-data entitled, exchange timestamps ≤ 30 s old | Kite connectivity verified; opening-depth module can be planned |
| `QUOTES_STALE` | Valid, but timestamps not from the current session | Expected outside market hours; rerun 09:20–15:20 |
| `SESSION_REJECTED` | `TokenException` despite a fresh login | Regenerate the session for this API key |
| `ENTITLEMENT_MISSING` | `PermissionException`: the plan lacks quotes | Check the Kite Connect plan; support note in the approval package |
| `TOKEN_EXPIRED_BY_CLOCK` | Token written before the last 06:00 IST | Log in again |
| `TRANSPORT_FAILED` | Network issue; no broker verdict | Retry only after connectivity changes |

Live trading stays HARD-LOCKED regardless of the verdict. The EOD research
collector does not use Kite.
