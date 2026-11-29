# Isolated intelligence loop

Run from the alpha-discovery checkout using the development Python environment. Use a fresh dedicated scratch directory for a new run, or the same directory and regime to verify restart. The command has no broker, production store or market-model training input.

```sh
qt_fixture_dir=$(mktemp -d /private/tmp/qt-intelligence.XXXXXX)
for regime in persistent reversing noisy contradictory; do
  /Users/apple/0to100/.venv/bin/python -m research.autonomy.prospective_runner model-fixture --root "$qt_fixture_dir" --regime "$regime"
done
```

Each run writes a frozen roster and feature observation, three versioned model forecasts, a complete order and cash decision, and a separate outcome receipt. The protocol embeds the dates, calendar and holiday generation hashes, cost, exposure, cash rule and challenger admission rule. Verified fixture bytes are replayed through the existing comparator using the strictly prior settled rows. A held writer lock prevents concurrent fixture mutation. Restart replays the bounded history, verifies persisted bytes and finishes an interrupted decision without a second accounting effect. No live fill or market probability can be inferred from the fixture.

The frozen model keeps its first four settled periods. The challenger uses the most recent six settled periods. For the next fixture decision, the adaptive branch adopts the challenger only after at least three favorable prior paired shadow comparisons and a positive mean over the recent window. The ranking statistic is the worst leave-one-period payoff mean, which is a sensitivity diagnostic without a confidence level. One position can reserve half of portfolio capital. The equal-weight comparator allocates the same aggregate budget across all eligible names, and cash has zero fixture return.

| Fixture | Decision changes out of 20 | Frozen net | Adaptive net | Frozen Brier | Adaptive Brier |
| --- | ---: | ---: | ---: | ---: | ---: |
| Persistent | 15 | −26.02% | +16.57% | 0.182 | 0.088 |
| Reversing | 7 | −8.74% | +12.56% | 0.251 | 0.157 |
| Noisy | 5 | −2.98% | −2.32% | 0.253 | 0.251 |
| Contradictory | 0 | +11.17% | +11.17% | 0.091 | 0.091 |

These are deliberately constructed control regimes. The noisy regime still loses to cash. Fixture turnover is measured at entry notional and costs are normalized to each period's capital. The report also includes drawdown, reliability bins, log loss, payoff error and allocation. For a missing selected outcome, portfolio return, expectancy and drawdown become unavailable. Missing eligible outcomes suppress the equal-weight portfolio comparator.

## Learning targets

| Target | Population and unit | Maturity and evaluation |
| --- | --- | --- |
| Entry | All resolved eligible observations, binary entry | Verified terminal entry state, entry Brier. Displayed depth alone leaves entry unmeasured. |
| Conditional positive return | Filled observations, binary net-positive return | Settled after modeled or realized costs, conditional Brier. |
| Opportunity forecast | All resolved opportunities including known nonfills, return and binary net-positive | Terminal horizon and source verification, payoff squared error, Brier, log loss and reliability. |
| Rejection | Resolved unselected eligible names, count of positive net labels | Same frozen universe and matured payoff, reported as a diagnostic with denominator. |
| Allocation | Paired frozen portfolio decisions, net capital return | Settlement with complete selected outcomes, expectancy, net return and drawdown. |
| Real execution and risk | Actual paper intent, fill and risk-event populations | Authoritative order/book reconciliation. No reward is assigned by this fixture. |

Historical simulation, prospective counterfactuals and actual paper accounting require separately verified sources and cannot share reward or promotion authority. The production learning policy's old mixed reward is outside this fixture path. Legacy equity screens now label pattern baselines and unproven research candidates. The canonical recommendation service retains trade authority.

## Operational launch gates

1. Reauthenticate with the approved Kite app. Sign in through the app's registered callback and promptly exchange the one-time request token server-side through the isolated credential flow. Keep tokens out of terminal output and chat. Verify a full NSE quote sample and source timestamps during the session using the existing quote-only transport. The last authorized check returned HTTP 403. [Kite login](https://kite.trade/docs/connect/v3/user/) and [quote API](https://kite.trade/docs/connect/v3/market-quotes/).
2. Obtain written authorization for retained live quotes and the proposed independent backup, or qualify a permitted alternative source. Market-data entitlement alone does not establish retention rights. [Kite terms](https://kite.trade/terms/).
3. Provide safe internal capacity to reach 12 GiB free. About 7.39 GiB was available in the latest measurement. Keep the active database on internal APFS and Expansion for immutable archives. The 50 GiB logical archive budget remains unallocated. VS Code, ERP, environments, checkpoints and backups are protected.
4. Qualify a physically independent encrypted backup and prove interrupted restore, checksum and SQLite integrity, key recovery and retention. The prior local restore rehearsal qualifies procedure only. [Host preflight](prospective_host_execution_2026-11-29.md).
5. Verify sustained charging and stable operation with Expansion connected. The Mac was charging in the latest sample, following prior discharge on reported AC. Test the research-only writer and scheduler on qualified quote, roster, clock and special-session inputs before separate activation. The runnable command above remains fixture-only. The active worker, registration and live source-to-maturation path remain unqualified.

No market look was spent. Preserve all frozen experiments, reserved evidence, PIVOT-02 and the stable paper release. Live trading remains HARD-LOCKED.
