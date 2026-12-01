# Upstox collector: the first five sessions (operational checks)

**Deployment:**
- **Collector:** frozen `/Users/apple/QuantTermResearch/code-34ebdbb1`.
- **Root:** `/Users/apple/QuantTermResearch/prospective-upstox`.
- **Shadow ledger:** `/Users/apple/QuantTermResearch/shadow-upstox`, in the
  tick, spec of 34ebdbb1.
- **Research ledger:** `/Users/apple/QuantTermResearch/shadow-research`. It is
  run by the scheduled evening checks, after the freeze and before 09:15 IST,
  **from the frozen checkout named below and nothing else**, so that its
  registered code hash stays fixed:
  - research ledger code: `/Users/apple/QuantTermResearch/code-research-<SHA8>`
    (spec `research.prospective.shadow-research/3`), recorded at creation.

**A session passes when:**
- the source receipt is SESSION (returned ≥ 98%, dated ≥ 97%, clock trusted);
- the FREEZE is chained, with an on-time publication receipt;
- the shadow prediction and the research prediction are written before 09:15;
- the previous session's official-close receipt is OK (morning or after
  15:45);
- `verify` is ok, and there are no unexplained errors.

Intelligence capabilities are enabled one at a time, only after all five
sessions pass.

| Session | Acquisition | Freeze / publication | Shadow | Research ledger | Official close (prev. session) | verify | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-12-01 | | | | | n/a (first live session) | | |
| 2026-12-02 | | | | | | | |
| 2026-12-03 | | | | | | | |
| 2026-12-04 | | | | | | | |
| 2026-12-07 | | | | | | | |
