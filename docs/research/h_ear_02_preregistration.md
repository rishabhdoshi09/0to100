# H-EAR-02 · Prospective EAR drift with slot accounting — PRE-REGISTRATION

Registered 29 Nov 2026 (this file's first commit timestamp is the registration
time). **Prospective only:** evaluated solely on results first broadcast on or
after **2026-12-01 00:00 IST**. No such event exists at registration. This
spends no look. Evaluation needs a separate owner authorization when the sample
gate below is met.

## Why

H-EAR-01 (INCONCLUSIVE) showed the reaction to results carries cross-sectional
information (+0.58 pp/month selected vs all announcers, gross; bottom quintile
−0.84 pp/month) that its daily re-equalised long-only book did not keep after
0.40 pp/month of costs. The post-hoc diagnosis was cost churn. Testing a
lower-turnover design on the H-EAR-01 sample would be a second look, so the
design is fixed here and tested only on future events.

## Frozen rules (text; code must implement exactly and be hashed before evaluation)

- **Events, day 0, EAR, eligibility, issuer continuity, reference
  distribution and 80th-percentile selection:** identical to H-EAR-01
  (`docs/research/h_ear_01_protocol.md`). Reference EARs may include pre-2026-12-01
  events; candidate events may not.
- **Implementation: basket overlay with fixed slots.** Capital sits in the
  equal-weight eligible basket. Each selected, executable event at the open of
  the session after day +1 sells 1/75 of current NAV of the basket and buys the
  stock. After 50 official sessions it sells the stock at the close and rebuys
  the basket. There is no re-equalisation of holdings. If 75 slots are occupied,
  new events are recorded `SKIPPED_CAPACITY`.
- **Costs:** stock legs 16 bp one-way (stress 26 bp); basket legs 5 bp one-way.
- **Statistic:** mean monthly excess of the overlay book over the basket, net.
- **Sample gate for evaluation:** ≥ 36 months of entry months and ≥ 20 mean
  occupied slots. Power at 36 months is ≈0.48 pp/month MDE (random-selection
  floor), so this is a slow confirmation, stated up front.
- **Advance (to a validated-candidate review) if all:** one-sided 95% lower
  bound > 0 at base cost; stress-cost mean > 0; selected minus all-events gross
  > 0. **Reject** if the base-cost mean ≤ 0; otherwise INCONCLUSIVE.
- **Data:** official NSE results endpoints (both legacy and Integrated Filing)
  for clocks; the collector's archives and matured outcomes for prices.

## Non-goals

No authority of any kind follows from registration. PIVOT-02 is untouched.
