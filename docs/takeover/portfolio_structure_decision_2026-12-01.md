# Owner decision package D9: portfolio structure (PREPARED; nothing changed)

**What is unchanged:**
- **Capital and limits:** ₹1 lakh, 5 positions, 10% per name, existing risk
  limits. None of this is changed by this document.
- **Live trading:** HARD-LOCKED.
- **The paper desk:** suspended.

## Why this is a decision, not an optimisation

**The approved structure trails the market whatever the skill.**
- **Firm:** the account can deploy at most 50%, and idle cash earns 0
  (`practical_executability`).
- **Pre-fix simulation:** the approved book with no-skill selection trails the
  Nifty 500 proxy by a **median −8.9 (2015–19) and −8.3 (2020–25) pp/yr**,
  with ranges across 10 random seeds, not confidence intervals.
- **Not to be relied on yet:** the source marks these "not to be relied on
  until the re-run replaces them". The direction, a structural cash drag of
  several pp a year, is expected to stand. **The re-run must precede this
  decision.**
- **Costs:** at the product's 10-session turnover they add about 9–17 pp/yr
  per ₹10k slot, about 5–8 pp/yr at account level at ≤ 50% deployment.

The figures are from `docs/research/core_active_assessment_2026-11-30.md` and
`practical_executability_2026-11-29.md`, and the postmortem's G1 and G4. No
selection alpha QuantTerm could plausibly have (the best point estimates are
+3–6 pp/yr gross, unproven) closes that gap.

## Options (pre-fix figures from the recorded assessment; the re-run replaces them)

| Option | What it is | Recorded result vs the Nifty 500 proxy | Limit change? | Comment |
| --- | --- | --- | --- | --- |
| S0 (status quo) | 5 active × ₹10k, the rest cash | Pre-fix median −8.9 (2015–19), −8.3 (2020–25) pp/yr | No | Structural cash drag |
| S5 (allowed today) | Nifty 50 ETF in one ₹10k slot + 4 active | Pre-fix median −7.5 (2015–19), −7.6 (2020–25) pp/yr | No | Barely helps: the core is capped at 10% |
| **S2** | **Nifty 500 ETF core ₹50k + 5 active × ₹10k** | Pre-fix median **−4.3 (2015–19), −0.5 (2020–25) pp/yr** (drawdowns −26%/−29%) | **Yes: an ETF exemption from the 10% per-name cap** | Removes most of the drag; market risk rises with exposure |
| S2-F (new, not yet measured as a book) | As S2, with part of the core in factor index ETFs, chosen by index methodology and cost | **LIVE (post-launch) index evidence, 1 Dec:** <br>• Momentum 30: alpha 0.00%/mo over 75 months (beta 1.05; pre-registered condition not met) <br>• Low Vol 30: +0.12%/mo (t 1.07) over 115 months, beta 0.76, max drawdown −22% vs −30% (LIVE condition met; the IIMA condition is not applicable) <br>• Long-run long-short premia (IIMA): momentum +10.7%, value +6.6%/yr | Yes (same exemption) | Only low volatility has non-negative live evidence; momentum has none yet. ETF selection by methodology and cost, **never by recent returns** |
| S-LT (lower turnover) | Keep the structure, change the active sleeve to monthly rebalance and 20–60 session holds without 3% stops | Not measured | No | Addresses G3/G4 cost and stop losses; does not fix cash drag |

## What I recommend

1. **S2 or S2-F,** for the owner to decide. It is the only structure that
   stops the account trailing the market by construction. It requires
   exempting broad and factor ETFs from the 10% per-name cap, with a separate
   core risk rule (for example, the core ≤ 50% and only diversified index
   ETFs).
2. **S-LT for the active sleeve,** whatever the core decision. With ₹10k
   tickets, a 10-session turnover costs about 9–17 pp/yr per slot. The recorded
   loss decomposition shows costs turning a zero gross into a negative net.
   Whether stops would destroy a positive selection is untested, because there
   was none.
3. **Before any change:** the economic diagnostic run on the paper book's
   design, and a prospective paper period at the new structure. Recommended
   duration: at least 3 months, to verify execution, tracking and costs, not
   to "prove alpha".

**What this does NOT claim:** none of these options has demonstrated selection
skill. S2 harvests market exposure efficiently, and S2-F harvests documented
factor premia. Neither is QuantTerm alpha, and they are labelled as such.

**Your decision needed:** "Approve D9: S2" or "S2-F", with a core cap, or
"keep S0". Plus, separately, whether the active sleeve should move to S-LT.
