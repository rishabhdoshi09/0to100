# Owner decision package D9: portfolio structure (PREPARED; nothing changed)

**What is unchanged:**
- **Capital and limits:** ₹1 lakh, 5 positions, 10% per name, existing risk
  limits. None of this is changed by this document.
- **Live trading:** HARD-LOCKED.
- **The paper desk:** suspended.

## Why this is a decision, not an optimisation

**The approved structure trails the market whatever the skill.**
- The account can deploy at most 50%, and idle cash earns 0.
- On recorded evidence the approved book, with no-skill selection, trails the
  Nifty 500 proxy by **−8.3 pp/yr** (CI −12.5 to −5.8).
- At the product's 10-session turnover, costs add another 9–17 pp/yr of drag
  on ₹10k slots.

The figures are from `docs/research/core_active_assessment_2026-11-30.md` and
`practical_executability_2026-11-29.md`, and the postmortem's G1 and G4. No
selection alpha QuantTerm could plausibly have (the best point estimates are
+3–6 pp/yr gross, unproven) closes that gap.

## Options (figures from the recorded assessment where available)

| Option | What it is | Recorded result vs the Nifty 500 proxy | Limit change? | Comment |
| --- | --- | --- | --- | --- |
| S0 (status quo) | 5 active × ₹10k, the rest cash | −8.3 pp/yr | No | Structural cash drag |
| S5 (allowed today) | Nifty 50 ETF in one ₹10k slot + 4 active | −7.6 pp/yr | No | Barely helps: the core is capped at 10% |
| **S2** | **Nifty 500 ETF core ₹50k + 5 active × ₹10k** | **−0.5 pp/yr** (drawdowns −26%/−29%) | **Yes: an ETF exemption from the 10% per-name cap** | Removes most of the drag; market risk rises with exposure |
| S2-F (new, not yet measured) | As S2, with the core split across broad + factor ETFs (momentum / value / quality: MOM30IETF, MOVALUE/NV20, QUAL30IETF), chosen by index methodology and cost | Not measured; long-run India premia: momentum +10.7%, value +6.6%/yr long-short gross (IIMA) | Yes (same exemption) | ETF selection by methodology and cost, **never by recent returns**; prospective tracking verifies implementation |
| S-LT (lower turnover) | Keep the structure, change the active sleeve to monthly rebalance and 20–60 session holds without 3% stops | Not measured | No | Addresses G3/G4 cost and stop losses; does not fix cash drag |

## What I recommend

1. **S2 or S2-F,** for the owner to decide. It is the only structure that
   stops the account trailing the market by construction. It requires
   exempting broad and factor ETFs from the 10% per-name cap, with a separate
   core risk rule (for example, the core ≤ 50% and only diversified index
   ETFs).
2. **S-LT for the active sleeve,** whatever the core decision. The recorded
   loss decomposition shows tight stops and fast turnover destroy value even
   with zero-alpha selection.
3. **Before any change:** the economic diagnostic run on the paper book's
   design, and a prospective paper period at the new structure. Recommended
   duration: at least 3 months, to verify execution, tracking and costs, not
   to "prove alpha".

**What this does NOT claim:** none of these options has demonstrated selection
skill. S2 harvests market exposure efficiently, and S2-F harvests documented
factor premia. Neither is QuantTerm alpha, and they are labelled as such.

**Your decision needed:** "Approve D9: S2" or "S2-F", with a core cap, or
"keep S0". Plus, separately, whether the active sleeve should move to S-LT.
