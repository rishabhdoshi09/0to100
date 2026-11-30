"""Parse official NSE XBRL / Integrated Filing instances.

Does not guess. Tag local-names are mapped; unmapped numeric tags stay in
extra. Dimensional breakdown contexts are ignored. Publication dates come
from exchange metadata, never from the financial period label.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import Any, Mapping

PARSER_VERSION = "pit_xbrl.v3"
# v3 (30 Nov 2026, held-filing pilot): (1) the reporting period comes from the
# OneD context; v2 let the FourD (year-to-date) DateOfStartOfReportingPeriod
# overwrite it, so period_start was the YTD start in 646/878 held filings
# (stored metadata only; product derivations use TypeOfReportingPeriod).
# (2) Several tags map to one field; the first tag in TAG_MAP order now wins,
# never document order (consolidated bank PAT differed by up to 5%).
# (3) No silent FourD fallback: year-to-date values are never reported as the
# current period unless FourD's COMPLETE declared span equals the declared period.
# (4) Year-to-date facts (FourD) are returned separately as ytd_facts, with the
# Integrated Filing cash-flow tags, which sit in FourD.
# v1 divided INR values by 1e5 whenever the filing's LevelOfRounding said
# "Lakhs", storing those filings 100x too large (about half the warehouse).
# Rows parsed by these versions are normalised on read by
# product.pit_financials.normalise_legacy_units().
LEGACY_LAKH_SCALED_VERSIONS = frozenset({"pit_xbrl.v1"})

# Local-name → canonical field. Works for in-capmkt and in-bse-fin.
TAG_MAP = {
    "RevenueFromOperations": "revenue",
    "OtherIncome": "other_income",
    "Income": "total_income",
    "InterestEarned": "interest_earned",
    "InterestExpended": "interest_expended",
    "ProfitBeforeExceptionalItemsAndTax": "pbt_before_exceptional",
    "ExceptionalItemsBeforeTax": "exceptional_items",
    "ProfitBeforeTax": "pbt",
    "ProfitLossFromOrdinaryActivitiesBeforeTax": "pbt",
    "ProfitLossForPeriod": "pat",
    "ProfitLossForThePeriod": "pat",
    "ProfitLossFromOrdinaryActivitiesAfterTax": "pat",
    "ProfitLossAfterTaxesMinorityInterestAndShareOfProfitLossOfAssociates": "pat",
    "ProfitLossForPeriodFromContinuingOperations": "pat_continuing",
    "FinanceCosts": "finance_costs",
    "EmployeeBenefitExpense": "employee_expense",
    "EmployeesCost": "employee_expense",
    "OperatingProfitBeforeProvisionAndContingencies": "operating_profit",
    "GrossNonPerformingAssets": "gnpa",
    "NonPerformingAssets": "nnpa",
    "PercentageOfGrossNpa": "gnpa_pct",
    "PercentageOfNpa": "nnpa_pct",
    "CET1Ratio": "cet1_ratio",
    "ReturnOnAssets": "roa",
    "BasicEarningsPerShareAfterExtraordinaryItems": "basic_eps",
    "DilutedEarningsPerShareAfterExtraordinaryItems": "diluted_eps",
    "BasicEarningsPerShareBeforeExtraordinaryItems": "basic_eps",
    "DilutedEarningsPerShareBeforeExtraordinaryItems": "diluted_eps",
    "DepreciationDepletionAndAmortisationExpense": "depreciation",
    "Expenses": "total_expenses",
    "CostOfMaterialsConsumed": "materials",
    "PurchasesOfStockInTrade": "purchases",
    "CurrentTax": "current_tax",
    "DeferredTax": "deferred_tax",
    "TaxExpense": "tax",
    "PaidUpValueOfEquityShareCapital": "paid_up_equity",
    "FaceValueOfEquityShareCapital": "face_value",
    "BasicEarningsLossPerShareFromContinuingAndDiscontinuedOperations": "basic_eps",
    "DilutedEarningsLossPerShareFromContinuingAndDiscontinuedOperations": "diluted_eps",
    "BasicEarningsLossPerShareFromContinuingOperations": "basic_eps_continuing",
    "DilutedEarningsLossPerShareFromContinuingOperations": "diluted_eps_continuing",
    "AmountOfTotalFinancialIndebtednessOfTheListedEntityIncludingShortTermAndLongTermDebtAtTheEndOfPeriod": "total_debt",
    "BorrowingsNoncurrent": "borrowings_noncurrent",
    "BorrowingsCurrent": "borrowings_current",
    "Borrowings": "borrowings",
    # Banking-taxonomy balance sheet (Schedule: Capital, Reserves & Surplus...).
    "Capital": "bank_capital",
    "ReservesAndSurplus": "reserves_and_surplus",
    "Assets": "total_assets",
    "Advances": "advances",
    "Deposits": "deposits",
    "PropertyPlantAndEquipment": "ppe",
    "TotalAssets": "total_assets",
    "Equity": "equity",
    "EquityShareCapital": "equity_share_capital",
    "OtherEquity": "other_equity",
    "Inventories": "inventories",
    "TradeReceivables": "trade_receivables",
    "TradePayables": "trade_payables",
    "CashAndCashEquivalents": "cash",
    "NetCashFlowsFromUsedInOperatingActivities": "cfo",
    "NetCashFlowsFromUsedInInvestingActivities": "cfi",
    "NetCashFlowsFromUsedInFinancingActivities": "cff",
    # Integrated Filing (2025+) cash-flow names; reported for the YTD (FourD).
    "CashFlowsFromUsedInOperatingActivities": "cfo",
    "CashFlowsFromUsedInInvestingActivities": "cfi",
    "CashFlowsFromUsedInFinancingActivities": "cff",
}
# Deterministic choice when several mapped tags land on one field.
TAG_PRIORITY = {tag: i for i, tag in enumerate(TAG_MAP)}

PER_SHARE = {
    "face_value", "basic_eps", "diluted_eps",
    "basic_eps_continuing", "diluted_eps_continuing",
}
RATIOS = {
    "gnpa_pct", "nnpa_pct", "cet1_ratio", "roa",
}

MAIN_CONTEXTS = ("OneD", "FourD", "OneI", "PY_I")


def _local(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[-1]
    if ":" in tag:
        return tag.split(":", 1)[-1]
    return tag


def _f(text: str | None) -> float | None:
    if text is None:
        return None
    raw = str(text).strip().replace(",", "")
    if raw in {"", "NaN", "INF", "-INF"}:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def _scale_to_crore(value: float, *, decimals: str, rounding: str) -> float:
    """XBRL monetary facts are absolute INR; QuantTerm stores crore.

    ``LevelOfRounding`` ("Lakhs" / "Crores" / "Millions") and ``decimals`` only
    describe the *precision* the filer rounded to. The instance value itself is
    still rupees (e.g. ``unitRef="INR" decimals="-3"`` 610265000 is Rs 61.03 cr
    even when the filing says "Lakhs"), so the conversion is always / 1e7.
    """
    return round(value / 1e7, 4)


def parse_xbrl(xml_text: str) -> dict[str, Any]:
    errors: list[str] = []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        return {
            "ok": False,
            "numbers_parsed": False,
            "reason_code": "PARSER_FAILED",
            "errors": [f"xml:{exc}"],
            "parser_version": PARSER_VERSION,
            "confidence": 0.0,
        }

    contexts: dict[str, dict[str, str]] = {}
    rounding = ""
    reporting_period = ""
    nature = ""
    audited = ""
    board_date = ""
    period_start = ""
    period_end = ""
    facts_by_ctx: dict[str, dict[str, Any]] = {}
    extra: dict[str, Any] = {}
    declared: dict[str, dict[str, str]] = {}
    fiscal_year = {"start": "", "end": ""}
    # Mapped fields whose element is PRESENT but whose value is blank, nil or
    # unparseable, per context. Absence of a fact is not evidence that the line
    # was absent (research review QT-08).
    unreadable_by_ctx: dict[str, set[str]] = {}

    for node in root.iter():
        name = _local(node.tag)
        if name == "context":
            cid = node.attrib.get("id") or ""
            start = end = instant = ""
            for child in node.iter():
                loc = _local(child.tag)
                if loc == "startDate" and child.text:
                    start = child.text.strip()[:10]
                elif loc == "endDate" and child.text:
                    end = child.text.strip()[:10]
                elif loc == "instant" and child.text:
                    instant = child.text.strip()[:10]
            contexts[cid] = {"start": start, "end": end, "instant": instant}
            continue
        if name == "LevelOfRounding" and node.text:
            rounding = node.text.strip()
        if name == "TypeOfReportingPeriod" and node.text:
            reporting_period = node.text.strip()
        if name == "NatureOfReportStandaloneConsolidated" and node.text:
            nature = node.text.strip()
        if name == "WhetherResultsAreAuditedOrUnaudited" and node.text:
            audited = node.text.strip()
        if name == "DateOfBoardMeetingWhenFinancialResultsWereApproved" and node.text:
            board_date = node.text.strip()[:10]
        if name in ("DateOfStartOfReportingPeriod", "DateOfEndOfReportingPeriod") and node.text:
            side = "start" if "Start" in name else "end"
            declared.setdefault(node.attrib.get("contextRef") or "", {})[side] = node.text.strip()[:10]
        if name in ("DateOfStartOfFinancialYear", "DateOfEndOfFinancialYear") and node.text:
            fiscal_year["start" if "Start" in name else "end"] = node.text.strip()[:10]

        ctx = node.attrib.get("contextRef")
        if not ctx:
            continue
        if ctx not in MAIN_CONTEXTS:
            continue
        value = _f(node.text)
        if value is None:
            if TAG_MAP.get(name):
                unreadable_by_ctx.setdefault(ctx, set()).add(TAG_MAP[name])
            continue
        field = TAG_MAP.get(name)
        if not field:
            # Unmapped tags never reach facts (v1 stored unmapped "pure"
            # ratios under a None key, which serialised as a bogus "null" fact).
            extra.setdefault(ctx, {})[name] = value
            continue
        unit = node.attrib.get("unitRef") or ""
        decimals = node.attrib.get("decimals") or ""
        if field in PER_SHARE or unit == "INRPerShare":
            scaled = value
            unit_out = "INR_per_share"
        elif field in RATIOS or unit == "pure":
            scaled = value
            unit_out = "ratio"
        elif unit in {"INR", ""} and field:
            scaled = _scale_to_crore(value, decimals=decimals, rounding=rounding)
            unit_out = "INR_crore"
        elif field:
            scaled = value
            unit_out = unit or "raw"
        else:
            extra.setdefault(ctx, {})[name] = value
            continue
        bucket = facts_by_ctx.setdefault(ctx, {})
        held = bucket.get(field)
        if held is not None and TAG_PRIORITY.get(held["tag"], 1 << 30) <= TAG_PRIORITY.get(name, 1 << 30):
            continue
        bucket[field] = {
            "value": scaled,
            "raw": value,
            "tag": name,
            "unit": unit_out,
            "decimals": decimals,
            "context": ctx,
        }

    # The current period is the OneD context. Declared dates are read per
    # context, so the FourD (year-to-date) declaration can never overwrite it.
    one_ctx, four_ctx = contexts.get("OneD") or {}, contexts.get("FourD") or {}
    period_start = (declared.get("OneD") or {}).get("start") or one_ctx.get("start") or ""
    period_end = (declared.get("OneD") or {}).get("end") or one_ctx.get("end") or ""
    current_context = "OneD" if facts_by_ctx.get("OneD") else ""
    current = dict(facts_by_ctx.get("OneD") or {})
    if not current and facts_by_ctx.get("FourD"):
        # Accept FourD only when its DECLARED span equals the declared current
        # period. Legacy (in-bse-fin) filings label the FourD context with the
        # quarter's dates while its values are year-to-date (Castrol Dec-2024:
        # FourD revenue 5,365 cr vs the quarter's 1,354), so the context dates
        # are not evidence; the declaration is.
        # The declaration must be COMPLETE (start and end): a partial or absent
        # one leaves the period unresolved, and context dates never stand in
        # (review QT-C5-01).
        want = declared.get("OneD") or declared.get("") or {}
        four_decl = declared.get("FourD") or {}
        four_span = ((four_decl.get("start"), four_decl.get("end"))
                     if four_decl.get("start") and four_decl.get("end") else None)
        if want.get("start") and want.get("end") and four_span == (want.get("start"), want.get("end")):
            current, current_context = dict(facts_by_ctx["FourD"]), "FourD"
            period_start, period_end = want["start"], want["end"]
        else:
            errors.append("no_current_period_context: FourD is year-to-date, not used as the period")
    bs = dict(facts_by_ctx.get("OneI") or {})
    flat: dict[str, float] = {}
    identities: dict[str, str] = {}
    for key, item in {**current, **{f"bs_{k}": v for k, v in bs.items()}}.items():
        if not isinstance(item, Mapping):
            continue
        val = item.get("value")
        if isinstance(val, (int, float)):
            flat[key] = float(val)
            identities[key] = str(item.get("tag") or "")
    # Present-but-unreadable lines of the SELECTED period (and its balance sheet)
    # that no readable tag filled. Additive: ``facts`` is unchanged.
    unreadable = sorted(
        {f for f in unreadable_by_ctx.get(current_context or "OneD", ()) if f not in current}
        | {f"bs_{f}" for f in unreadable_by_ctx.get("OneI", ()) if f not in bs}
    )
    ytd_facts: dict[str, float] = {}
    if current_context != "FourD":
        for key, item in (facts_by_ctx.get("FourD") or {}).items():
            val = item.get("value") if isinstance(item, Mapping) else None
            if isinstance(val, (int, float)):
                ytd_facts[key] = float(val)

    if "revenue" not in flat:
        if "interest_earned" in flat:
            flat["revenue"] = flat["interest_earned"]
            identities.setdefault("revenue", identities.get("interest_earned") or "InterestEarned")
        elif "total_income" in flat:
            flat["revenue"] = flat["total_income"]
            identities.setdefault("revenue", identities.get("total_income") or "Income")
    if "bs_total_debt" not in flat:
        parts = [flat[k] for k in ("bs_borrowings_noncurrent", "bs_borrowings_current") if k in flat]
        if parts:
            flat["bs_total_debt"] = round(sum(parts), 4)
            identities.setdefault("bs_total_debt", "BorrowingsNoncurrent+BorrowingsCurrent")
        elif "bs_borrowings" in flat:
            flat["bs_total_debt"] = flat["bs_borrowings"]
            identities.setdefault("bs_total_debt", "Borrowings")
    if "finance_costs" not in flat and "interest_expended" in flat:
        flat["finance_costs"] = flat["interest_expended"]
        identities.setdefault("finance_costs", identities.get("interest_expended") or "InterestExpended")
    n_core = sum(1 for k in ("revenue", "pat", "pbt", "interest_earned") if k in flat)
    ok = n_core >= 1
    if not period_end:
        period_end = (declared.get("") or {}).get("end") or (contexts.get("OneI") or {}).get("instant") or ""
    if not period_start:
        period_start = (declared.get("") or {}).get("start") or ""

    ebit = None
    if "pbt" in flat and "finance_costs" in flat:
        ebit = round(flat["pbt"] + flat["finance_costs"], 4)
    ebitda = None
    if ebit is not None and "depreciation" in flat:
        ebitda = round(ebit + flat["depreciation"], 4)

    confidence = 0.0
    if ok:
        confidence = min(0.95, 0.45 + 0.08 * n_core + 0.03 * min(len(flat), 12))
        if nature.lower().startswith("consol"):
            confidence = min(0.97, confidence + 0.05)

    return {
        "ok": ok,
        "numbers_parsed": ok,
        "parser_version": PARSER_VERSION,
        "confidence": round(confidence, 3),
        "errors": errors,
        "rounding": rounding,
        "reporting_period": reporting_period,
        "nature": nature,
        "audited": audited,
        "board_date": board_date,
        "period_start": period_start,
        "period_end": period_end,
        "facts": flat,
        "source_tags": identities,
        "unreadable_fields": unreadable,
        "current_context": current_context,
        "ytd_facts": ytd_facts,
        "ytd_start": ((declared.get("FourD") or {}).get("start") or four_ctx.get("start") or "") if ytd_facts else "",
        "ytd_end": ((declared.get("FourD") or {}).get("end") or four_ctx.get("end") or "") if ytd_facts else "",
        "fiscal_year_start": fiscal_year["start"],
        "fiscal_year_end": fiscal_year["end"],
        "ebit_cr": ebit,
        "ebitda_cr": ebitda,
        "n_fields": len(flat),
        "reason_code": "" if ok else "PARSER_FAILED",
    }
