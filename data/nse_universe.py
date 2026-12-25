"""
NSE Full Universe Provider.

Returns all actively traded NSE equity stocks from the best available source:
  Tier 1: Kite instruments cache (logs/instruments_cache.csv) — up to ~2000 stocks
  Tier 2: NSE website direct (bhavcopy / equity list) — ~1800+ stocks
  Tier 3: Local fallback CSV (data/nse_symbols_fallback.csv) — 320 stocks
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List
from core.runtime_paths import logs_dir, logs_path

logger = logging.getLogger(__name__)

# ── Predefined index constants ─────────────────────────────────────────────────

NIFTY50: List[str] = [
    "RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK", "HINDUNILVR",
    "KOTAKBANK", "LT", "SBIN", "BHARTIARTL", "AXISBANK", "ASIANPAINT",
    "MARUTI", "NESTLEIND", "ULTRACEMCO", "BAJFINANCE", "WIPRO",
    "HCLTECH", "TECHM", "SUNPHARMA", "TITAN", "ADANIENT", "ADANIPORTS",
    "BAJAJFINSV", "BPCL", "BRITANNIA", "CIPLA", "COALINDIA", "DIVISLAB",
    "DRREDDY", "EICHERMOT", "GRASIM", "HDFCLIFE", "HEROMOTOCO",
    "HINDALCO", "INDUSINDBK", "ITC", "JSWSTEEL", "M&M", "NTPC",
    "ONGC", "POWERGRID", "SBILIFE", "SHRIRAMFIN", "TATACONSUM",
    "TATAMOTORS", "TATASTEEL", "TRENT", "VEDL", "WIPRO",
]

NIFTY100: List[str] = NIFTY50 + [
    "ABB", "ADANIGREEN", "ADANIENSOL", "AMBUJACEM", "AUROPHARMA",
    "BAJAJ-AUTO", "BALKRISIND", "BANDHANBNK", "BANKBARODA", "BEL",
    "BERGEPAINT", "BOSCHLTD", "CANBK", "CHOLAFIN", "COLPAL",
    "DMART", "GAIL", "GODREJCP", "HAVELLS", "ICICIPRULI",
    "INDIGO", "IOC", "JUBLFOOD", "LICI", "LUPIN",
    "MARICO", "MCDOWELL-N", "MUTHOOTFIN", "NAUKRI", "OBEROIRLTY",
    "PAGEIND", "PIDILITIND", "PNB", "RECLTD", "SAIL",
    "SIEMENS", "SRF", "TORNTPHARM", "TVSMOTOR", "UBL",
    "UNIONBANK", "UPL", "VOLTAS", "WHIRLPOOL", "ZOMATO",
]

NIFTY500: List[str] = list(dict.fromkeys(NIFTY100 + [
    # FMCG / Consumer Staples
    "DABUR", "EMAMILTD", "GODREJIND", "HINDPETRO", "VBL",
    "RADICO", "JYOTHYLAB", "BAJAJCON", "GILLETTE", "PGHH",
    "VMART", "VSTIND", "ZYDUSWELL", "BRITANNIA", "COLPAL",
    # Auto & Auto Ancillary
    "ASHOKLEY", "BHARATFORG", "EXIDEIND", "MOTHERSON", "MRF",
    "APOLLOTYRE", "CEATLTD", "TIINDIA", "ENDURANCE", "SUNDRMFAST",
    "SUPRAJIT", "WABCO", "GABRIEL", "SUBROS", "MINDAIND",
    "MAHINDCIE", "SCHAEFFLER", "SKFINDIA", "TIMKEN", "FIEMIND",
    # IT / Software
    "COFORGE", "LTIM", "MPHASIS", "OFSS", "PERSISTENT",
    "KPITTECH", "CYIENT", "LTTS",
    "TATAELXSI", "ZENSAR", "BSOFT", "INTELLECT",
    "MASTEK", "SONATSOFTW", "HAPPSTMNDS", "ROUTE", "ECLERX",
    # Banking & Finance
    "FEDERALBNK", "IDFCFIRSTB", "KARURVYSYA", "RBLBANK", "CUB",
    "DCBBANK", "UJJIVANSFB", "EQUITASBNK",
    "AUBANK", "ESAFSFB", "J&KBANK", "SOUTHBANK", "TMB",
    "CSBBANK", "KTKBANK",
    "MANAPPURAM", "AAVAS", "APTUS", "HOMEFIRST", "CREDITACC",
    "SPANDANA", "FUSION", "ARMANFIN", "SBFC", "UGROCAP",
    "MASFIN", "CHOLAFIN",
    # Pharma & Healthcare
    "ALKEM", "APOLLOHOSP", "GLENMARK", "IPCALAB", "NATCOPHARM",
    "ABBOTINDIA", "PFIZER", "SANOFI", "GLAXO",
    "LAURUSLABS", "GRANULES", "AJANTPHARM", "BIOCON", "ZYDUSLIFE",
    "ZYDUSLIFE", "SOLARA", "GLAND", "STRIDES",
    "POLYMED", "METROPOLIS", "THYROCARE",
    "FORTIS", "MAXHEALTH", "SYNGENE", "DIVISLAB",
    # Real Estate
    "DLF", "GODREJPROP", "PRESTIGE", "SOBHA", "BRIGADE",
    "MAHLIFE", "KOLTEPATIL", "PHOENIXLTD", "LODHA", "MACROTECH",
    "NESCO", "SUNTECK", "KEYSTONE",
    # Infrastructure & Construction
    "GMRAIRPORT", "IRB", "SADBHAV", "PNC", "KNRCON",
    "HGINFRA", "PSPPROJECT", "AHLUCONT", "CAPACITE", "GPPL",
    # Gas & Energy Distribution
    "ATGL", "MGL", "IGL", "GUJGASLTD", "GSPL", "AEGISLOG", "PETRONET",
    # Energy & Power
    "CESC", "JINDALSTEL", "TATAPOWER", "TORNTPOWER", "JSWENERGY",
    "NHPC", "SJVN",
    "SUZLON", "INOXWIND",
    "POWERMECH", "KEC", "KALPATPOWR", "PFC", "IRFC",
    "ADANIENSOL",
    # Consumer & Retail / Apparel
    "ABFRL", "BATAINDIA", "RELAXO", "METROBRAND", "CAMPUS",
    "SHOPERSTOP", "VEDANT",
    "MANYAVAR", "RAYMOND",
    "KPRMILL", "RUPA", "DOLLAR",
    # Manufacturing & Capital Goods
    "CUMMINSIND", "ESCORTS", "KFINTECH", "POLYCAB",
    "FINCABLES", "KEI", "APARINDS", "BHEL",
    "BEML", "BDL", "HAL", "GRINDWELL", "CARBORUNIV",
    "ASTRAL", "PRINCEPIPE", "SUPREMEIND", "NILKAMAL",
    # Specialty Chemicals
    "ATUL", "NOCIL", "NAVINFLUOR", "FLUOROCHEM", "DEEPAKNTR",
    "TATACHEM", "GNFC", "GSFC", "COROMANDEL", "CHAMBLFERT",
    "CLEAN", "FINEORG", "VINATI", "ROSSARI", "AARTIIND",
    "GALAXYSURF", "SUDARSCHEM", "DCMSHRIRAM",
    # Cement
    "SHREECEM", "RAMCOCEM", "JKCEMENT", "HEIDELBERG", "JKLAKSHMI",
    "BIRLACORPN", "NUVOCO", "SANGHIIND",
    # Metals & Mining
    "HINDZINC", "HINDCOPPER", "MOIL", "NMDC", "NATIONALUM",
    "RATNAMANI", "WELSPUNIND", "SARDA", "GPIL",
    "JINDALPOLY", "JINDALSAW", "MAHSEAMLES",
    # Telecom & Media
    "TATACOMM", "HFCL", "VINDHYATEL",
    "RAILTEL", "PVRINOX", "SAREGAMA", "NAZARA",
    # Logistics & Transport
    "BLUEDART", "DELHIVERY", "ACLGATI", "TCI",
    "CONCOR", "GATEWAY", "ALLCARGO", "VRLLOG",
    # Hospitality
    "INDHOTEL", "TAJGVK", "LEMONTREE", "CHALET", "EIH",
    "MAHINDHOLIDAY",
    # Ceramics & Building Materials
    "ORIENTBELL", "KAJARIACER", "SOMANYCER",
    # Agri & Fertilizers
    "PIIND", "ASTEC", "DHANUKA", "RALLIS",
    "BAYERCROP", "SHARDACROP", "KSCL", "INSECTICID",
    # Insurance
    "ICICIGI", "NIACL", "STARHEALTH", "GODIGIT", "POLICYBZR",
    # Digital / New Economy
    "PAYTM", "ZOMATO", "NYKAA", "EASEMYTRIP", "IXIGO",
    "RATEGAIN", "CARTRADE", "MAPMYINDIA",
    # Diversified / Conglomerates
    "RPGLIFE", "WOCKHARDT", "APLLTD",
    "JBCHEPHARM", "NATCOPHAR", "SEQUENT",
    # Capital Markets
    "CDSL", "CAMS", "MCX", "BSE", "ANGELONE",
    "MOTILALOFS", "IIFL", "5PAISA", "GEOJITFSL",
    # Staffing & Services
    "QUESS", "TEAMLEASE", "SIS",
    # Paints
    "INDIGOPNTS", "AKZOINDIA", "KANSAINER",
    # Engineering
    "ELGIEQUIP", "THERMAX", "TRIVENI", "GRINDWELL",
    "ABB", "CUMMINSIND", "VOLTAMPERE",
    # Wires & Cables
    "POLYCAB", "KEI", "FINCABLES", "APARINDS", "RR",
    # White Goods / Consumer Durables
    "VOLTAS", "BLUESTARCO", "AMBER", "DIXON", "PG",
    "ORIENTELEC", "BAJAJELEC", "CROMPTON", "VGUARD",
    # Tyres
    "MRF", "APOLLOTYRE", "CEATLTD", "BALKRISIND", "TVSSRICHAK",
    # Paper & Packaging
    "TNPL", "WESTERNINDIA", "TAMILNADUPAP", "JKPAPER", "CENTURYPLY",
    "GREENPANEL", "AIAENG",
    # Footwear
    "BATAINDIA", "RELAXO", "METROBRAND", "CAMPUS", "MIRZA",
    # Gems & Jewellery
    "TITAN", "RAJESHEXPO", "PCJEWELLER",
    # Railways
    "RVNL", "IRCON", "RITES", "IRCTC", "RAILTEL",
    "HBLENGINE", "TITAGARH",
    # Defence
    "HAL", "BDL", "BEML", "MIDHANI", "PARAS",
    # Textiles
    "TRIDENT", "RAYMOND", "VARDHMAN", "ALOKINDS", "HIMATSEIDE",
    "WELSPUNIND", "GRASIM",
    # Housing Finance
    "LICHSGFIN", "CANFINHOME", "REPCO",
    "PNBHOUSING", "APTUS", "HOMEFIRST", "AAVAS",
    # NBFC
    "BAJFINANCE", "BAJAJFINSV", "MANAPPURAM", "MUTHOOTFIN",
    "CHOLAFIN", "SHRIRAMFIN", "MAHINDCIE", "SUNDARMFIN",
    "M&MFIN", "SRTRANSFIN",
    # Microfinance
    "CREDITACC", "SPANDANA", "FUSION", "ARMANFIN", "SBFC",
    # Miscellaneous
    "TANLA", "NETWEB", "ONMOBILE", "XELPMOC",
]))

# ── Internal helpers ───────────────────────────────────────────────────────────

_BASE_DIR = Path(__file__).resolve().parent.parent  # repo root


def _is_valid_symbol(sym: str) -> bool:
    """
    Keep only clean NSE equity symbols — regular stocks that trade on yfinance.
    Rejects bonds/NCDs, suspended, SME, rights, settlement securities.
    Valid examples: RELIANCE, BAJAJ-AUTO, MCDOWELL-N, M&M, L&TFH
    """
    if not sym:
        return False
    # Must start with a letter
    if not sym[0].isalpha():
        return False
    # Reject index/market symbols with spaces (e.g. "INDIA VIX")
    if " " in sym:
        return False
    # Max 15 chars (MCDOWELL-N = 10, BAJAJ-AUTO = 10, BAJAJFINSV = 10)
    if len(sym) > 15:
        return False
    # Reject specific bad suffixes that indicate non-equity instruments
    # -ST=suspended, -BZ=trade-to-trade, -SF=settlement, -IT/-IL=institutional
    # -BE/-BL=rights/book, -SM=SME, -N0..-N9=bonds/NCDs, -NL=non-listed
    _BAD_SUFFIXES = (
        "-ST", "-BZ", "-SF", "-IT", "-IL", "-BE", "-BL", "-SM",
        "-N0", "-N1", "-N2", "-N3", "-N4", "-N5", "-N6", "-N7", "-N8", "-N9",
        "-NL", "-NI", "-NA", "-NB", "-NC", "-ND", "-NE", "-NF", "-NG",
    )
    for suf in _BAD_SUFFIXES:
        if sym.endswith(suf):
            return False
    # Reject if symbol ends in a digit after a hyphen (bond series like AAFS29A-N0)
    if "-" in sym:
        after_hyphen = sym.split("-")[-1]
        # Keep BAJAJ-AUTO, MCDOWELL-N; reject -N0, -N3, -BZ, -ST etc.
        if after_hyphen and after_hyphen[-1].isdigit():
            return False
        # Also reject 2-char suffixes that are all letters but in bad set
        if len(after_hyphen) == 2 and after_hyphen.isalpha() and after_hyphen not in ("AU", "MO"):
            return False
    # Reject ETF iNAV tickers (indicative NAV — not tradeable stocks)
    if sym.endswith("INAV"):
        return False
    # Reject symbols longer than 10 chars unless they're known valid patterns
    # (most real equity symbols are ≤10 chars; longer ones are usually ETF/index)
    if len(sym) > 10 and not any(c in sym for c in ("-", "&")):
        return False
    return True


def _is_non_stock_fund(symbol: str, name: str = "") -> bool:
    """True for ETFs/liquid-rate funds that can appear in NSE EQ-like sources.

    QuantTerm's broad scanner is a *stock* selector. Fund units have different
    return/risk mechanics (and pathological RSI/base patterns for 1-day liquid
    ETFs), so letting them compete with operating companies corrupts rankings.
    """
    sym = str(symbol or "").strip().upper()
    label = " ".join(str(name or "").strip().upper().split())
    if not sym:
        return False
    # Known fund symbols whose exchange codes do not identify them as ETFs.
    if sym == "MON100" or "LIQUID" in sym or sym.endswith(("ETF", "BEES")):
        return True
    return any(marker in label for marker in (
        " EXCHANGE TRADED FUND",
        " EXCHANGE TRADED ",
        " ETF",
        "MUTUAL FUND",
        "NIFTY 1D RATE LIQUID",
        "LIQUID RATE",
        "LIQUID - GROWTH",
        "GOLD ETF",
        "SILVER ETF",
    ))


def _dedupe_sorted(symbols: List[str]) -> List[str]:
    return sorted(set(s.strip().upper() for s in symbols if _is_valid_symbol(s.strip().upper())))


def _filter_to_instruments(symbols: List[str], token_map: dict) -> List[str]:
    """Drop symbols not in the Kite instrument token map — the AUTHORITY on
    what's actually tradeable/quotable on NSE. The pattern-based junk filter
    (_is_valid_symbol) can't catch a symbol that LOOKS clean but doesn't exist
    as a Kite instrument (e.g. AMIRCHAND — a stale NSE listing); such a symbol
    fails a Kite fetch + a Yahoo 404 every single scan cycle, forever.

    Two guards make this fail-SAFE (dropping a real stock only means it isn't
    scanned — never a wrong trade — but we still avoid it):
      • no-op if the map isn't substantially loaded (≤1000) — a failed/absent
        instrument load must never nuke the universe.
      • no-op if it would drop an implausibly large chunk (>15%) — that means
        the map is incomplete, not that 15% of NSE is junk."""
    if not token_map or len(token_map) <= 1000:
        return symbols
    kept = [s for s in symbols if s.upper() in token_map]
    dropped = len(symbols) - len(kept)
    if dropped == 0:
        return symbols
    if dropped > len(symbols) * 0.15:
        logger.warning("universe: instrument cross-check would drop %d/%d (>15%%) "
                       "— skipping (instrument map likely incomplete)",
                       dropped, len(symbols))
        return symbols
    logger.info("universe: dropped %d stale/junk symbols not in Kite instruments "
                "(e.g. AMIRCHAND) — no more per-cycle fetch misses", dropped)
    return kept


# ── Tier 1: Kite instruments cache ────────────────────────────────────────────

def _fetch_kite_cache() -> dict:
    """Broker instrument cache. Raises when it cannot be read at all."""
    cache_path = logs_path("instruments_cache.csv")
    if not cache_path.exists():
        raise FileNotFoundError(f"no instrument cache at {cache_path}")
    import pandas as pd
    df = pd.read_csv(cache_path, dtype=str, low_memory=False)
    required = {"tradingsymbol", "exchange", "instrument_type"}
    if not required.issubset(df.columns):
        # The file exists and parsed, but it is not the shape we know. That is
        # a schema change, NOT an empty market — the distinction is the whole
        # point of routing this through the acquisition contract.
        return {"symbols": [], "names": {}, "schema_ok": False,
                "detail": f"missing columns: {sorted(required - set(df.columns))}"}
    df = df[
        (df["exchange"].str.upper() == "NSE") &
        (df["instrument_type"].str.upper() == "EQ")
    ]
    symbols = df["tradingsymbol"].dropna().str.strip().str.upper().tolist()
    names: Dict[str, str] = {}
    if "name" in df.columns:
        for _, row in df.iterrows():
            sym = str(row["tradingsymbol"]).strip().upper()
            names[sym] = str(row.get("name", "")).strip()
    return {"symbols": [s for s in symbols if _is_valid_symbol(s)],
            "names": names, "schema_ok": True, "detail": ""}


# ── Tier 2: NSE equity list ───────────────────────────────────────────────────

def _fetch_nse_equity_list() -> dict:
    """Official NSE equity list. Raises on network/HTTP failure."""
    url = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept-Language": "en-US,en;q=0.9",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    }
    import io
    import requests
    import pandas as pd
    from data.source_permissions import require
    require(url)                      # defence in depth: raises SourcePermissionBlocked when refused
    resp = requests.get(url, headers=headers, timeout=15)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text), dtype=str)
    df.columns = [c.strip().upper() for c in df.columns]
    if "SYMBOL" not in df.columns:
        return {"symbols": [], "names": {}, "schema_ok": False,
                "detail": f"EQUITY_L.csv has no SYMBOL column; got {list(df.columns)[:8]}"}
    name_col = None
    for candidate in ("NAME OF COMPANY", "COMPANY NAME", "NAME"):
        if candidate in df.columns:
            name_col = candidate
            break
    symbols = df["SYMBOL"].dropna().str.strip().str.upper().tolist()
    names: Dict[str, str] = {}
    if name_col:
        for _, row in df.iterrows():
            sym = str(row["SYMBOL"]).strip().upper()
            names[sym] = str(row.get(name_col, "")).strip()
    return {"symbols": [s for s in symbols if _is_valid_symbol(s)],
            "names": names, "schema_ok": True, "detail": ""}


# ── Tier 3: local fallback CSV ────────────────────────────────────────────────

def _fetch_bundled_csv() -> dict:
    """The CSV shipped with the checkout. Last-known-good, not a live source."""
    csv_path = _BASE_DIR / "data" / "nse_symbols_fallback.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"bundled universe CSV missing at {csv_path}")
    import pandas as pd
    df = pd.read_csv(csv_path, dtype=str)
    df.columns = [c.strip().upper() for c in df.columns]
    if "SYMBOL" not in df.columns:
        return {"symbols": [], "names": {}, "schema_ok": False,
                "detail": "bundled CSV has no SYMBOL column"}
    name_col = "NAME" if "NAME" in df.columns else None
    symbols = df["SYMBOL"].dropna().str.strip().str.upper().tolist()
    names: Dict[str, str] = {}
    if name_col:
        for _, row in df.iterrows():
            sym = str(row["SYMBOL"]).strip().upper()
            names[sym] = str(row.get(name_col, "")).strip()
    return {"symbols": [s for s in symbols if _is_valid_symbol(s)],
            "names": names, "schema_ok": True, "detail": ""}


def _fetch_builtin_constant() -> dict:
    """The NIFTY500 constant compiled into the package. Never fails, and is
    therefore the only source that may not be preferred: reaching it means the
    desk is running on a hardcoded list and should say so."""
    return {"symbols": list(NIFTY500), "names": {}, "schema_ok": True,
            "detail": "built-in NIFTY500 constant"}


# ── Process-lifetime cache ────────────────────────────────────────────────────

_cached_universe: List[str] = []
_cached_names: Dict[str, str] = {}
_universe_loaded: bool = False


UNIVERSE_DATASET = "nse_universe"
UNIVERSE_PARSER_VERSION = "2"

_last_acquisition = None


def _universe_validator(payload) -> "Validation":
    """Tell a schema change apart from an empty answer.

    A source whose columns moved returns zero symbols, and zero symbols would
    otherwise read as "NSE has no equities today". One of those is a scraper to
    fix; the other has never happened.
    """
    from data.acquisition import EMPTY, PARSER_CHANGED, Validation

    if not isinstance(payload, dict):
        return Validation.bad(PARSER_CHANGED, "source returned an unexpected shape")
    if not payload.get("schema_ok", True):
        return Validation.bad(PARSER_CHANGED, str(payload.get("detail") or "schema changed"))
    symbols = payload.get("symbols") or []
    if not symbols:
        return Validation.bad(EMPTY, "source parsed cleanly but listed no symbols")
    return Validation.good(record_count=len(symbols))


def _universe_sources() -> list:
    from data.acquisition import Source, SourceTier

    return [
        Source("kite_instrument_cache", SourceTier.BROKER, _fetch_kite_cache,
               _universe_validator, identifier="logs/instruments_cache.csv"),
        Source("nse_equity_list", SourceTier.OFFICIAL_FILE, _fetch_nse_equity_list,
               _universe_validator,
               identifier="https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"),
        Source("bundled_csv", SourceTier.LAST_KNOWN_GOOD, _fetch_bundled_csv,
               _universe_validator, identifier="data/nse_symbols_fallback.csv"),
        Source("builtin_nifty500", SourceTier.LAST_KNOWN_GOOD, _fetch_builtin_constant,
               _universe_validator, identifier="data.nse_universe.NIFTY500"),
    ]


def last_universe_acquisition():
    """The provenance of the universe currently in memory, if any."""
    return _last_acquisition


def _load_universe() -> tuple:
    global _cached_universe, _cached_names, _universe_loaded, _last_acquisition
    if _universe_loaded:
        return _cached_universe, _cached_names

    from data.acquisition import acquire

    result = acquire(
        UNIVERSE_DATASET, _universe_sources(),
        parser_version=UNIVERSE_PARSER_VERSION,
    )
    _last_acquisition = result

    payload = result.value if result.ok else {}
    symbols: List[str] = list((payload or {}).get("symbols") or [])
    names: Dict[str, str] = dict((payload or {}).get("names") or {})

    if result.parser_changed:
        for attempt in result.attempts:
            if attempt.outcome == "PARSER_CHANGED":
                logger.error("universe source %s no longer matches its parser: %s",
                             attempt.source, attempt.detail)
    if not symbols:
        # Every source, including the built-in constant, failed. That should be
        # impossible; say so loudly rather than returning a quiet empty market.
        logger.error("universe acquisition returned nothing: %s", result.state)

    # Cross-check against the live Kite instrument map — removes stale NSE
    # listings (Tier-2 EQUITY_L.csv is broader than what Kite actually carries)
    # that would otherwise miss on every fetch. Guarded + fail-safe (see fn).
    try:
        from data.instruments import InstrumentManager
        symbols = _filter_to_instruments(symbols, InstrumentManager()._token_map)
    except Exception as exc:
        logger.debug("universe instrument cross-check skipped: %s", exc)

    # EQ-like exchange/broker lists can contain ETF and liquid-rate fund units.
    # They are tradeable instruments, but not operating-company stocks; exclude
    # them before the stock scanner so their near-monotonic NAV series cannot
    # manufacture RSI=100 / repeated-base "opportunities".
    fund_symbols = {
        str(sym).strip().upper()
        for sym in symbols
        if _is_non_stock_fund(sym, names.get(str(sym).strip().upper(), ""))
    }
    if fund_symbols:
        logger.info(
            "universe: excluded %d ETF/fund units from stock scanner",
            len(fund_symbols),
        )
    symbols = [s for s in symbols if str(s).strip().upper() not in fund_symbols]

    _cached_universe = _dedupe_sorted(symbols)
    _cached_names = {
        k: v for k, v in names.items()
        if _is_valid_symbol(k) and k not in fund_symbols
    }
    _universe_loaded = True
    return _cached_universe, _cached_names


# ── Public API ────────────────────────────────────────────────────────────────

def get_nse_universe() -> List[str]:
    """
    Returns list of NSE equity symbols (no .NS suffix), deduplicated, sorted,
    filtered to EQ segment instruments only. Result is cached for process lifetime.
    """
    syms, _ = _load_universe()
    return syms


def get_nifty500_universe() -> List[str]:
    """Returns the NIFTY 500 list — fast default for scanning (~500 stocks)."""
    return sorted(NIFTY500)


def get_nse_universe_with_names() -> Dict[str, str]:
    """Returns {symbol: company_name} dict for all NSE equities."""
    _, names = _load_universe()
    return dict(names)


def point_in_time_universe(as_of, path=None) -> dict:
    """Survivorship-aware membership: the symbols that were TRADEABLE on `as_of`,
    read from a point-in-time membership table (`logs/universe_history.json`, or
    QT_UNIVERSE_HISTORY_FILE / `path`). Each row: {symbol, listed, delisted?}.

    A symbol counts if listed ≤ as_of AND (no delisting OR delisted > as_of) — so
    a stock that was live then delisted is INCLUDED for the dates it traded, which
    is exactly what removes survivorship bias from a historical study.

    HONEST FALLBACK (invariant #1 — no fake data): when no history file exists we
    CANNOT reconstruct the past membership, so we return today's survivors with
    `survivorship_complete=False` and a note. Callers that can fill the table from
    official NSE bhavcopy (``refresh_universe_history``) should do that instead of
    inventing listing dates."""
    import pandas as pd
    import os as _os
    p = Path(path) if path else Path(
        _os.getenv("QT_UNIVERSE_HISTORY_FILE", str(logs_path("universe_history.json"))))
    asof = pd.Timestamp(as_of)
    if not p.exists():
        return {"as_of": str(asof.date()), "symbols": get_nse_universe(),
                "survivorship_complete": False,
                "note": ("no membership history on file — returning TODAY's "
                         "survivors; results built on this are survivorship-biased. "
                         "Supply logs/universe_history.json from NSE archives.")}
    try:
        rows = json.loads(p.read_text())
    except Exception as exc:
        return {"as_of": str(asof.date()), "symbols": get_nse_universe(),
                "survivorship_complete": False,
                "note": f"membership history unreadable ({exc}); using survivors."}
    if not isinstance(rows, list) or not rows:
        # Parseable but not a membership table (wrong schema, empty list): an
        # empty "complete" universe would read as "nothing was tradeable"
        # (GPT cross-review B-10). It is incomplete, and says so.
        return {"as_of": str(asof.date()), "symbols": get_nse_universe(),
                "survivorship_complete": False,
                "note": "membership history is not a non-empty list of {symbol, listed, delisted?} rows; "
                        "using survivors."}
    live: List[str] = []
    valid = 0
    for r in rows:
        try:
            sym = str(r["symbol"]).strip().upper()
            listed = pd.Timestamp(r["listed"])
            delisted = pd.Timestamp(r["delisted"]) if r.get("delisted") else None
            # A null/unparseable listing date (NaT), an empty symbol or a
            # delisting before the listing is not a membership row (QT-13).
            if not sym or pd.isna(listed) or (delisted is not None and (pd.isna(delisted) or delisted < listed)):
                continue
            valid += 1
            if listed <= asof and (delisted is None or delisted > asof):
                live.append(sym)
        except Exception:
            continue
    if not valid:
        return {"as_of": str(asof.date()), "symbols": get_nse_universe(),
                "survivorship_complete": False,
                "note": "membership history has no valid rows; using survivors."}
    return {"as_of": str(asof.date()), "symbols": sorted(set(live)),
            "survivorship_complete": True, "note": ""}


def universe_history_path() -> Path:
    import os as _os
    override = _os.getenv("QT_UNIVERSE_HISTORY_FILE")
    if override:
        return Path(override)
    return logs_dir() / "universe_history.json"


def refresh_universe_history(*, as_of=None, force: bool = False) -> dict:
    """Write ``logs/universe_history.json`` from official NSE bhavcopy membership.

    Does not invent IPO dates or delistings. First/last session in the on-disk
    official EQ archive is the membership window. Shallow stores stay incomplete.
    """
    import pandas as pd
    from data.bhavcopy_store import _MIN_DAYS, membership_rows

    path = universe_history_path()
    asof = as_of if as_of is not None else pd.Timestamp.today().date()
    rows, meta = membership_rows()
    sessions = int(meta.get("sessions") or 0)
    last_day = str(meta.get("last_day") or "")
    if not rows or sessions < _MIN_DAYS:
        info = point_in_time_universe(asof, path=path)
        info.update({
            "available": bool(info.get("survivorship_complete")),
            "source": "official_nse_bhavcopy",
            "written": 0,
            "sessions": sessions,
            "last_day": last_day,
        })
        if not info.get("survivorship_complete"):
            info["note"] = (
                info.get("note")
                or "official bhavcopy history is not yet deep enough for point-in-time membership"
            )
        return info

    path.parent.mkdir(parents=True, exist_ok=True)
    from core.atomic_io import atomic_write_text
    atomic_write_text(path, json.dumps(rows, indent=2))
    info = point_in_time_universe(asof, path=path)
    info.update({
        "available": True,
        "source": "official_nse_bhavcopy",
        "written": len(rows),
        "sessions": sessions,
        "last_day": last_day,
        "n_symbols": len(rows),
    })
    print(
        f"[UNIVERSE] official NSE bhavcopy membership · {len(rows)} symbols · "
        f"sessions={sessions} · last={last_day}",
        flush=True,
    )
    return info


def get_nse_universe_by_sector() -> Dict[str, List[str]]:
    """
    Returns {sector_name: [symbols]} if sector data is available, else empty dict.
    Sector data is only present when loaded from Kite instruments cache
    (which includes a 'sector' or 'segment' column).
    """
    cache_path = logs_path("instruments_cache.csv")
    if not cache_path.exists():
        return {}
    try:
        import pandas as pd
        df = pd.read_csv(cache_path, dtype=str, low_memory=False)
        df.columns = [c.strip().lower() for c in df.columns]
        required = {"tradingsymbol", "exchange", "instrument_type"}
        if not required.issubset(df.columns):
            return {}
        df = df[
            (df["exchange"].str.upper() == "NSE") &
            (df["instrument_type"].str.upper() == "EQ")
        ]
        sector_col = None
        for candidate in ("sector", "industry", "segment"):
            if candidate in df.columns:
                sector_col = candidate
                break
        if sector_col is None:
            return {}
        result: Dict[str, List[str]] = {}
        for _, row in df.iterrows():
            sym = str(row["tradingsymbol"]).strip().upper()
            sec = str(row.get(sector_col, "UNKNOWN")).strip() or "UNKNOWN"
            if not _is_valid_symbol(sym):
                continue
            result.setdefault(sec, []).append(sym)
        # Sort symbols within each sector
        return {sec: sorted(set(syms)) for sec, syms in result.items()}
    except Exception as exc:
        logger.warning("get_nse_universe_by_sector failed: %s", exc)
        return {}
