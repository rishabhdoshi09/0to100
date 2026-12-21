import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { fetchAccessMode, fetchChart, fetchDashboard, fetchHealth, sendControl, type AccessMode } from './api'
import { deskStartupLabel, deskStartupRecovery, deskStartupState, effectiveDataReady, type DeskStartupState } from './deskStartupState'
import { UNVERIFIED_ACCESS, accessPill, verifiedAccess } from './accessTruth'
import { apiUnresponsiveAfter, brokerIndicator } from './deskStatusIndicators'
import { createPollGate } from './pollGate'
import { deskRefreshBanner } from './deskBanner'
import { COMMAND_FUNCTIONS, parseCommand, shouldFocusCommandLine } from './commandLine'
import {
  CompareView,
  MarketScannerView,
  RadarHomeView,
  WatchlistView,
} from './marketRadarViews'
import { MarketReportsView, RecommendationsView } from './recommendationsViews'
import { DisplayDepthToggle } from './displayDepth'
import {
  EnhancedLongTermView,
  ExperienceHelpDrawer,
} from './experience'
import { MarketSidebar } from './MarketSidebar'
import { pageMeta } from './navigation'
import { EducationView } from './educationViews'
import { NewsView, OperationsRibbon, FnoView } from './marketViews'
import { ProductStockIntelligenceView, StockInvestigatorView } from './productViews'
import { DecisionWhyView } from './decisionWhyView'
import { ForwardEvidenceView } from './forwardEvidenceView'
import { EvolutionLabView } from './evolutionLabView'
import { ResearchDataView } from './researchData'
import {
  MarketInternalsView,
  PortfolioView,
} from './views'
import {
  CoverageView,
  LearningJournalView,
  ProductionBacktestView,
  StrategiesView,
  SystemHealthView,
} from './researchDeskViews'
import type { DisplayDepth } from './productLanguage'
import { addWatchlistItem, bootstrapProduct } from './productApi'
import { useScanRunner } from './scanRunner'
import {
  markInvestigate,
  readDeskNav,
  readSessionJson,
  writeDeskNav,
  writeSessionJson,
} from './sessionMemory'
import type { ChartBar, ControlName, DashboardPayload, OperationRecord } from './types'
import type { ReactNode } from 'react'

function activeSeed(dashboard: DashboardPayload, kind: string): OperationRecord | null {
  const active = dashboard.operations.active.find((item) => item.kind === kind)
  return active ?? null
}

const emptyDashboard: DashboardPayload = {
  generated_at: '',
  market: {
    available: false,
    health: 'Unavailable',
    summary: 'Preparing official market history…',
    trade_stance: 'QuantTerm is completing data lanes.',
    breadth: '—',
    leaders: [],
    laggards: [],
    nifty_change_1d: null,
    nifty_change_5d: null,
    vix: null,
    nifty_price: null,
    technical_details: {},
  },
  daily_wrap: [],
  scan: { available: false, universe_size: 0, summary: {}, records: [] },
  long_term: { available: false, summary: {}, records: [], job: {} },
  paper: {
    available: false,
    enabled: false,
    supervisor_running: false,
    capital: 0,
    equity: 0,
    equity_curve: [],
    open_risk: 0,
    risk_per_trade_pct: 0.01,
    max_positions: 0,
    open_positions: [],
    closed_trades: [],
    refusals: [],
    last_cycle: {},
  },
  autonomy: {
    available: false,
    running: false,
    process_running: false,
    state: 'UNKNOWN',
    plain_state: 'Checking autonomy status…',
    explanation: '',
    heartbeat_ist: '',
    scheduler_owner_pid: null,
    active_job: {},
    new_paper_entries: false,
    existing_exits: false,
    research_enabled: false,
    broker: {
      state: 'UNKNOWN',
      ready: false,
      live_data_ready: false,
      execution_ready: false,
      auth_ready: false,
      login_required: false,
      auth_status: 'UNKNOWN',
      reason_code: '',
      detail: 'Checking Zerodha live-data readiness…',
      snapshot_id: '',
    },
    capability_notes: [],
    active_failures: [],
    recent_dialogue: [],
    recent_transitions: [],
    jobs: {},
    jobs_recent: [],
    owner_state: {},
    live_feed: {},
    telegram: { configured: false, state: 'unavailable', headline: '', detail: '' },
    last_cycle: {},
  },
  operations: {
    available: false,
    running: false,
    worker_pid: null,
    heartbeat: '',
    active_lanes: {},
    counts: {},
    active: [],
    recent: [],
    latest: {},
  },
  news: {
    available: false,
    stats: { total: 0, important: 0, fno_linked: 0, macro: 0, sources: 0 },
    articles: [],
    source_health: [],
    latest_refresh: {},
  },
  fno: {
    available: false,
    source: 'unavailable',
    mapped_underlyings: 0,
    underlyings: [],
    exclusions: [],
  },
  data: {
    ready: false,
    snapshot: { ready: false, snapshot_id: '', latest_date: '', source: '' },
    bhavcopy: {
      ready: false,
      symbols: 0,
      sessions: 0,
      latest_date: '',
      csv_files: 0,
      cache_exists: false,
    },
    scan_saved: false,
    scan_records: 0,
    long_term_saved: false,
    long_term_records: 0,
    blockers: [],
  },
  conviction: [],
}

function dashboardHasWork(payload: DashboardPayload): boolean {
  return Boolean(
    payload.scan.scanned_at
    || payload.scan.records.length > 0
    || payload.long_term.records.length > 0
    || payload.data.ready,
  )
}

function slimDashboard(payload: DashboardPayload): DashboardPayload {
  return {
    ...payload,
    scan: { ...payload.scan, records: payload.scan.records.slice(0, 48) },
    long_term: { ...payload.long_term, records: payload.long_term.records.slice(0, 48) },
    news: { ...payload.news, articles: payload.news.articles.slice(0, 24) },
    conviction: payload.conviction.slice(0, 24),
    paper: {
      ...payload.paper,
      equity_curve: (payload.paper.equity_curve || []).slice(-40),
      closed_trades: (payload.paper.closed_trades || []).slice(0, 12),
    },
  }
}

function KeepPage({
  ids,
  active,
  seen,
  children,
}: {
  ids: string[]
  active: string
  seen: string[]
  children: ReactNode
}) {
  if (!ids.some((id) => seen.includes(id))) return null
  return <div hidden={!ids.includes(active)}>{children}</div>
}

function useIstClock() {
  const [now, setNow] = useState('')
  useEffect(() => {
    const tick = () => {
      setNow(new Date().toLocaleTimeString('en-IN', { timeZone: 'Asia/Kolkata', hour12: false }))
    }
    tick()
    const id = window.setInterval(tick, 1000)
    return () => window.clearInterval(id)
  }, [])
  return now
}

function App() {
  const nav = readDeskNav()
  const [dashboard, setDashboard] = useState<DashboardPayload>(() => (
    readSessionJson<DashboardPayload>('quantterm-dashboard') || emptyDashboard
  ))
  const [loading, setLoading] = useState(() => !readSessionJson('quantterm-dashboard'))
  const [error, setError] = useState('')
  const [active, setActive] = useState(nav.active || 'Home')
  const [seen, setSeen] = useState<string[]>([nav.active || 'Home'])
  const [compareSymbols, setCompareSymbols] = useState<string[]>(nav.compare || [])
  const [selected, setSelected] = useState(nav.selected || '')
  const [bars, setBars] = useState<ChartBar[]>([])
  const [controlState, setControlState] = useState('')
  const [query, setQuery] = useState('')
  const [helpOpen, setHelpOpen] = useState(false)
  const autoPrepareRef = useRef(false)
  const refreshGate = useRef(createPollGate())
  // A WARMING/REFRESHING projection is replaced server-side within seconds;
  // re-read it once soon instead of showing a degraded desk for a whole
  // 12 s poll interval (first open after idle used to read "Unavailable").
  const quickRetry = useRef<number | null>(null)
  const quickRetryCount = useRef(0)
  const healthGate = useRef(createPollGate())
  const healthFailures = useRef(0)
  const [startupState, setStartupState] = useState<DeskStartupState>('PREPARING_DATA')
  // CI acceptance runs on labelled synthetic history; never let it pass for market prices.
  const [fixtureLabel, setFixtureLabel] = useState('')
  const [healthReason, setHealthReason] = useState('')
  const [operatingState, setOperatingState] = useState<{ state: string; text?: string } | null>(null)
  const [accessMode, setAccessMode] = useState<AccessMode | null>(null)
  const istClock = useIstClock()
  const [depth, setDepth] = useState<DisplayDepth>(() => {
    const saved = window.localStorage.getItem('quantterm-display-depth')
    return saved === 'professional' ? 'professional' : 'simple'
  })

  const refresh = useCallback(async () => {
    // Hidden browser tabs do not need expensive dashboard projections.
    // Server-side paper supervision and market work continue independently.
    if (document.visibilityState === 'hidden') return
    if (!refreshGate.current.tryEnter()) return
    try {
      const payload = await fetchDashboard()
      const staleProjection = payload.response_meta?.stale === true
      setDashboard((prev) => {
        const next = dashboardHasWork(prev) && !dashboardHasWork(payload)
          ? {
              ...payload,
              scan: prev.scan.records.length
                ? staleProjection
                  ? { ...prev.scan, available: false, provenance: { ...prev.scan.provenance, data_current: false } }
                  : prev.scan
                : payload.scan,
              long_term: prev.long_term.records.length ? prev.long_term : payload.long_term,
              conviction: staleProjection ? [] : prev.conviction.length ? prev.conviction : payload.conviction,
              data: {
                ...payload.data,
                scan_saved: payload.data.scan_saved || prev.data.scan_saved,
                scan_records: Math.max(payload.data.scan_records || 0, prev.data.scan_records || 0),
              },
            }
          : payload
        writeSessionJson('quantterm-dashboard', slimDashboard(next))
        return next
      })
      setError(staleProjection ? 'DESK_SNAPSHOT_REFRESHING: prior rows are research-only until a new verified read completes.' : '')
      const allSymbols = [
        ...payload.scan.records.map((row) => row.symbol),
        ...payload.long_term.records.map((row) => row.symbol),
        ...payload.fno.underlyings.map((row) => row.symbol),
      ]
      const first = allSymbols[0] || ''
      setSelected((current) => current || first)
      refreshGate.current.succeed()
      quickRetryCount.current = staleProjection ? quickRetryCount.current + 1 : 0
      if (staleProjection && quickRetry.current === null && quickRetryCount.current <= 3) {
        quickRetry.current = window.setTimeout(() => {
          quickRetry.current = null
          void refresh()
        }, 3_000)
      }
    } catch (reason) {
      refreshGate.current.fail()
      setError(reason instanceof Error ? reason.message : 'Waiting for the market API')
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    let alive = true
    fetchAccessMode()
      .then((payload) => { if (alive) setAccessMode(payload) })
      .catch(() => {
        if (!alive) return
        // UI fails closed if it cannot prove mutation access (the backend remains
        // the actual security boundary), but says UNVERIFIED rather than claiming
        // a public deployment. Health probes re-verify every 10 s.
        setAccessMode((current) => current ?? UNVERIFIED_ACCESS)
      })
    return () => { alive = false }
  }, [])

  const marketScan = useScanRunner('MARKET_SCAN', {
    onComplete: () => void refresh(),
    seedOperation: activeSeed(dashboard, 'MARKET_SCAN'),
  })

  const longTermScan = useScanRunner('LONG_TERM_REFRESH', {
    onComplete: () => void refresh(),
    seedOperation: activeSeed(dashboard, 'LONG_TERM_REFRESH') || activeSeed(dashboard, 'LONG_TERM_SCAN'),
  })

  const marketReport = useScanRunner('MARKET_REPORT', {
    onComplete: () => void refresh(),
    seedOperation: activeSeed(dashboard, 'MARKET_REPORT') || activeSeed(dashboard, 'NEWS_REFRESH'),
  })

  const pipelineBusy = (dashboard.operations.active || []).some((item) => (
    item.kind === 'DATA_PREPARE'
    || item.kind === 'FNO_REFRESH'
    || item.kind === 'MARKET_SCAN'
    || item.kind === 'LONG_TERM_SCAN'
    || item.kind === 'LONG_TERM_REFRESH'
    || item.kind === 'NEWS_REFRESH'
    || item.kind === 'MARKET_REPORT'
    || item.kind === 'DUE_DILIGENCE_ACQUIRE'
  ))
  const scanPollingActive = (
    marketScan.isActive
    || longTermScan.isActive
    || marketReport.isActive
    || pipelineBusy
  )

  useEffect(() => {
    void refresh()
    const interval = scanPollingActive ? 8_000 : 12_000
    const timer = window.setInterval(() => void refresh(), interval)
    return () => window.clearInterval(timer)
  }, [refresh, scanPollingActive])

  // Probe on a steady cadence, not every time an expensive dashboard response
  // changes. Treat a single missed health request as transient, while a second
  // consecutive miss still raises an explicit connectivity warning.
  const hasSavedData = dashboardHasWork(dashboard)
  const dashboardReady = dashboard.data.ready
  const dashboardStale = dashboard.response_meta?.stale === true
  useEffect(() => {
    let active = true
    const probe = async () => {
      if (!healthGate.current.tryEnter()) return
      try {
        const payload = await fetchHealth()
        healthGate.current.succeed()
        healthFailures.current = 0
        if (!active) return
        // Every health probe carries the canonical access projection. A failed
        // one-shot /api/access must not leave the desk mislabelled for the session.
        const access = verifiedAccess(payload.access)
        if (access) setAccessMode(access)
        const resource = String(payload.resources?.state || '')
        const oldestAge = Number(payload.resources?.active_operation_age_s || 0)
        const next = deskStartupState({
          resourceState: resource,
          operationStuck: oldestAge >= 15 * 60,
          waitingForProvider: /provider|cooldown/i.test(String(payload.reason || payload.resources?.reason || '')),
          historyStale: payload.history?.current === false && hasSavedData,
          dataReady: effectiveDataReady({
            dashboardReady,
            dashboardStale,
            officialHistoryCurrent: payload.history?.current,
          }),
          hasSavedData,
        })
        setStartupState(next)
        setFixtureLabel(payload.history?.provenance === 'FIXTURE'
          ? String(payload.history?.provenance_label || 'ACCEPTANCE FIXTURE: synthetic prices, not market data')
          : '')
        setHealthReason(String(payload.resources?.reason || payload.reason || deskStartupRecovery(next)))
        setOperatingState(payload.operating_state?.state ? { state: payload.operating_state.state, text: payload.operating_state.text } : null)
      } catch {
        healthGate.current.fail(1500, 30_000)
        healthFailures.current += 1
        if (!active || !apiUnresponsiveAfter(healthFailures.current)) return
        const next = deskStartupState({
          apiUnresponsive: true,
          hasSavedData,
          dataReady: false,
        })
        setStartupState(next)
        setHealthReason(deskStartupRecovery(next))
      }
    }
    void probe()
    const timer = window.setInterval(() => void probe(), 10_000)
    return () => { active = false; window.clearInterval(timer) }
  }, [hasSavedData, dashboardReady, dashboardStale])

  useEffect(() => {
    if (autoPrepareRef.current || loading || error || accessMode === null) return
    if (accessMode.public_read_only) {
      autoPrepareRef.current = true
      return
    }
    if (readSessionJson('quantterm-auto-prepare-done')) {
      autoPrepareRef.current = true
      return
    }
    const scanReady = Boolean(dashboard.scan.available && dashboard.scan.records.length > 0)
      || Boolean(dashboard.scan.scanned_at)
    if (dashboard.data.ready && scanReady) {
      autoPrepareRef.current = true
      writeSessionJson('quantterm-auto-prepare-done', true)
      return
    }
    autoPrepareRef.current = true
    void bootstrapProduct()
      .then(() => {
        writeSessionJson('quantterm-auto-prepare-done', true)
        void refresh()
      })
      .catch(() => { autoPrepareRef.current = false })
  }, [loading, error, accessMode, dashboard.data.ready, dashboard.scan.available, dashboard.scan.records.length, dashboard.scan.scanned_at, refresh])

  useEffect(() => {
    window.localStorage.setItem('quantterm-display-depth', depth)
  }, [depth])

  useEffect(() => {
    if (!selected) {
      setBars([])
      return
    }
    fetchChart(selected)
      .then((result) => setBars(result.bars))
      .catch(() => setBars([]))
  }, [selected, dashboard.data.bhavcopy.ready, dashboard.data.bhavcopy.latest_date])

  useEffect(() => {
    if (selected) setQuery(selected)
  }, [selected])

  const openPage = useCallback((page: string) => {
    setActive(page)
    setSeen((prev) => (prev.includes(page) ? prev : [...prev, page]))
  }, [])

  useEffect(() => {
    writeDeskNav({ active, selected, compare: compareSymbols })
  }, [active, selected, compareSymbols])

  useEffect(() => {
    window.dispatchEvent(new Event('resize'))
  }, [active])

  const symbols = useMemo(() => {
    const values = [
      ...dashboard.scan.records.map((row) => row.symbol),
      ...dashboard.long_term.records.map((row) => row.symbol),
      ...dashboard.fno.underlyings.map((row) => row.symbol),
    ]
    return [...new Set(values)].sort()
  }, [dashboard.fno.underlyings, dashboard.long_term.records, dashboard.scan.records])

  const commandLineRef = useRef<HTMLInputElement | null>(null)

  useEffect(() => {
    // `/` jumps to the command line from anywhere on the desk (not while typing).
    const onKey = (event: KeyboardEvent) => {
      if (!shouldFocusCommandLine(event.key, event.target)) return
      event.preventDefault()
      commandLineRef.current?.focus()
      commandLineRef.current?.select()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  const openSearch = () => {
    if (!query.trim()) return
    const parsed = parseCommand(query, symbols)
    if (parsed.kind === 'error') {
      setControlState(parsed.message)
      window.setTimeout(() => setControlState(''), 4000)
      return
    }
    if (parsed.kind === 'symbol') {
      setSelected(parsed.symbol)
      setQuery(parsed.symbol)
      markInvestigate(parsed.symbol)
      openPage('Stock Intelligence')
      setControlState(`Opening verified workspace for ${parsed.symbol}`)
    } else {
      if (parsed.symbol) {
        setSelected(parsed.symbol)
        markInvestigate(parsed.symbol)
      }
      openPage(parsed.page)
      setControlState(`${parsed.symbol ? `${parsed.symbol} ` : ''}${parsed.code} → ${parsed.page}`)
    }
    window.setTimeout(() => setControlState(''), 2500)
  }

  const runControl = async (control: ControlName) => {
    if (accessMode?.public_read_only) {
      setControlState('Public view is read-only. Operator controls are disabled.')
      window.setTimeout(() => setControlState(''), 4000)
      return
    }
    setControlState('Starting…')
    try {
      const result = await sendControl(control)
      if (!result.accepted) {
        setControlState('Request was not accepted')
      } else if (result.operation_id) {
        setControlState('Operation queued — watch progress below')
      } else {
        setControlState('Queued successfully')
      }
      window.setTimeout(() => setControlState(''), 4000)
      window.setTimeout(() => void refresh(), 400)
    } catch (reason) {
      setControlState(reason instanceof Error ? reason.message : 'Control failed')
    }
  }

  const reportBase = accessMode?.public_read_only
    ? window.location.origin
    : `${window.location.protocol}//${window.location.hostname}:8766`
  const openEquityReport = () => {
    if (!selected) {
      setControlState('Select a stock before generating an equity evidence PDF')
      return
    }
    window.open(`${reportBase}/reports/equity/${encodeURIComponent(selected)}`, '_blank', 'noopener,noreferrer')
  }
  const openBasketReport = () => {
    window.open(`${reportBase}/reports/basket/long-term?limit=3`, '_blank', 'noopener,noreferrer')
  }

  const addToCompare = (symbol: string) => {
    setCompareSymbols((prev) => [...new Set([...prev, symbol.toUpperCase()])].slice(0, 5))
    openPage('Compare')
  }

  const addToWatchlist = async (symbol: string) => {
    if (accessMode?.public_read_only) {
      setControlState('Public view is read-only. Watchlist changes are disabled.')
      window.setTimeout(() => setControlState(''), 3000)
      return
    }
    try {
      await addWatchlistItem({ symbol, notes: 'From radar' })
      setControlState(`${symbol} added to watchlist`)
      window.setTimeout(() => setControlState(''), 2500)
    } catch {
      setControlState('Could not add to watchlist')
    }
  }

  const viewProps = {
    dashboard,
    selected,
    setSelected,
    bars,
    setActive: openPage,
    runControl,
    depth,
    marketScan,
    longTermScan,
    marketReport,
    publicReadOnly: accessMode?.public_read_only ?? true,
    activePage: active,
  }

  const primaryPages = [
    'Home', 'Market Scanner', 'Stock Intelligence', 'Stock Investigator', 'Long-Term Picks',
    'Compare', 'Watchlist', 'Command Center', 'Scanner', 'Recommendations', 'Market Reports',
    'Strategies', 'Learning', 'Coverage', 'Company Intelligence',
  ]
  const showOpsRibbon = !primaryPages.includes(active)
  const showReportActions = [
    'Stock Intelligence',
    'Research Data',
    'Long-Term Picks',
    'Long-Term',
    'Market Overview',
    'Market Internals',
  ].includes(active)
  const brokerView = brokerIndicator(dashboard.autonomy.broker)
  const [kiteNotice, setKiteNotice] = useState<{ ok: boolean; text: string } | null>(null)
  useEffect(() => {
    const params = new URLSearchParams(window.location.search)
    const result = params.get('kite')
    if (!result) return
    const messages: Record<string, { ok: boolean; text: string }> = {
      connected: { ok: true, text: 'Zerodha connected. Live prices and broker data are refreshing now (live orders stay locked).' },
      login_failed: { ok: false, text: 'Zerodha login was cancelled or failed. Tap CONNECT ZERODHA to try again.' },
      state_invalid: { ok: false, text: 'That Zerodha login could not be matched to a login started from this browser in the last 10 minutes, so it was refused. Tap CONNECT ZERODHA to start a fresh login.' },
      exchange_failed: { ok: false, text: 'Zerodha rejected the login. Check that your Kite app redirect URL is this desk’s /api/kite/callback, then try again.' },
    }
    setKiteNotice(messages[result] || { ok: false, text: `Zerodha login returned “${result}”.` })
    params.delete('kite')
    const rest = params.toString()
    window.history.replaceState(null, '', `${window.location.pathname}${rest ? `?${rest}` : ''}${window.location.hash}`)
  }, [])
  const accessView = accessPill(accessMode)
  const connectionBanner = error ? deskRefreshBanner(error, dashboardHasWork(dashboard)) : null
  const activePage = pageMeta(active)

  const keep = (ids: string[], node: ReactNode) => (
    <KeepPage ids={ids} active={active} seen={seen}>{node}</KeepPage>
  )

  const pages = (
    <>
      {keep(['Home', 'Command Center', 'Market'], <RadarHomeView {...viewProps} onCompare={addToCompare} onWatchlist={addToWatchlist} />)}
      {keep(['Market Scanner', 'Scanner'], <MarketScannerView {...viewProps} onCompare={addToCompare} />)}
      {keep(['Recommendations'], <RecommendationsView {...viewProps} />)}
      {keep(['Market Reports'], <MarketReportsView {...viewProps} />)}
      {keep(['Stock Intelligence'], (
        <ProductStockIntelligenceView
          {...viewProps}
          depth={depth}
          onCompare={addToCompare}
          onWatchlist={addToWatchlist}
        />
      ))}
      {keep(['Stock Investigator'], (
        <StockInvestigatorView
          {...viewProps}
          depth={depth}
          onCompare={addToCompare}
          onWatchlist={addToWatchlist}
        />
      ))}
      {keep(['Long-Term Picks', 'Long-Term'], <EnhancedLongTermView {...viewProps} />)}
      {keep(['Compare'], (
        <CompareView
          symbols={compareSymbols}
          setSymbols={setCompareSymbols}
          setActive={openPage}
          setSelected={setSelected}
          seedSymbols={[
            selected,
            ...dashboard.scan.records.map((row) => row.symbol),
            ...dashboard.long_term.records.map((row) => row.symbol),
          ]}
        />
      ))}
      {keep(['Watchlist'], (
        <WatchlistView
          setActive={openPage}
          setSelected={setSelected}
          onCompare={addToCompare}
          selected={selected}
        />
      ))}
      {keep(['Market Overview', 'Market Internals'], <MarketInternalsView {...viewProps} />)}
      {keep(['News & Events'], <NewsView {...viewProps} />)}
      {keep(['Education'], (
        <EducationView
          runControl={viewProps.runControl}
          setSelected={setSelected}
          setActive={openPage}
          newsRevision={dashboard.news.articles.length}
        />
      ))}
      {keep(['Why This Decision', 'Why'], <DecisionWhyView symbol={selected} onSelect={setSelected} suggestions={symbols.slice(0, 6)} />)}
      {keep(['Forward Evidence', 'Evidence'], <ForwardEvidenceView />)}
      {keep(['Evolution Lab', 'Evolution'], <EvolutionLabView />)}
      {keep(['Research Data', 'Data'], <ResearchDataView symbol={selected} />)}
      {keep(['Strategies'], <StrategiesView />)}
      {keep(['Backtest', 'Backtests'], <ProductionBacktestView {...viewProps} />)}
      {keep(['Learning'], <LearningJournalView />)}
      {keep(['Coverage'], <CoverageView />)}
      {keep(['F&O Desk'], <FnoView {...viewProps} />)}
      {keep(['Paper Portfolio', 'Portfolio'], <PortfolioView {...viewProps} />)}
      {keep(['System Health', 'Automation', 'Health'], <SystemHealthView {...viewProps} />)}
    </>
  )

  return (
    <div className="terminal-root reco-desk">
      <MarketSidebar active={active} setActive={openPage} dashboard={dashboard} />
      <main className="workspace">
        {kiteNotice ? (
          <div className={`kite-notice ${kiteNotice.ok ? 'ok' : 'bad'}`} role="status" data-testid="kite-login-notice">
            <span>{kiteNotice.text}</span>
            <button type="button" onClick={() => setKiteNotice(null)} aria-label="Dismiss" data-testid="kite-login-notice-dismiss">×</button>
          </div>
        ) : null}
        <header className="topbar">
          <div className="search-box">
            ⌕
            <input
              ref={commandLineRef}
              aria-label="Search NSE symbol or type a command"
              placeholder="Symbol or command ( / ) — RELIANCE DD · TCS WHY · FNO · PORT · HELP"
              title="Type a symbol, or <SYMBOL> <FUNCTION> (DES, GP, DD, FA, WHY, DATA), or a page (HOME, SCAN, RECO, N, RPT, MKT, LT, FNO, PORT, W, EVID, BT, EVO, LEARN, STRAT, COV, SYS, HELP). Press / to jump here."
              value={query}
              onChange={(event: { target: { value: string } }) => setQuery(event.target.value)}
              onKeyDown={(event: { key: string; currentTarget: HTMLInputElement }) => {
                if (event.key === 'Enter') openSearch()
                if (event.key === 'Escape') event.currentTarget.blur()
              }}
              list="quantterm-symbols"
            />
            <datalist id="quantterm-symbols">
              {COMMAND_FUNCTIONS.filter((fn) => !fn.needsSymbol).map((fn) => <option value={fn.code} key={`fn-${fn.code}`}>{fn.label}</option>)}
              {symbols.slice(0, 800).map((symbol) => <option value={symbol} key={symbol} />)}
            </datalist>
            <button type="button" onClick={openSearch}>Go</button>
          </div>
          <div className="top-status">
            <span className="reco-clock" title="Asia/Kolkata">{istClock || '—:—:—'} IST</span>
            <DisplayDepthToggle depth={depth} onChange={setDepth} />
            <button type="button" className="experience-help-trigger" onClick={() => setHelpOpen(true)}>What is this?</button>
            {accessView && (
              <span className="read-only-pill" title={accessView.title}>
                <i /> {accessView.label}
              </span>
            )}
            <span
              className={startupState === 'READY' ? 'live-pill' : (startupState === 'PREPARING_DATA' || startupState === 'WAITING_FOR_PROVIDER' ? 'work-pill' : 'offline-pill')}
              title={healthReason || deskStartupRecovery(startupState)}
            >
              <i /> {deskStartupLabel(startupState)}
            </span>
            {operatingState && !['READY', 'NO_ELIGIBLE_TRADE', 'RESEARCH_DEFERRED'].includes(operatingState.state) && (
              <span className="offline-pill" title={operatingState.text} data-testid="operating-state-pill">
                <i /> {operatingState.state.replace(/_/g, ' ')}
              </span>
            )}
            {fixtureLabel && (
              <span className="offline-pill" title={fixtureLabel} data-testid="fixture-data-pill">
                <i /> FIXTURE DATA · NOT MARKET PRICES
              </span>
            )}
            {brokerView.label === 'ZERODHA OK' ? (
              <span className={brokerView.tone} title={brokerView.title} data-testid="zerodha-status-pill">
                <i /> {brokerView.label}
              </span>
            ) : (
              <a
                className="zerodha-login-pill"
                href="/api/kite/login"
                title="Connect Zerodha: daily login for live prices (read-only; live orders stay locked)"
                data-testid="zerodha-login-pill"
              >
                <i /> CONNECT ZERODHA
              </a>
            )}
            <button type="button" onClick={() => void refresh()} aria-label="Refresh dashboard">↻</button>
          </div>
        </header>

        <section className="page-title">
          <div><h1>{activePage.title}</h1><p>{activePage.subtitle}</p></div>
          <div className="page-actions">
            {showReportActions && (
              <>
                <button type="button" disabled={!selected} onClick={openEquityReport}>Equity evidence PDF</button>
                <button type="button" onClick={openBasketReport}>Top-3 basket PDF</button>
              </>
            )}
            <span>{controlState || (loading ? 'Loading real state…' : `Updated ${dashboard.generated_at ? new Date(dashboard.generated_at).toLocaleTimeString('en-IN') : '—'}`)}</span>
          </div>
        </section>

        {connectionBanner && (
          <div className="api-degraded-banner" role="alert">
            <strong>{connectionBanner.title}</strong>
            <p>{connectionBanner.body}</p>
            <details>
              <summary>Technical details</summary>
              <pre>{error}</pre>
            </details>
            <button type="button" onClick={() => void refresh()}>Retry connection</button>
          </div>
        )}
        {showOpsRibbon && <OperationsRibbon dashboard={dashboard} />}
        {pages}
      </main>
      <ExperienceHelpDrawer page={active} open={helpOpen} onClose={() => setHelpOpen(false)} />
    </div>
  )
}

export default App