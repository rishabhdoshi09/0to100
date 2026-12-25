import { fetchJson } from './http'
import type { DisplayAuthority } from './recommendationAuthority'
import type { ControlName, ConvictionRecord, LongTermRecord, NewsArticle, ScanRecord } from './types'

export type ProductLane = {
  key: string
  label: string
  meaning: string
  status: 'FRESH' | 'STALE' | 'MISSING' | 'UNKNOWN_DATE' | string
  available: boolean
  as_of: string
  age_seconds: number | null
  max_age_seconds: number
  weight: number
  earned_weight: number
  action: string
  details: string
}

export type ProductReadiness = {
  schema_version: number
  generated_at: string
  score: number
  state: 'READY' | 'PARTIAL' | 'INCOMPLETE' | 'EMPTY' | string
  summary: string
  lanes: ProductLane[]
  blockers: string[]
  recommended_action: string
}

export type IntelligenceMetric = {
  key: string
  label: string
  value: number | string | null
  unit: string
  meaning: string
  interpretation: string
}

export type IntelligenceSource = {
  name: string
  available: boolean
  status: string
  as_of: string
  age_days: number | null
  max_age_days: number
  meaning: string
}

export type StockWorkspace = {
  schema_version: number
  generated_at: string
  symbol: string
  company: string
  sector: string
  state: string
  summary: string
  confidence_pct: number
  gaps: string[]
  technical: {
    available: boolean
    latest_date?: string
    close?: number
    ema20?: number | null
    ema50?: number | null
    ema200?: number | null
    rsi14?: number | null
    atr14?: number | null
    atr_pct?: number | null
    high_52w?: number | null
    low_52w?: number | null
    from_high_pct?: number | null
    volume_ratio?: number | null
    trend: string
    trend_explanation: string
    metrics: IntelligenceMetric[]
  }
  fundamentals: {
    available: boolean
    coverage_pct: number
    score?: number | null
    classification?: string
    quality_factors: string[]
    risk_flags: string[]
    metrics: IntelligenceMetric[]
    company_about: string
    fetched_at: string
    section_as_of: Record<string, string>
  }
  scanner: ScanRecord
  long_term: LongTermRecord
  news: NewsArticle[]
  fno: Record<string, unknown>
  sources: IntelligenceSource[]
  next_actions: Array<{ control: ControlName | 'REFRESH_STOCK_FUNDAMENTALS'; label: string }>
  case?: RecommendationCase
  decision_memory?: {
    symbol?: string
    stance?: string
    setup_quality?: { score?: number | null; label?: string }
    similar?: RecommendationCase['similar']
    why_not?: { found?: boolean; line?: string; label?: string; verdict?: string; n_observations?: number }
    trust?: { n?: number; line?: string; status?: string }
    edge?: { profile?: string; line?: string }
    places_orders?: boolean
  }
}

export type CommandCenterWorkspace = {
  generated_at: string
  market_health: string
  market_summary: string
  trade_stance: string
  breadth: string
  scan_universe: number
  momentum_count: number
  ready_count: number
  near_breakout_count: number
  long_term_count: number
  fundamental_coverage_pct: number
  paper_capital: number
  paper_equity: number
  paper_return_pct: number
  open_position_count: number
  open_risk: number
  autonomy_running: boolean
  autonomy_state: string
  heartbeat_ist: string
  top_setups: ScanRecord[]
  top_long_term: LongTermRecord[]
  insights: string[]
}

export type ScannerWorkspaceRow = ScanRecord
  & Partial<ConvictionRecord>
  & Partial<LongTermRecord>
  & {
    _source?: string
    change_5d_pct?: number | null
    breakout_state?: string | null
    momentum_state?: string | null
    setup_label?: string | null
    relative_strength?: number | null
    risk_label?: string | null
    decision?: string | null
    why?: string | null
    entry?: number | null
    stop?: number | null
    target?: number | null
  }

export type ScannerWorkspace = {
  generated_at: string
  mode: string
  source: string
  scanned_at: string
  universe_size: number
  rows: ScannerWorkspaceRow[]
}

function request<T>(url: string, init?: RequestInit): Promise<T> {
  return fetchJson<T>(url, { headers: { Accept: 'application/json' }, ...init })
}


export const fetchProductReadiness = (): Promise<ProductReadiness> =>
  request('/api/product-readiness', { headers: { Accept: 'application/json' } })

export const bootstrapProduct = (): Promise<{
  accepted: boolean
  message: string
  sequential?: boolean
  queued_kind?: string | null
  scan_reused?: boolean
  operations: Array<{ kind: string; operation_id: string; status: string; created: boolean }>
  pipeline?: DeskPipeline
  readiness: ProductReadiness
}> => request('/api/product-bootstrap', {
  method: 'POST',
  headers: { Accept: 'application/json' },
})

export const fetchStockIntelligence = (symbol: string): Promise<StockWorkspace> =>
  request(`/api/stock-intelligence/${encodeURIComponent(symbol)}`, {
    headers: { Accept: 'application/json' },
  })

export type DueDiligenceKpi = {
  id: string
  label: string
  pillar: string
  available: boolean
  trend: string
  fact: string
  interpretation: string
  implication: string
  formula?: string
  source: string
  source_url: string
  source_date: string
  confidence: string
  table?: string
  provenance?: {
    value?: number | string | null
    period?: string
    source?: string
    source_url?: string
    retrieved_at?: string
    published_at?: string
    source_type?: string
    source_type_label?: string
    confidence?: string
    raw_reference?: string
  }
  snapshot?: {
    current: number | null
    current_period?: string
    previous?: number | null
    previous_period?: string
    year_ago?: number | null
    year_ago_period?: string
    qoq_change?: number | null
    yoy_change?: number | null
    points?: { period: string; value: number }[]
  }
  availability_state?: string
  availability_label?: string
  importance?: string
  implemented?: boolean
  reliability?: string
  reliability_label?: string
  period_policy?: string
  definition?: string
  source_count?: number
  source_consensus?: string
  agreeing_sources?: string[]
  period_type?: string
  reporting_basis?: string
}

export type DueDiligenceEvent = {
  headline: string
  published_at: string
  source: string
  url: string
  official: boolean
  verified: boolean
  event_type: string
  category?: string
  impact: string
  summary: string
  materiality?: string
  materiality_basis?: string
  original_source?: string
}

export type OptionChainSnapshot = {
  available: boolean
  acquired?: boolean
  expiry?: string | null
  spot?: number | null
  call_oi?: number | null
  put_oi?: number | null
  pcr?: number | null
  max_pain?: number | null
  atm_strike?: number | null
  atm_iv?: number | null
  top_call_oi?: { strike: number; oi: number }[]
  top_put_oi?: { strike: number; oi: number }[]
  n_strikes?: number
  source?: string
  source_url?: string
  reason?: string
  note?: string
  not_a_signal?: boolean
  places_orders?: boolean
}

export type DueDiligenceFlag = {
  id: string
  title: string
  kind: string
  fact: string
  source?: string
  source_date?: string
  url?: string
  severity?: string
  rule?: string
  triggered_value?: unknown
  threshold?: unknown
  evidence?: string
}

export type InvestigatorMatch = {
  symbol: string
  company: string
  label: string
  match?: string
}

export type DueDiligenceReport = {
  schema_version: number
  symbol: string
  company: string
  profile: {
    sector: string
    industry: string
    framework_id: string
    framework_reason: string
    business_model: string
    sub_sector?: string
    revenue_drivers: string
    about: string
    classification_note?: string
  }
  framework: { id: string; label: string; blurb: string; sub_sector?: string; business_model?: string; peer_note?: string }
  technical_context: {
    available: boolean
    scanner_status: string
    scanner_score: number | null
    sepa_score: number | null
    breakout_grade: string | null
    breakout_quality: string
    chase_risk: boolean
    detail: string
  }
  fundamental_quality: {
    score: number | null
    label: string
    coverage_pct: number
    score_coverage_pct?: number
    raw_awarded?: number
    evaluated_weight?: number
    scoring_weight?: number
    explain: string
    breakdown?: {
      explain?: string
      pillars?: { id: string; label: string; awarded: number | null; max: number; display: string; explain?: string; formula?: string }[]
    }
  }
  research_coverage?: {
    coverage_pct: number
    available_n?: number
    required_n?: number
    summary?: string
    needs_acquire?: boolean
    to_fetch?: string[]
    latest_data_refresh?: string | null
    not_a_quality_score?: boolean
    datasets?: {
      id: string
      label: string
      status: string
      required?: boolean
      present?: boolean
      age_label?: string | null
      checked_at?: string | null
    }[]
  }
  framework_audit?: {
    id?: string
    label?: string
    decision_n?: number
    implemented_n?: number
    implementation_coverage_pct?: number
    summary?: string
    decision_metrics?: {
      id?: string
      label?: string
      importance?: string
      implemented?: boolean
      reliability?: string
      reliability_label?: string
      populated?: boolean
      company_state?: string
      definition?: string
    }[]
  }
  implementation_coverage_pct?: number
  sector_kpi_label?: string
  sector_kpi_detail?: string
  decision_coverage?: {
    coverage?: number
    coverage_pct?: number
    critical_n?: number
    critical_available?: number
  }
  decision_coverage_pct?: number
  missing_evidence?: {
    id?: string
    label?: string
    importance?: string
    availability_state?: string
    reason?: string
  }[]
  critical_metrics_missing?: string[]
  confirmation_reason?: string
  confirmation_qualifier?: string
  deeper_acquire_available?: boolean
  business_trend: string
  financial_strength: string
  earnings_quality: string
  balance_sheet_quality: string
  governance_risk: string
  news_event_impact: string
  vs_technical_setup: string
  fundamental_confirmation?: string
  vs_detail: string
  strengths: string[]
  concerns: string[]
  unavailable: string[]
  what_changed: string[]
  red_flags: DueDiligenceFlag[]
  thesis_breakers?: Array<{
    title: string
    severity?: string
    evidence?: string
    source?: string
    source_date?: string
    why_it_matters?: string
  }>
  flag_groups?: {
    critical?: DueDiligenceFlag[]
    warnings?: DueDiligenceFlag[]
    monitor?: DueDiligenceFlag[]
    n_critical?: number
    n_warnings?: number
    n_monitor?: number
  }
  watch_next: string[]
  kpis: DueDiligenceKpi[]
  events: DueDiligenceEvent[]
  as_of: {
    latest_financial_period: string
    fundamentals_fetched_at: string
    fundamentals_freshness: string
    latest_material_news: string
    scan_scanned_at: string
    generated_at: string
    evidence_pack_coverage_pct?: number
    autonomy_acquired_at?: string
    latest_data_refresh?: string
  }
  extracted_guidance?: {
    tone: string
    excerpt: string
    excerpts?: string[]
    source: string
    source_url?: string
    source_date?: string
    method?: string
    not_an_llm?: boolean
  }[]
  thesis?: {
    kind: string
    not_an_llm: boolean
    text: string
    basis: string[]
  }
  autonomy?: {
    acquired_at?: string | null
    steps?: { id: string; ok?: boolean; error?: string }[]
    downloads?: { ok?: boolean; url?: string; path?: string; error?: string }[]
    still_missing?: string[]
    files_on_disk?: string[]
    option_chain?: OptionChainSnapshot | null
    not_an_llm?: boolean
  }
  evidence_pack?: {
    coverage_pct: number
    empty_note?: string
    gaps: { key: string; label: string; status: string; why: string; instructions: string; source_attached: boolean; link_label: string; link_url: string }[]
    management_commentary: { speaker: string; topic: string; commentary: string; event_date: string; source_url: string }[]
    order_book: { metric: string; fact: string; as_of: string; source_url: string }[]
    peers: { name: string; fact: string }[]
    snapshot_metrics: { id: string; label: string; available: boolean; fact: string; interpretation: string; implication: string; source: string }[]
    option_chain?: OptionChainSnapshot
    next_actions: { id: string; label: string; page?: string; control?: string; detail: string }[]
  }
  long_term_overlay?: {
    classification?: string | null
    quality_factors?: string[]
    risk_flags?: string[]
    note?: string
  }
  first_screen?: {
    company?: string
    ticker?: string
    selected_by?: string
    technical_score?: number | null
    sepa_score?: number | null
    breakout_quality?: string
    fundamental_quality?: number | null
    fundamental_quality_label?: string
    score_coverage_pct?: number
    data_coverage_pct?: number
    decision_coverage_pct?: number
    confirmation_reason?: string
    confirmation_qualifier?: string
    critical_metrics_missing?: string[]
    missing_evidence?: { id?: string; label?: string; importance?: string; reason?: string; availability_state?: string }[]
    deeper_acquire_available?: boolean
    sector_kpi_detail?: string
    fundamental_confirmation?: string
    vs_detail?: string
    business_trend?: string
    earnings_trend?: string
    balance_sheet?: string
    critical_red_flags?: number
    warnings?: number
    latest_financial_quarter?: string
    latest_data_refresh?: string
    data_freshness?: string
    research_coverage_pct?: number
    research_coverage_summary?: string
    research_coverage_needs_acquire?: boolean
    implementation_coverage_pct?: number
    implementation_coverage_summary?: string
    framework_audit_metrics?: {
      id?: string
      label?: string
      importance?: string
      implemented?: boolean
      reliability_label?: string
      company_state?: string
    }[]
    sector_kpis?: string
    sector_kpi_framework?: string
    sub_sector?: string
    business_model?: string
    improving?: string[]
    deteriorating?: string[]
    recent_material_events?: { date?: string; headline?: string; category?: string; materiality?: string; source?: string; url?: string }[]
    technical_reason?: string[]
    fundamental_evidence?: string[]
    sections?: string[]
  }
  company_snapshot?: Record<string, unknown>
  cash_flow_quality?: { applicable?: boolean; label?: string; detail?: string; flags?: DueDiligenceFlag[]; metrics?: { id: string; label: string; available: boolean; fact: string; formula?: string }[] }
  peers?: { available?: boolean; detail?: string; ranks?: { metric: string; quartile: string; formula?: string; rank?: number; n?: number; value?: number }[]; rows?: { name: string; fact?: string }[] }
  filings?: { title?: string; category?: string; url?: string; source?: string; published_at?: string }[]
  sources?: { source?: string; source_url?: string; period?: string; source_type_label?: string; retrieved_at?: string }[]
  source_conflicts?: { field?: string; status?: string; note?: string; preferred?: { value?: unknown; source?: string }; other?: { value?: unknown; source?: string } }[]
  named_quality_scores?: {
    available?: boolean
    detail?: string
    scores?: {
      id: string
      label: string
      available?: boolean
      score?: number | null
      label_text?: string
      detail?: string
      band?: string
      measured?: number
      max?: number
    }[]
  }
  places_orders: boolean
  disclaimer: string
  question: string
}

export const fetchDueDiligence = (symbol: string): Promise<DueDiligenceReport> =>
  request(`/api/due-diligence/${encodeURIComponent(symbol)}`, {
    headers: { Accept: 'application/json' },
  })

export const fetchFrameworkAudit = (framework = ''): Promise<Record<string, unknown>> => {
  const query = framework ? `?framework=${encodeURIComponent(framework)}` : ''
  return request('/api/due-diligence/framework-audit' + query, {
    headers: { Accept: 'application/json' },
  })
}

export const acquireDueDiligence = (
  symbol: string,
  mode: 'missing_or_stale' | 'all' = 'missing_or_stale',
  opts?: { asyncJob?: boolean },
): Promise<{
  accepted: boolean
  symbol: string
  mode?: string
  async?: boolean
  created?: boolean
  operation_id?: string
  operation_status?: string
  acquire?: Record<string, unknown>
  report?: DueDiligenceReport
  places_orders: boolean
}> => {
  const params = new URLSearchParams({ mode })
  if (opts?.asyncJob) params.set('async_job', 'true')
  return request(`/api/due-diligence/${encodeURIComponent(symbol)}/acquire?${params.toString()}`, {
    method: 'POST',
    headers: { Accept: 'application/json' },
  })
}

export const fetchInvestigatorSuggest = (query: string): Promise<{ query: string; matches: InvestigatorMatch[]; engine: string }> =>
  request(`/api/stock-investigator/suggest?q=${encodeURIComponent(query)}&limit=8`, {
    headers: { Accept: 'application/json' },
  })

export type TradePlan = {
  available: boolean
  symbol: string
  message?: string
  tradeable?: boolean
  reason?: string
  entry?: number
  stop?: number
  target?: number | null
  qty?: number
  invested?: number
  rupee_risk?: number
  capped?: boolean
  pct_of_capital?: number
  risk_pct_of_capital?: number
  reward_risk?: number | null
  invalidation_pct?: number
  suggested_risk_pct?: number
  open_risk_pct_before?: number | null
  open_risk_pct_after?: number | null
  heat_verdict?: string
  heat_warnings?: string[]
  correlation_status?: string
  correlated_with?: string[]
  market_health?: string
  market_risk_factor?: number
  capital?: number
  summary?: string
}

// Read-only risk-first plan for a scanned candidate. Never places an order.
export const fetchTradePlan = (symbol: string): Promise<TradePlan> =>
  request(`/api/trade-plan/${encodeURIComponent(symbol)}`, {
    headers: { Accept: 'application/json' },
  })

export const refreshStockFundamentals = (symbol: string): Promise<{
  accepted: boolean
  symbol: string
  sections: Record<string, number | boolean>
  workspace: StockWorkspace
}> => request(`/api/stock-intelligence/${encodeURIComponent(symbol)}/refresh-fundamentals`, {
  method: 'POST',
  headers: { Accept: 'application/json' },
})

export const fetchCommandCenterWorkspace = (): Promise<CommandCenterWorkspace> =>
  request('/api/command-center-workspace', { headers: { Accept: 'application/json' } })

export const fetchScannerWorkspace = (mode: string): Promise<ScannerWorkspace> =>
  request(`/api/scanner-workspace/${encodeURIComponent(mode)}`, {
    headers: { Accept: 'application/json' },
  })

export type DeskPipelineStep = {
  id: string
  title: string
  page: string
  why: string
  kind?: string | null
  state: string
  latest_status?: string | null
}

export type DeskPipeline = {
  sequential: boolean
  queued_kind?: string | null
  queued_created?: boolean
  current?: {
    id: string
    title: string
    kind?: string | null
    status: string
    why: string
    page: string
  } | null
  steps: DeskPipelineStep[]
  message: string
  page?: string
  scan_reused?: boolean
  operations?: Array<{ kind?: string; operation_id?: string; status?: string; created?: boolean }>
  active_kind?: string | null
}

export type RadarHome = {
  generated_at: string
  market_session: string
  market_health: string
  breadth: string
  nifty_change_1d: number | null
  vix: number | null
  leaders: string[]
  laggards: string[]
  scan_scanned_at: string
  long_term_scanned_at: string
  universe_size: number
  lanes: {
    breakouts: ScannerWorkspaceRow[]
    momentum: ScannerWorkspaceRow[]
    long_term_picks: ScannerWorkspaceRow[]
  }
  counts: { breakouts: number; momentum: number; long_term_picks: number; sniper_breakouts?: number }
  best_breakout?: ScannerWorkspaceRow | null
  best_among_fundamentals?: ScannerWorkspaceRow | null
  best_of_best?: ScannerWorkspaceRow[]
  best_among_note?: string
  sniper_candidates?: ScannerWorkspaceRow[]
  best_setups?: ScannerWorkspaceRow[]
  best_setups_note?: string
  ranking_legend?: {
    best_setups?: string
    best_technical_breakout?: string
    best_among_breakouts?: string
  }
  scan_shared_note?: string
  sepa_rank_used?: boolean
  second_screen_counts?: {
    sniper?: number
    sepa_overlay?: number
    long_term_funds?: number
    sniper_with_second_screen?: number
  }
  scan_progress?: {
    active?: boolean
    stage?: string
    current?: number
    total?: number
    pct?: number | null
    eta_s?: number | null
    eta_label?: string
  }
  telegram?: {
    configured?: boolean
    state?: string
    headline?: string
    detail?: string
    scan_reason?: string
    sniper_reason?: string
    sniper_watch?: number
    live_ticks?: boolean
    last_error?: string
  }
  desk_pipeline?: DeskPipeline | null
  home_os?: HomeOperatingSystem | null
}

export type HomeAction = {
  id?: string
  control?: string
  label: string
  kind?: 'control' | 'instruction' | 'refresh' | string
  instruction?: string
}

export type BuyOnlyRow = {
  symbol: string
  company?: string
  cmp?: number | null
  entry?: number | null
  stop?: number | null
  target?: number | null
  reward_r?: number | null
  downside_to_stop_pct?: number | null
  upside_to_target_pct?: number | null
  edge_r?: number | null
  edge_lower_r?: number | null
  edge_source?: string
  signals?: string[]
  win_probability_pct?: number | null
  why?: string
}

export type BuyOnlySection = {
  rows: BuyOnlyRow[]
  count: number
  verified: boolean
  withheld_count: number
  scanner_buys?: number
  session?: string
  scanned_at?: string
  empty_reason?: string
  admission_reason?: 'ELIGIBLE_BUY' | 'SCAN_NOT_CURRENT' | 'EVIDENCE_UNAVAILABLE' | 'NO_PROVEN_EDGE' | 'NO_SETUP'
  admission_headline?: string
  admission_action?: string
  rule?: string
}

export type LearningScorecardSummary = {
  available?: boolean
  generated_at?: string
  headline?: string
  net_edge?: {
    verdict?: string
    sessions?: number | null
    n?: number | null
    mean_R_per_session?: number | null
    ci95_R?: number[] | null
    sessions_needed_for_0_10R?: number | null
  }
  calibration?: {
    verdict?: string
    auc?: number | null
    brier_skill?: number | null
    top_bucket_score_as_prob?: number | null
    top_bucket_realized_win_rate?: number | null
  }
  paper_trades_settled?: number | null
  decisions_changed_by_learning?: number | null
  stage?: number | null
  verdicts?: Record<string, string>
  blockers?: Record<string, string[]>
  live_trading?: string
}

export type DecisionFunnelCandidate = {
  symbol: string
  company?: string | null
  price?: number | null
  entry?: number | null
  stop?: number | null
  target?: number | null
  reward_risk?: number | null
  edge_r?: number | null
  edge_lower_r?: number | null
  edge_source?: string | null
  signals?: string[]
  why?: string | null
  decision_status: string
  fno_available?: boolean
}

export type DecisionFunnel = {
  schema?: string
  session?: string
  scanned_at?: string
  state: string
  binding_constraint?: string | null
  why?: string
  what_would_change?: string
  stages: Array<{ stage: string; label: string; count: number; detail?: Record<string, number> }>
  statuses?: Record<string, number>
  reconciled?: boolean
  evidence?: { bar_edge_r?: number; best_edge_r?: number | null; best_symbol?: string | null; best_lower_r?: number | null }
  eligible?: DecisionFunnelCandidate[]
  research_only?: DecisionFunnelCandidate[]
  matured_rejections?: { available?: boolean; n?: number; signal_days?: number; mean_gross_pct?: number; mean_net_pct?: number; share_positive?: number; cost_pct?: number }
}

export type HomeOperatingSystem = {
  schema_version?: number
  state: string
  headline: string
  subtext: string
  need_me?: boolean
  observe_only?: boolean
  observe_only_date?: string
  primary_action?: HomeAction | null
  secondary_actions?: HomeAction[]
  now?: string
  next?: string
  progress?: { kind?: string; label?: string; current?: number | null; total?: number | null; status?: string } | null
  today?: {
    market_open?: boolean
    market_phase?: string
    market_mood?: string
    scan_age?: string
    data_fresh?: boolean
    expected_session?: string
    available_session?: string
    stale_sessions?: number | null
    history_reason_code?: string
    last_automatic_action?: string
    next_automatic_action?: string
  }
  opportunities?: Array<{
    what?: string
    found?: string
    meaning?: string
    action?: string
    label?: string
    why?: string
    technical?: string
    candidate_status?: string
    cmp?: number | null
    entry?: number | null
    stop?: number | null
    target?: number | null
    upside_to_target_pct?: number | null
    downside_to_stop_pct?: number | null
    confidence_score?: number | null
    win_probability_pct?: number | null
    expected_return_pct?: number | null
    holding_limit_sessions?: number | null
    confidence_source?: string
    effective_n?: number | null
    confidence_note?: string
    champion_policy_id?: string
    champion_policy_version?: number
    champion_policy_fingerprint?: string
    evolution_consensus?: {
      qualified_count?: number
      selecting_count?: number
      consensus_pct?: number
      main_dissent_reason?: string | null
      dissent_breakdown?: Record<string, number>
    }
  }>
  buy_only?: BuyOnlySection | null
  decision_funnel?: DecisionFunnel | null
  research_watchlist?: Array<{
    entry?: number | null
    stop?: number | null
    target?: number | null
    expected_return_pct?: number | null
    holding_limit_sessions?: number | null
    symbol?: string
    state?: string
    ranking_score?: number | null
    base_score?: number | null
    evidence_adjustment?: number | null
    learning_adjustment?: number | null
    block_reason?: string
    why?: string
    research_only?: boolean
    not_a_trade?: boolean
    win_probability?: WinProbability | null
  }>
  learning_scorecard?: LearningScorecardSummary | null
  learning_impact?: {
    status?: string
    plain?: string
    benefit_status?: string
    benefit_plain?: string
    forward_improvement_brier?: number | null
    forward_improvement_lower_95?: number | null
    selection_is_currently_changed?: boolean
    current_decisions_influenced?: number
    rank_impact?: {
      moved_up?: number
      moved_down?: number
      score_changed_without_rank_move?: number
      max_abs_score_delta?: number | null
    }
    influenced_examples?: Array<{
      symbol?: string
      state?: string
      base_score?: number | null
      ranking_score?: number | null
      score_delta?: number | null
      rank_before_measured?: number | null
      rank_after_measured?: number | null
      rank_change?: number | null
      measured_effect?: string
      evidence_adjustment?: number | null
      learning_adjustment?: number | null
      why?: string
    }>
    challenger?: {
      status?: string
      model_version?: string
      trained_n?: number
      real_forward_n?: number
      historical_n?: number
      counterfactual_n?: number
      affects_selection?: boolean
      promotion_reason?: string
    }
    policies?: {
      total?: number
      production_effective?: number
      effects?: Record<string, number>
    }
    simulation?: Record<string, number>
    live_locked?: boolean
  }
  us_market?: {
    market?: string
    market_open?: boolean
    scan?: { status?: string; scope?: string; scanned_at?: string; count?: number; reason?: string; coverage?: { requested?: number; evaluated?: number; missing_history?: number; analysis_failed?: number; batch_failed?: number } }
    top_setups?: Array<{
      symbol?: string
      verdict?: string
      score?: number | null
      learned_rank_score?: number | null
      learning_adjustment?: number | null
      price?: number | null
      entry?: number | null
      stop?: number | null
      target?: number | null
    }>
    paper?: {
      armed?: boolean
      allocation?: number | null
      pool?: number | null
      available?: number | null
      open_trades?: Array<Record<string, unknown>>
      trades_today?: number
      preset?: string
      disarmed_reason?: string
      state_recovery_required?: boolean
      state_recovery_error?: string | null
      accounting_reconciliation_required?: boolean
      new_entries_paused?: boolean
      entries_paused_reason?: string | null
      report?: Record<string, unknown>
      rejection_funnel?: Record<string, unknown>
    }
    learning?: {
      available?: boolean
      decisions?: number
      settled?: number
      pending?: number
      selection_learning_active?: boolean
      model?: Record<string, unknown>
    }
    parity?: {
      state?: string
      autonomous_scan?: boolean
      paper_auto_execution?: boolean
      forward_outcome_settlement?: boolean
      forward_counterfactuals?: boolean
      forward_learning?: boolean
      learning_can_reorder_paper_only?: boolean
      historical_pit_replay?: boolean
      pit_universe_archive_started?: boolean
      pit_universe_archive_snapshots?: number
      pit_universe_archive_first?: string
      pit_universe_archive_latest?: string
      historical_pit_blocker?: string
      survivorship_biased_backtest_allowed?: boolean
      live_money_parity?: boolean
    }
    paper_only?: boolean
    live_locked?: boolean
    live_execution_available?: boolean
  }
  paper_bot?: {
    on?: boolean
    paused?: boolean
    positions_open?: number
    todays_entries?: number
    exits?: number
    risk_used?: number | null
    last_decision?: string
    why?: string
    why_technical?: string[]
    positions?: Array<{
      symbol?: string
      entry?: number
      status?: string
      stop?: number
      target?: number
      risk_used?: number
    }>
  }
  learning?: {
    simple?: string
    real_forward_n?: number
    execution_adjusted_coverage_pct?: number | null
    insufficient_evidence?: boolean
    forward_soak_status?: string
    live_locked?: boolean
    promotion_blockers?: unknown
  }
  system?: Record<string, {
    id?: string
    label?: string
    status?: string
    status_code?: string
    summary?: string
    detail?: string
    what?: string
    meaning?: string
    waiting_for?: string
    current?: string
    next?: string
    after_that?: string
    last_success_at?: string
    last_failure_at?: string
    last_failure_reason?: string
    progress?: { kind?: string; label?: string; current?: number | null; total?: number | null; status?: string } | null
    current_job?: string
    current_job_id?: string
    current_job_started_at?: string | number
    next_check_at?: string | number
    freshness?: string
    source?: string
    dependencies?: string[]
    needs_user?: boolean
    recovering?: boolean
    degraded?: boolean
    primary_action?: HomeAction | null
    secondary_actions?: HomeAction[]
    full_details_page?: string
    full_details_label?: string
    technical?: Record<string, unknown>
    live_locked?: boolean
    positions?: Array<{ symbol?: string; entry?: number; status?: string; stop?: number; target?: number; risk_used?: number }>
    on?: boolean
    paused?: boolean
    last_decision?: string
    why?: string
    real_forward_observations?: number
    settled_trades?: number
    execution_adjusted_coverage_pct?: number | null
    insufficient_evidence?: boolean
    forward_soak_status?: string
  }>
  check_system?: {
    read_only?: boolean
    source?: string
    lanes?: Array<{ id?: string; label?: string; status?: string; detail?: string }>
    action?: HomeAction | null
  }
  recent_activity?: Array<{ at?: string; text?: string }>
  yesterday?: {
    scan?: boolean
    paper_decisions?: boolean
    settlement?: boolean
    settlement_pending?: boolean
    learning?: boolean
    forward_evidence?: boolean
  }
  recovered?: string[]
  live_locked?: boolean | null
  live_lock_verified?: boolean
  live_lock_status?: string
  live_lock_reason?: string
  history_freshness?: {
    current?: boolean
    expected_latest_completed_session?: string
    available_session?: string
    stale_sessions?: number | null
    reason_code?: string
  }
  four_questions?: { what?: string; found?: string; meaning?: string; action?: string }
  verify?: { lanes?: Record<string, string>; soak_status?: string; generated_at?: string }
  simulate_action?: HomeAction | null
  runtime?: {
    lifecycle?: string
    reason?: string
    reasons?: string[]
    checked_at?: string
    components?: Array<{ name?: string; status?: string; detail?: string }>
  }
  broker?: {
    status?: string
    login_required?: boolean
    detail?: string
    live_locked?: boolean
    paper_only?: boolean
    paper_mode?: boolean
  }
  past_decisions?: {
    available?: boolean
    provenance?: string
    decisions_tested?: number
    would_take?: number
    rejected?: number
    correct_rejections?: number
    missed_winners?: number
    avoided_losers?: number
    good_waits?: number
    filters_helped?: string[]
    filters_hurt?: string[]
    simple?: string
    note?: string
  }
}

export type PlanOdds = {
  available: boolean
  reason?: string
  symbol: string
  as_of?: string
  horizon_sessions?: number
  reward_risk?: number
  p_target_first?: number
  p_stop_first?: number
  p_neither?: number
  breakeven_win_rate?: number
  no_edge_expected_r?: number
  daily_vol_pct?: number
  cone?: Array<{ sessions: number; p10_pct: number; p50_pct: number; p90_pct: number }>
  method?: string
}

export const fetchPlanOdds = (symbol: string, entry: number, stop: number, target: number): Promise<PlanOdds> =>
  request(
    `/api/plan-odds/${encodeURIComponent(symbol)}?entry=${entry}&stop=${stop}&target=${target}`,
    { headers: { Accept: 'application/json' } },
  )

/** `fresh` bypasses the server's short Home read cache; use it right after an operator action. */
export const fetchRadarHome = (fresh = false): Promise<RadarHome> =>
  request(fresh ? '/api/radar-home?fresh=true' : '/api/radar-home', { headers: { Accept: 'application/json' } })

export type RecommendationEvidencePanel = {
  sample_size?: number | null
  ev_pct?: number | null
  ev_lb_pct?: number | null
  p_win?: number | null
  confidence?: string | null
  score?: number | null
  rsi?: number | null
  volume_ratio?: number | null
  signals?: string[]
  price_tag?: string
  tech_source?: string
  fundamental_coverage?: number | null
  provenance?: string
}

/** product/card_truth.py — one canonical truth block per card. */
export type CardDecisionTruth = {
  classification: 'AVOID' | 'SHADOW' | 'VALIDATED' | 'EXPLORATION' | 'WATCH'
  classification_reason?: string
  actionable?: boolean
  setup_state?: 'ACTIVE' | 'INVALIDATED' | 'LEVELS_INVALID' | 'LEVELS_INCOMPLETE'
  strategy_status?: 'ACTIVE' | 'DEGRADED' | 'RETIRED' | 'UNKNOWN'
  strategy_detail?: string
  headline?: string
  levels?: {
    entry?: number | null
    stop?: number | null
    target?: number | null
    cmp?: number | null
    plan_reward_pct?: number | null
    plan_risk_pct?: number | null
    reward_risk?: number | null
    cmp_vs_entry_pct?: number | null
    cmp_to_target_pct?: number | null
  }
  advisory_stop?: { value: number; authoritative: false; note?: string } | null
}

export type RecommendationCard = {
  decision_truth?: CardDecisionTruth | null
  plan_reward_pct?: number | null
  cmp_vs_entry_pct?: number | null
  symbol: string
  company: string
  category_id: string
  category_label: string
  action_badge: string
  risk_tier: string
  risk_label: string
  setup_label: string
  sector: string
  score: number
  rsi?: number | null
  volume_ratio?: number | null
  price_tag?: string
  tech_source?: string
  reason?: string
  qualify_reason?: string
  evidence_tags?: string[]
  lifecycle: string
  upside_from_entry_pct?: number | null
  upside_to_target_pct?: number | null
  entry?: number | null
  target?: number | null
  cmp?: number | null
  source?: string
  stop?: number | null
  buy_zone_low?: number | null
  buy_zone_high?: number | null
  horizon?: string
  opportunity_label?: string
  expected_payoff?: string
  expected_payoff_detail?: string
  win_probability?: WinProbability | null
  stop_plan?: StopPlan | null
  evidence?: string
  setup_quality?: number | null
  setup_quality_label?: string
  strategy_health?: string
  strategy_health_detail?: string
  market_support?: string
  market_support_detail?: string
  why_now?: string[]
  key_points?: string[]
  what_changes_mind?: string[]
  next_step?: string
  holding_limit_sessions?: number | null
  win_inputs?: { ev_stale?: boolean }
  evidence_panel?: RecommendationEvidencePanel
  case?: RecommendationCase
  methods?: RecoMethod[]
  method_confirms?: number
  method_fails?: number
  quality_score?: number | null
  method_line?: string
  experts?: RecoExpert[]
  families?: RecoFamily[]
  family_confirms?: number
  primary_thesis?: string
  reco_tier?: string
  reco_tier_label?: string
  entry_state?: string
  stock_quality?: string
  timing?: string
  conflicts?: string[]
  blockers?: string[]
  freshness?: string
  evidence_coverage?: number | null
  deep_confirm?: boolean
  fundamental_confirmation?: string | null
  research_decision_coverage?: number | null
  research_quality_label?: string | null
  production_strategy?: {
    strategy_id?: string
    strategy_version?: number
    rules_hash?: string
    label?: string
    active?: boolean
  }
  backtest_parity?: string
  backtest_parity_detail?: string
  fundamental_disagreement?: string
  sector_leadership_score?: number | null
  sector_leadership_label?: string
  sector_breadth?: string
  sector_momentum?: string
  methods_supporting?: string[]
  methods_disagreeing?: string[]
  champion?: string
  challengers?: Array<{ strategy_id?: string; label?: string; role?: string }>
  evidence_scorecard?: {
    score?: number | null
    coverage_pct?: number | null
    quality?: string
    components?: Array<{
      id: string
      label: string
      score?: number | null
      coverage_pct?: number | null
      max_points?: number
      methods?: RecoMethod[]
    }>
    disclaimer?: string
  }
}

export type RecoMethod = {
  id: string
  label: string
  status: 'pass' | 'fail' | 'unknown' | string
  detail?: string
  points?: number | null
  strategy_id?: string
  strategy_version?: number
  rules_hash?: string
  backtest_parity?: string
}

export type RecoExpert = {
  id: string
  label: string
  family?: string
  family_label?: string
  status: string
  eligible?: boolean
  score?: number | null
  rank?: number | null
  thesis?: string
  horizon?: string
  evidence?: string[]
}

export type RecoFamily = {
  id: string
  label: string
  status: string
  strength?: string
  experts?: string[]
  evidence?: string[]
}

export type RecommendationCase = {
  schema_version?: number
  case_id?: string
  symbol?: string
  setup?: string
  idea?: string
  why_now?: string[]
  invalidation?: string[]
  n_similar?: number
  proven?: boolean
  verdict?: string
  memory_line?: string
  win_rate?: number | null
  expectancy_r?: number | null
  places_orders?: boolean
  stance?: string
  setup_quality?: { score?: number | null; label?: string; not_probability?: boolean }
  similar?: {
    found?: boolean
    n_similar?: number
    win_rate?: number | null
    avg_r?: number | null
    avg_mae?: number | null
    avg_mfe?: number | null
    median_hold?: number | null
    environment?: string[]
    line?: string
  }
  edge?: { setup?: string; profile?: string; line?: string }
}

export type RecommendationDesk = {
  market_support: string
  market_support_detail: string
  strategy_health: string
  strategy_health_detail: string
  live_n?: number
}

export type RecommendationCategory = {
  id: string
  label: string
  blurb: string
  icon: string
  count: number
  cards: RecommendationCard[]
  empty_detail: string
}

export type RecommendationsWorkspace = {
  schema_version: number
  generated_at: string
  scan_scanned_at: string
  long_term_scanned_at: string
  records_status: string
  same_ist_day: boolean
  buy_admission?: { code: string; headline: string; detail: string; action: string }
  cmp_note: string
  scan_meta?: {
    market_scanned_at?: string
    market_row_count?: number
    long_term_scanned_at?: string
    long_term_row_count?: number
    assigned_count?: number
    high_conviction_count?: number
    good_setup_count?: number
  }
  methods_note?: string
  ensemble?: {
    high_conviction_count: number
    good_setup_count: number
    watch_count?: number
    avoid_count?: number
    empty_high_conviction: boolean
    empty_line: string
    empty_detail?: string
  }
  desk?: RecommendationDesk
  categories: RecommendationCategory[]
  lifecycle: {
    active: RecommendationCard[]
    closed: RecommendationCard[]
    active_count: number
    closed_count: number
  }
  disclaimer: string
  error?: string
  rebuild_error?: string
  /** Server-side currency verdict for this exact response (see recommendationAuthority). */
  display_authority?: DisplayAuthority
}

export const fetchRecommendationsWorkspace = (): Promise<RecommendationsWorkspace> =>
  request('/api/recommendations-workspace', { headers: { Accept: 'application/json' } })

export type MarketMover = {
  symbol: string
  price?: number
  chg_pct?: number
}

export type MarketReportItem = {
  id: string
  title: string
  kind: string
  date: string
  created_at: string
  is_new: boolean
  badge?: string
  summary: string
  takeaways?: string[]
  breakouts_today?: string[]
  gainers?: MarketMover[]
  losers?: MarketMover[]
  snapshot?: {
    indices?: Array<{ name: string; price?: number; chg_pct?: number; as_of?: string | null; stale?: boolean | null; source?: string }>
    commentary?: string
  }
  as_of_ist?: string
  path?: string
}

export type DeskNoteBullet = {
  id: string
  label: string
  available: boolean
  headline: string
  summary: string
  source: string
  url: string
  official: boolean
  published_at: string
  symbols: string[]
  empty_detail: string
}

export type DeskNoteExplainer = {
  id: string
  title: string
  teach_point: string
  why_it_matters: string
  attached_to?: string
}

export type DeskNoteCompany = {
  symbol: string
  name: string
  lens: string
  watch: string[]
  risks: string[]
  available: boolean
  source_headline: string
  source_summary: string
  source: string
  url: string
  scan_status: string
  scan_reason: string
  empty_detail: string
  is_recommendation: boolean
}

export type DeskNote = {
  schema_version?: number
  generated_at?: string
  title?: string
  blurb?: string
  wrap?: DeskNoteBullet[]
  daily_wrap?: Array<{
    id?: string
    text: string
    source?: string
    official?: boolean
    url?: string
    symbols?: string[]
  }>
  wrap_sourced?: number
  wrap_empty?: number
  explainers?: DeskNoteExplainer[]
  desks?: DeskNoteCompany[]
  theme?: { id: string; title: string; body: string }
  memory?: {
    title?: string
    blurb?: string
    setups?: Array<{ setup: string; n_similar: number; proven: boolean; memory_line: string }>
    open_count?: number
    settled_count?: number
    places_orders?: boolean
  }
  decision_memory?: {
    title?: string
    blurb?: string
    shadow?: { proven?: boolean; line?: string; taken?: { n?: number }; rejected?: { n?: number }; gates?: Array<{ gate: string; line: string; verdict?: string }> }
    trust?: { n?: number; line?: string; status?: string; predicted_pct?: number | null; actual_pct?: number | null; calibration_error_pct?: number | null }
    places_orders?: boolean
  }
  disclaimer?: string
  places_orders?: boolean
  error?: string
}

export type ScanHighlights = {
  scanned_at?: string
  row_count?: number
  same_ist_day?: boolean
  ready_to_trade?: number
  breakout_symbols?: string[]
  pre_breakout_symbols?: string[]
  session_gainers?: MarketMover[]
  session_losers?: MarketMover[]
  empty_detail?: string
}

export type MarketReportsWorkspace = {
  schema_version: number
  generated_at: string
  as_of_ist?: string
  title: string
  blurb: string
  reports: MarketReportItem[]
  today_pulse: Record<string, unknown>
  desk_note?: DeskNote
  scan_highlights?: ScanHighlights
  news_meta?: { article_count?: number; available?: boolean }
  market?: {
    health?: string
    breadth?: string
    trade_stance?: string
    summary?: string
    leaders?: string[]
    laggards?: string[]
  }
  missing_lanes?: string[]
  needs_refresh?: boolean
  stale?: boolean
  empty_detail?: string
  error: string
  disclaimer: string
}

export const fetchMarketReportsWorkspace = (): Promise<MarketReportsWorkspace> =>
  request('/api/market-reports-workspace', { headers: { Accept: 'application/json' } })

export type EducationLens = 'MACRO' | 'MICRO' | 'POLICY' | 'DERIVATIVES' | 'CONCEPT'

export type EducationCard = {
  id: string
  lens: EducationLens | string
  kind: string
  title: string
  teach_point: string
  why_it_matters: string
  summary?: string
  level: string
  impact_score: number
  direction: string
  category?: string
  event_type?: string
  source: string
  source_tier?: number
  official: boolean
  url: string
  published_at: string
  fetched_at?: string
  symbols: string[]
  fno_symbols: string[]
  sectors?: string[]
  tags?: string[]
  corroboration_count: number
  places_orders?: boolean
  is_signal?: boolean
}

export type EducationFeed = {
  schema_version: number
  generated_at: string
  available: boolean
  honesty: string
  places_orders: boolean
  summary: {
    news_lessons: number
    macro_themes: number
    concepts: number
    by_lens: Record<string, number>
    articles_considered: number
  }
  lenses: EducationLens[]
  cards: EducationCard[]
  empty_hint?: string | null
}

export const fetchEducation = (minImpact = 40, limit = 40): Promise<EducationFeed> =>
  request(`/api/education?min_impact=${encodeURIComponent(String(minImpact))}&limit=${encodeURIComponent(String(limit))}`,
    { headers: { Accept: 'application/json' } },)

export type CompareMetric = {
  label: string
  value: unknown
  unit: string
  source: string
  available: boolean
}

export type CompareRow = {
  symbol: string
  company: string
  sector: string
  available: boolean
  error?: string
  confidence_pct?: number
  sections: Record<string, CompareMetric[]>
}

export type CompareWorkspace = {
  schema_version: number
  generated_at: string
  symbols: string[]
  rows: CompareRow[]
  section_labels: Record<string, string>
  disclaimer: string
}

export const fetchCompareWorkspace = (symbols: string[]): Promise<CompareWorkspace> =>
  request(`/api/compare?symbols=${encodeURIComponent(symbols.join(','))}`, {
    headers: { Accept: 'application/json' },
  })

export type WatchlistItem = {
  id: number
  symbol: string
  added_date: string
  notes?: string
  buy_zone_low?: number | null
  buy_zone_high?: number | null
  target_price?: number | null
  stop_price?: number | null
  added_price?: number | null
  snapshot?: ScannerWorkspaceRow & Record<string, unknown>
}

export type WatchlistPayload = {
  generated_at: string
  items: WatchlistItem[]
  count: number
}

export const fetchWatchlist = (): Promise<WatchlistPayload> =>
  request('/api/watchlist', { headers: { Accept: 'application/json' } })

export const addWatchlistItem = (body: {
  symbol: string
  notes?: string
  buy_zone_low?: number
  buy_zone_high?: number
  target_price?: number
  stop_price?: number
}): Promise<{ accepted: boolean; item: WatchlistItem }> =>
  request('/api/watchlist', {
    method: 'POST',
    headers: { Accept: 'application/json', 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })

export const removeWatchlistItem = (rowId: number): Promise<{ accepted: boolean }> =>
  request(`/api/watchlist/${rowId}`, { method: 'DELETE', headers: { Accept: 'application/json' } })

export type SymbolRatioRow = {
  key: string
  label: string
  value: number | null
  formula?: string
  period?: string
  scope?: string
  missing_reason?: string
  quality_status?: string
}

export const fetchSymbolRatios = (symbol: string): Promise<{ symbol: string; ratios: SymbolRatioRow[] }> =>
  request(`/api/data/ratios/${encodeURIComponent(symbol)}`, { headers: { Accept: 'application/json' } })

export type StrategyCatalog = {
  schema_version: number
  role: string
  ensemble: {
    strategy_id: string
    strategy_version: number
    rules_hash: string
    active: boolean
    label: string
    backtest_parity: string
    backtest_parity_detail: string
    universe?: string
    intended_holding_period?: string
  }
  methods: Array<{
    strategy_id: string
    strategy_version: number
    rules_hash: string
    label: string
    active: boolean
    backtest_parity: string
    backtest_parity_detail: string
  }>
  related_signal_calibration?: {
    available: boolean
    parity: string
    label: string
    detail: string
    as_of?: string
  }
  research_only?: Array<{
    strategy_id: string
    strategy_version: number
    label: string
    role: string
    backtest_parity: string
    backtest_parity_detail: string
  }>
  note?: string
}

export const fetchStrategyCatalog = (): Promise<StrategyCatalog> =>
  request('/api/strategy-catalog', { headers: { Accept: 'application/json' } })

export type ResearchStatus = {
  schema_version: number
  generated_at: string
  headlines: string[]
  learning_status: string
  disclaimer: string
  production: StrategyCatalog
  research_only: StrategyCatalog['research_only']
  paper: {
    available: boolean
    as_of: string
    closed_trades: number
    taken: Array<{ symbol?: string; strategy_id?: string }>
    skipped: Array<{ symbol?: string; reason?: string }>
    candidate_tests: Array<{ symbol?: string; outcome?: string; r_multiple?: number }>
    summary: string
    live_locked: boolean
  }
  decision_journal: {
    counts?: { surfaced_history?: number; latest_scan_decisions?: number }
    performance?: {
      sample_size?: number
      hit_rate_pct?: number | null
      expectancy_pct?: number | null
      sufficient_sample?: boolean
      sample_note?: string
      scope?: string
      benchmark_comparison?: {
        benchmark: string
        n: number
        sufficient_sample: boolean
        mean_signal_pct: number
        mean_benchmark_pct: number
        mean_excess_pct: number
        median_excess_pct: number
        beat_benchmark_pct: number
      } | null
      benchmark_note?: string
    }
    entries?: Array<{
      kind?: string
      symbol?: string
      decision?: string
      reason?: string
      recorded_at?: string
    }>
    note?: string
    scan_summary?: Record<string, number | string>
  }
}

export const fetchResearchStatus = (): Promise<ResearchStatus> =>
  request('/api/research-status', { headers: { Accept: 'application/json' } })

export type ResearchDirectorStatus = {
  schema_version: number
  generated_at: string
  research_phase: string
  current_activity: string
  policy_state: string
  current_question: string
  state_truth?: {
    mismatch?: boolean
    policy_state?: string
    activity?: string
    recommended_transient_state?: string
    reason?: string
  }
  evidence_request: {
    request_id: string
    status: string
    gap_kind: string
    evidence_origin: string
    allowed_lanes: string[]
    current_samples: number
    target_samples: number
    sample_deficit: number
    missing_metrics: string[]
    acquisition_tasks: string[]
    stop_conditions: string[]
  }
  evidence_progress?: Record<string, unknown>
  next_evidence_batch: {
    batch_id: string
    phase: string
    sessions: string[]
    selection_policy: string
    selection_objective: string
    outcome_blind_selection?: boolean | null
    coverage_before?: Record<string, number>
    coverage_after?: Record<string, number>
  }
  next_action: string
  learning_delta: {
    measurable_change_today: boolean
    latest_evidence_event_at?: string
    latest_event_is_today?: boolean
    last_batch_evidence_added: number
    sample_count: number
    target_samples: number
    sample_deficit: number
    resolved_metrics: string[]
    unresolved_metrics: string[]
    stagnant_batches: number
    knowledge_validated_1d: number
    knowledge_retired_1d: number
    note?: string
  }
  calibration: {
    snapshot_id: string
    identities?: Record<string, unknown>
    immutable?: boolean
  }
  signals: {
    registry_version?: string
    scanner_catalog?: number
    replay_eligible?: number
    backtest_calibrated?: number
    forward_calibrated?: number
    effective_calibrated?: number
    scanner_without_forward_calibration?: Array<{
      signal_id?: string
      forward_samples?: number
      reason?: string
    }>
    count_difference_explained?: boolean
  }
  challengers: {
    learned?: {
      model_version?: string
      status?: string
      trained_n?: number
      real_forward_n?: number
      promotion_dossier?: Record<string, unknown>
    }
    rule?: {
      under_evaluation?: number
      rows?: Array<Record<string, unknown>>
    }
  }
  research_health?: {
    outcome_discovery?: {
      name: string
      status: string
      rationale?: string
      pending: number
      completed: number
      elapsed_seconds?: number
      next?: string
      metrics?: {
        expected_net_return?: number | null
        excess_inference?: { mean?: number | null; ci95?: [number, number] | null; reason?: string }
      }
    } | null
    knowledge_growth?: Record<string, unknown>
    edge_health?: Record<string, unknown>
    gate_scorecard?: Array<Record<string, unknown>>
    data_health?: Record<string, unknown>
    research_debt?: Record<string, unknown>
  }
  forward_evidence?: {
    status?: string
    real_forward_observations?: number
    settled_trades?: number
    rejected_candidates_settled?: number
    missed_winners?: number
    avoided_losers?: number
  }
  resource_governor?: Record<string, unknown>
  blockers: string[]
  live_locked?: boolean | null
  live_lock_verified?: boolean
  live_execution_authorized?: boolean
  truth_note?: string
}

export const fetchResearchDirector = (): Promise<ResearchDirectorStatus> =>
  request('/api/research-director', { headers: { Accept: 'application/json' } })


export type HealthLane = {
  key: string
  label: string
  status: string
  as_of?: string
  detail?: string
}

export type WhyNoTrade = {
  available: boolean
  headline: string
  decision: string
  reasons: string[]
  rejections?: Array<{ symbol?: string; reason_code?: string; detail?: string }>
  taken?: Array<{ symbol?: string }>
  as_of?: string
}

export type SystemHealthContract = {
  schema_version: number
  generated_at: string
  collapsed_status: null
  note: string
  counts: Record<string, number>
  lanes: HealthLane[]
  why_no_trade?: WhyNoTrade
}

export const fetchSystemHealthContract = (): Promise<SystemHealthContract> =>
  request('/api/system-health-contract', { headers: { Accept: 'application/json' } })

export type SourcePermission = {
  source_id: string
  status: string
  hosts: string[]
  automation_allowed: boolean
  owner_override: boolean
  retention: string
  use: string
  evidence: string
}

export type SourcePermissionsStatus = {
  schema_version: number
  guard: { installed: boolean; curl_cffi_guarded?: boolean; blocked_requests: Record<string, number>; owner_overrides: string[] }
  sources: SourcePermission[]
}

export type ResearchLabStudy = {
  id: string
  title: string
  prereg: string
  status?: string
  run_utc?: string
  [key: string]: unknown
}

export type ResearchLab = {
  schema_version: number
  studies: ResearchLabStudy[]
  shadow: {
    evidence_class: string
    n_settled: number
    mean_net: number | null
    hit_rate: number | null
    claim: string
    registered: { window_id: string; entry_date: string; exit_date: string }[]
    settled: { window_id: string; net: number; prediction_correct: boolean }[]
  }
}

export const fetchResearchLab = (): Promise<ResearchLab> =>
  request('/api/research-lab', { headers: { Accept: 'application/json' } })

export type DeskProbability = { available?: boolean; text?: string; quality?: string; p_win?: number; effective_n?: number | null; calibrated?: boolean }
export type DeskStat = { n?: number; mean?: number | null; se?: number | null; lower?: number | null; upper?: number | null }
export type DeskMeasure = { text?: string; value?: number | null }
export type DeskScoreSection = {
  available?: boolean; evidence?: string; text?: string; sessions_settled?: number; sessions?: number; seeds?: number; scenarios?: number
  window?: string[]
} & Partial<Record<DeskMeasureKey, DeskMeasure>>
export type DeskMeasureKey = 'prediction_accuracy' | 'calibration' | 'top_five_uplift' | 'net_expectancy' | 'adaptation_delay'
  | 'false_discoveries' | 'drawdown' | 'learning_contribution' | 'data_quality'
export type DeskAdaptive = {
  available?: boolean; session?: string; state?: string; influence?: number; champion?: string; champion_text?: string; text?: string
  cohorts_learned?: number; authority?: string
  warm_start?: { window?: string[]; sessions?: number; evidence_class?: string; cohorts_learned?: number } | null
  today?: { available?: boolean; session?: string; candidates?: number; lane?: string[]; benchmark?: string[]; regime?: string }
  changed?: {
    against_benchmark?: { added: string[]; dropped: string[] }
    against_previous_session?: { previous: string; new: string[]; gone: string[] }
  }
  learned?: { session: string; action: string; why: string }[]
  stopped_working?: { strategy: string; state: string; since?: string; days?: number; mean_r?: number | null }[]
  strategy_events?: { session?: string; strategy?: string; action?: string; why?: string }[]
  strategy_counts?: Record<string, number>
  forward?: {
    evidence?: string; sessions_settled?: number; text?: string
    r_per_slot?: Record<string, DeskStat>; adaptive_minus_benchmark?: DeskStat; lane_minus_equal_weight?: DeskStat
  }
  lead?: { registered?: boolean; id?: string; name?: string; lane?: string; sessions_settled?: number; verdict?: string; text?: string; evidence?: string }
  fill_model?: { text?: string; evidence_class?: string }
}
export type DeskDataset = {
  dataset: string; what: string; state: string; coverage: string; needed_by: string[]; lawful_source: string
  expected_value: string; worth_acquiring: string; why?: string; releases_research?: boolean; blocked_on?: string
}
export type DeskIdea = {
  id: string; family: string; mechanism: string; status: string; waiting_for: string[]; score: number; score_if_released?: number
  expected_value_rupees?: number; cost_hours?: number; credits?: number; p_survives: number; runs?: string; why?: string
}
export type DailyDeskCard = {
  fill_probability?: { available?: boolean; text?: string; quality?: string; note?: string; p_fill?: number }
  symbol: string; company?: string; rank: number; lane: string; decision_state: string; state_reason?: string
  horizon: string; holding_period?: string; entry?: number | null; stop?: number | null; target?: number | null
  quantity?: number | null; capital?: number | null; rupee_risk?: number | null
  probability?: DeskProbability; expectancy?: { available?: boolean; text?: string }
  rationale?: string; invalidation?: string; label?: string
  exploration_rank?: { eligible?: boolean; score?: number; components?: { name: string; value: string; points: number; max: number }[] }
}
export type DailyDeskFnoRow = {
  symbol: string; contract?: string | null; asset?: string; decision_state: string; state_reason?: string
  bid?: number | null; ask?: number | null; lot_size?: number | null; expiry?: string | null; horizon?: string | null
  probability?: DeskProbability; lane?: string
}
export type DailyDeskHolding = {
  holding_sessions: number; settled_sessions: number; verdict: string; text?: string
  mean_net_pct?: Partial<Record<'TOP5' | 'MARKET' | 'MOMENTUM5' | 'RANDOM5' | 'SETUPS', number>>
}
export type DailyDesk = {
  schema: string; session: string; day_state: string; live_trading: string; capital: number; scan_available: boolean
  top_five: {
    mode: string; text: string; ranking_rule?: string; ranking?: string; shadow_only?: number; lane_suspended?: boolean
    cards: DailyDeskCard[]; rejected: { symbol: string; decision_state: string; reason: string; lane?: string }[]
  }
  adaptive?: DeskAdaptive
  book_risk?: {
    available?: boolean
    equity?: {
      available?: boolean; positions?: number; text?: string
      sectors?: { sector: string; names: number; capital_pct: number; risk_pct: number; headroom: string }[]
    }
    options?: {
      available?: boolean; text?: string; warnings?: string[]
      positions?: {
        symbol?: string; underlying?: string; quantity?: number; days_to_expiry?: number | null; inputs?: string; available?: boolean; text?: string
        delta?: number; gamma?: number; theta_rupees_per_day?: number; vega_rupees_per_vol_point?: number; delta_rupees_per_1pct?: number
        underlying_notional?: number
      }[]
      book?: {
        delta_rupees_per_1pct?: number; gamma_rupees_per_1pct?: number; theta_rupees_per_day?: number; vega_rupees_per_vol_point?: number
        underlying_notional?: number; underlying_notional_pct?: number
      }
    }
  }
  intelligence_scorecard?: {
    available?: boolean; rule?: string; forward?: DeskScoreSection; replay?: DeskScoreSection; synthetic?: DeskScoreSection
    history_days?: number; history?: Record<string, unknown>[]
  }
  data_sufficiency?: {
    available?: boolean; matrix?: DeskDataset[]; counts?: Record<string, number>; acquisition_order?: string[]; rule?: string; recorded_utc?: string
  }
  research_allocator?: {
    available?: boolean; ideas?: DeskIdea[]; rule?: string; experiments_remembered?: number
    datasets?: { dataset: string; releases: string[]; value_per_credit?: number | null; credits?: number; obtainable?: boolean; blocked_on?: string; lawful_source?: string }[]
    families?: Record<string, { leads: number; failed: number; trials: number; p_survives: number }>
  }
  horizons: Record<string, { label: string; note?: string; cards: (DailyDeskCard | DailyDeskFnoRow)[] }>
  lanes: Record<string, { text?: string; strategies?: string[]; cap_per_day?: number; used_today?: number; remaining?: number }>
  fno: {
    text: string; session_ready: boolean; index: DailyDeskFnoRow[]; stock_count?: number
    futures_limits?: { margin_per_underlying_pct: number; notional_per_underlying_pct: number; gross_fno_notional_pct: number; margin_source: string }
  }
  lane_performance: { lane: string; evidence: string; settled?: number; text?: string }[]
  scorecard: { available?: boolean; text?: string; definition?: string; frozen_sessions?: number; holdings?: DailyDeskHolding[] }
  strategies: { id: string; name: string; lane: string; proof: string; software: string; note: string }[]
  learning_on_off: { status: string; text: string; evidence: string; forward?: { evidence?: string; sessions?: number; text?: string } }
  overnight_research?: { available?: boolean; text?: string; events?: Record<string, unknown>[] }
  intelligence_brief?: {
    available?: boolean; text?: string; schema?: string; answered?: number; rule?: string
    questions?: { id: string; question: string; answer: string; evidence: string; available: boolean }[]
  }
  context_factors?: {
    available?: boolean; text?: string; evidence_class?: string; note?: string
    factors?: { factor: string; months: number; ic_alone: number; t_alone: number; ic_incremental: number; t_incremental: number; status: string }[]
    unmeasured?: { factor: string; status: string; note: string }[]
  }
  labels: { probability?: string; simulation?: string }
}

export const fetchDailyDesk = (): Promise<DailyDesk> =>
  request('/api/daily-desk', { headers: { Accept: 'application/json' } })

export const fetchSourcePermissions = (): Promise<SourcePermissionsStatus> =>
  request('/api/source-permissions', { headers: { Accept: 'application/json' } })

export type LearningPolicy = {
  policy_id: string
  version?: number
  dimension?: string
  bucket?: string
  sample_size?: number
  expectancy_difference_R?: number
  production_status?: string
  confidence?: string
  evidence_source?: string
}

export type AutonomousLearningDashboard = {
  available?: boolean
  enabled?: boolean
  mode?: 'AUTO' | 'FORWARD_PAPER' | 'HISTORICAL_REPLAY' | 'PAUSED' | string
  activity?: string
  current_activity?: string
  evidence_lane?: string
  market_closed?: boolean
  counts?: Record<string, number>
  champion?: Record<string, unknown>
  challenger?: Record<string, unknown>
  promotion_eligible?: boolean
  promotion_blocked_reason?: string
  last_learning_cycle?: string
  next_learning_action?: string
  latest_persisted_evidence?: Record<string, unknown>
  missing?: string[]
  note?: string
  error?: string
  live_locked?: boolean | null
  live_lock_verified?: boolean
}

export type LearningDashboard = {
  schema_version: number
  live_locked: boolean
  note: string
  policies: LearningPolicy[]
  active: LearningPolicy[]
  observing: LearningPolicy[]
  rejected_hypotheses: LearningPolicy[]
  counterfactuals: { frozen: number; classified: number; counts: Record<string, number> }
  recent_learning: {
    taken_fills: number
    latest_as_of: string
    latest_taken: number
    latest_rejected: number
    latest_waits?: number
    not_surfaced?: number
    correct_rejects: number
    missed_winners: number
    avoided_losers: number
    good_waits: number
  }
  explanations?: {
    taken?: Array<{ symbol?: string; title?: string; plus?: string[]; minus?: string[]; action?: string; reason_code?: string }>
    rejected?: Array<{ symbol?: string; title?: string; plus?: string[]; minus?: string[]; action?: string; reason_code?: string }>
    waits?: Array<{ symbol?: string; reason_code?: string; action?: string }>
  }
  live_readiness?: { live_enabled: boolean; live_locked: boolean; contract_ready?: boolean; unmet?: string[] }
  forward_soak?: ForwardSoakScoreboard | null
  autonomous_learning?: AutonomousLearningDashboard | null
}

export type ForwardSoakScoreboard = {
  schema_version: number
  FORWARD_SOAK_STATUS: 'NOT_STARTED' | 'COLLECTING' | 'HEALTHY' | 'DEGRADED' | 'BLOCKED' | string
  soak_detail?: string
  live_locked: boolean
  provenance_filter?: string
  real_forward_observations: number
  paper_trades_taken: number
  settled_trades: number
  rejected_candidates_settled: number
  missed_winners: number
  avoided_losers: number
  good_waits: number
  correct_rejections?: number
  gross_expectancy: number | null
  execution_adjusted_expectancy: number | null
  execution_adjusted_coverage_pct: number | null
  current_drawdown: number | null
  win_rate: number | null
  average_win: number | null
  average_loss: number | null
  setup_level_evidence?: Record<string, { n: number; expectancy: number | null; evidence: string }>
  regime_level_evidence?: Record<string, { n: number; expectancy: number | null; evidence: string }>
  sector_level_evidence?: Record<string, { n: number; expectancy: number | null; evidence: string }>
  active_policies: number
  eligible_policies: number
  challengers_under_evaluation: number
  promotion_blockers?: {
    components?: Array<{
      component: string
      current_status?: string
      decision?: string
      blockers?: string[]
    }>
    shadow?: string[]
    eligible?: string[]
  }
  insufficient_evidence: boolean
  evidence_label: string
  note?: string
}

export const fetchLearningDashboard = (): Promise<LearningDashboard> =>
  request('/api/learning-dashboard', { headers: { Accept: 'application/json' } })

export const fetchAutonomousLearning = (): Promise<AutonomousLearningDashboard> =>
  request('/api/autonomous-learning', { headers: { Accept: 'application/json' } })

export const setAutonomousLearning = (enabled?: boolean, mode?: string): Promise<AutonomousLearningDashboard> => {
  const params = new URLSearchParams()
  if (enabled !== undefined) params.set('enabled', enabled ? 'true' : 'false')
  if (mode) params.set('mode', mode)
  const query = params.toString()
  return request('/api/autonomous-learning' + (query ? '?' + query : ''), {
    method: 'POST',
    headers: { Accept: 'application/json' },
  })
}

export const runHistoricalReplayNow = (): Promise<Record<string, unknown>> =>
  request('/api/autonomous-learning/replay', { method: 'POST', headers: { Accept: 'application/json' } })

export const fetchForwardSoak = (): Promise<ForwardSoakScoreboard> =>
  request('/api/forward-soak', { headers: { Accept: 'application/json' } })

export const verifyForwardSoakNow = (): Promise<ForwardSoakScoreboard> =>
  request('/api/forward-soak', { method: 'POST', headers: { Accept: 'application/json' } })

export type HistoricalDecisionRow = {
  symbol?: string
  as_of?: string
  decision_id?: string
  decision?: string
  reason_code?: string
  reasons?: string[]
  classification?: string
  outcome_status?: string
  forward_return_pct?: number | null
  entry?: number | null
  stop?: number | null
  target?: number | null
  setup?: string
  tier?: string
  regime?: string
  data_cutoff?: string
  decision_timestamp?: string
  mfe_pct?: number | null
  mae_pct?: number | null
  rejection_reasons?: string[]
  pit?: { as_of?: string; max_bar_date?: string; future_evidence_used?: boolean; degraded?: string[] }
  engine?: string
}

export type DecisionSimulatorReport = {
  available?: boolean
  accepted?: boolean
  provenance?: string
  cache_hit?: boolean
  live_locked?: boolean
  not_promotion_evidence?: boolean
  status?: string
  run_id?: string
  engine?: string
  phase?: string
  message?: string
  period_start?: string
  period_end?: string
  trading_sessions?: number
  sessions_done?: number
  sessions_total?: number
  universe_observations?: number
  stocks_evaluated?: number
  decision_candidates?: number
  decisions_tested?: number
  would_take?: number
  rejected?: number
  waited?: number
  BUY?: number
  WAIT?: number
  AVOID?: number
  REJECT?: number
  outcomes_matured?: number
  open_unresolved?: number
  correct_rejections?: number
  missed_winners?: number
  avoided_losers?: number
  good_waits?: number
  filters_helped?: string[]
  filters_hurt?: string[]
  simple?: string
  note?: string
  session_summaries?: Array<{
    as_of?: string
    universe?: number
    evaluated?: number
    decisions?: number
    buy?: number
    wait?: number
    avoid?: number
    reject?: number
  }>
  decisions?: HistoricalDecisionRow[]
  rows?: HistoricalDecisionRow[]
}

export type PastDecisionSimulation = {
  schema_version?: number
  kind?: 'PAST_DECISION_SIMULATION' | string
  status?: string
  available?: boolean
  provenance?: string
  live_locked?: boolean
  symbol?: string
  as_of?: string
  decision_id?: string
  historical_timestamp?: string
  fingerprint?: string
  error?: string | null
  warnings?: string[]
  pit_status?: string
  counterfactual_trustworthy?: boolean
  matches?: Array<{
    decision_id?: string
    symbol?: string
    as_of?: string
    decision?: string
    reason_code?: string
    decision_time?: string
  }>
  original?: {
    action?: string
    reason_code?: string
    reason?: string
    tier?: string
    entry?: number | string | null
    entry_source?: string
    stop?: number | string | null
    target?: number | string | null
    source?: string
  }
  simulated?: {
    action?: string
    entry?: number | string | null
    entry_source?: string
    role?: string
    defaulted?: boolean
    trustworthy?: boolean
  }
  evidence_at_t?: {
    label?: string
    max_bar_date?: string
    close?: number | string | null
    future_bars_used_for_decision?: boolean
    pit_status?: string
    financials?: { available?: boolean; status?: string; note?: string }
    research?: { available?: boolean; status?: string; note?: string }
    sector?: { status?: string; usable_as_family_confirm?: boolean; note?: string }
    news?: Array<{ headline?: string; available_from?: string; event_class?: string }>
    news_status?: string
    reconstructed_engine_decision?: { status?: string; decision?: string; reason?: string }
  }
  subsequent_outcome?: {
    label?: string
    actual?: Record<string, unknown>
    simulated?: Record<string, unknown>
    horizon_sessions?: number
  }
  comparison?: {
    actual_action?: string
    simulated_action?: string
    actual_return_pct?: number | string | null
    simulated_return_pct?: number | string | null
    return_delta_pct?: number | string | null
    note?: string
  }
}

export const fetchDecisionSimulator = (): Promise<DecisionSimulatorReport> =>
  request('/api/decision-simulator', { headers: { Accept: 'application/json' } })

export const simulatePastDecisions = (): Promise<DecisionSimulatorReport> =>
  request('/api/decision-simulator', { method: 'POST', headers: { Accept: 'application/json' } })

export function pastDecisionSimulationUrl(input: {
  symbol?: string
  as_of?: string
  alternative?: string
  decision_id?: string
}): string {
  const params = new URLSearchParams()
  if (input.symbol) params.set('symbol', input.symbol)
  if (input.as_of) params.set('as_of', input.as_of)
  if (input.alternative) params.set('alternative', input.alternative)
  if (input.decision_id) params.set('decision_id', input.decision_id)
  const query = params.toString()
  return query ? `/api/decision-simulator?${query}` : '/api/decision-simulator'
}

export const simulatePastDecision = (input: {
  symbol: string
  as_of?: string
  alternative?: string
  decision_id?: string
}): Promise<PastDecisionSimulation> =>
  request(pastDecisionSimulationUrl(input), { method: 'POST', headers: { Accept: 'application/json' } })

export const fetchPastDecisionSimulation = (input: {
  symbol: string
  as_of?: string
  alternative?: string
  decision_id?: string
}): Promise<PastDecisionSimulation> =>
  request(pastDecisionSimulationUrl(input), { headers: { Accept: 'application/json' } })

export type ScanAuditPayload = {
  generated_at?: string
  summary: Record<string, number | string>
  total?: number
  rows?: Array<{
    symbol: string
    status?: string
    reason?: string
    error?: string
  }>
  symbol?: string
  found?: boolean
  result?: {
    symbol: string
    status?: string
    reason?: string
    error?: string
  } | null
}

export const fetchScanAudit = (symbol = '', limit = 80): Promise<ScanAuditPayload> => {
  const params = new URLSearchParams()
  if (symbol) params.set('symbol', symbol)
  params.set('limit', String(limit))
  return request(`/api/scan-audit?${params.toString()}`, { headers: { Accept: 'application/json' } })
}

export const fetchDecisionJournal = (symbol = '', limit = 80): Promise<ResearchStatus['decision_journal']> => {
  const params = new URLSearchParams()
  if (symbol) params.set('symbol', symbol)
  params.set('limit', String(limit))
  return request(`/api/decision-journal?${params.toString()}`, { headers: { Accept: 'application/json' } })
}

// ── Canonical decisions ────────────────────────────────────────────────────
// One decision per name, ranked against measured evidence, with the "why"
// rendered from the decision record rather than narrated over it.
import type { DecisionWhy } from './decisionWhyModel'

export type RankedDecisionRow = {
  decision_id: string
  symbol: string
  state: string
  setup: string
  base_score: number
  evidence_adjustment: number
  learning_adjustment?: number
  ranking_score: number
  entry: number | null
  stop: number | null
  target: number | null
  expected_R: number | null
  context_key: string
  evidence_counts: Record<string, number>
  evidence: Record<string, unknown>
  learning?: Record<string, unknown>
  trade_quality?: {
    thesis_hash?: string
    win_probability?: number | null
    win_probability_source?: string
    win_probability_lower_95?: number | null
    shrunk_expectancy_R?: number | null
    lower_95_R?: number | null
    reward_risk_R?: number | null
    effective_n?: number
    decision_confidence?: number | null
    ranking_score?: number | null
  }
  why: string
}

export type DecisionBoard = {
  schema_version: number
  available: boolean
  state: 'DECIDED' | 'NO_DECISIONS' | 'NO_CANDIDATES' | string
  reason: string
  scan_scanned_at: string
  decisions: RankedDecisionRow[]
  best_trades?: RankedDecisionRow[]
  thesis?: Record<string, unknown>
  counts: Record<string, number>
  actionable?: number
  evidence_gaps: Record<string, number>
}

export const fetchDecisionBoard = (limit = 40): Promise<DecisionBoard> =>
  request(`/api/decisions?limit=${encodeURIComponent(String(limit))}`, {
    headers: { Accept: 'application/json' },
  })

export type DecisionSimulationGate = {
  schema_version?: number
  phase?: 'SEARCHING_BEST_TRADES' | 'AWAITING_APPROVAL' | 'APPROVED' | string
  startup_id?: string
  approved?: boolean
  approved_at?: string
  approval_required?: boolean
  discovery_ready?: boolean
  scan_scanned_at?: string
  scan_fresh?: boolean
  best_trades?: RankedDecisionRow[]
  decision_count?: number
  actionable?: number
  thesis?: Record<string, unknown>
  thesis_hash?: string
  message?: string
  live_locked?: boolean
  simulation_scope?: string[]
}

export const fetchDecisionSimulationGate = (): Promise<DecisionSimulationGate> =>
  request('/api/decision-simulation-gate', { headers: { Accept: 'application/json' } })

export const fetchDecisionWhy = (symbol: string): Promise<DecisionWhy> =>
  request(`/api/decisions/${encodeURIComponent(symbol)}/why`, {
    headers: { Accept: 'application/json' },
  })

import type { ForwardEvidenceBoard } from './forwardEvidenceModel'

export const fetchForwardEvidence = (): Promise<ForwardEvidenceBoard> =>
  request('/api/forward-evidence', { headers: { Accept: 'application/json' } })

import type { EvolutionLabBoard } from './evolutionLabModel'

export const fetchEvolutionLab = (domain = 'EQUITY'): Promise<EvolutionLabBoard> =>
  request(`/api/evolution-lab?domain=${encodeURIComponent(domain)}`, {
    headers: { Accept: 'application/json' },
  })


/** Pooled positive-R outcome estimate across sources with different exit rules. */
export type WinProbability = {
  p_win?: number | null
  low_80?: number | null
  high_80?: number | null
  effective_n?: number
  label?: 'MEASURED' | 'ESTIMATED' | 'THIN' | 'UNMEASURED' | string
  text?: string
}

/** Evidence-based stop from the stock's own official price history. */
export type StopPlan = {
  recommended_stop?: number
  method?: string
  risk_pct?: number
  too_wide?: boolean
  noise_hit_rate?: number | null
  scanner_stop?: number
  scanner_noise_hit_rate?: number | null
  gap_down_p95_pct?: number | null
  trail?: string
  time_stop?: string
  text?: string
}
