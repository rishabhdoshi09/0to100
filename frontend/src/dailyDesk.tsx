import { useEffect, useState } from 'react'
import './dailyDesk.css'
import { fetchDailyDesk, type DailyDesk, type DailyDeskCard, type DailyDeskFnoRow } from './productApi'
import { AdaptivePanel, AllocatorPanel, DataPanel, IntelligenceBriefPanel, RiskPanel, ScorecardPanel } from './dailyDeskPanels'

// The daily desk (Dec 2026 release): top five with lane labels, five decision states, lanes and the
// top-five-versus-universe scorecard. A number appears only with its evidence quality.

export const HORIZON_TABS = ['SWING', 'POSITIONAL', 'INTRADAY'] as const
export type HorizonTab = (typeof HORIZON_TABS)[number]

const STATE_CLASS: Record<string, string> = {
  'ENTER NOW': 'state-enter', 'WAIT FOR TRIGGER': 'state-wait', 'RESEARCH ONLY': 'state-research',
  AVOID: 'state-avoid', 'NO TRADE': 'state-none',
}

export const stateClass = (state?: string | null) => STATE_CLASS[String(state || '')] || 'state-none'
export const fmtRupee = (x?: number | null, digits = 2) =>
  x == null || !Number.isFinite(Number(x)) ? '—' : `₹${Number(x).toLocaleString('en-IN', { maximumFractionDigits: digits })}`

export function probabilityText(p?: { available?: boolean; text?: string; quality?: string } | null): string {
  if (!p || !p.available) return 'insufficient evidence'
  return `${p.text || ''}${p.quality ? ` · ${p.quality}` : ''}`
}

export function dayHeadline(desk: Pick<DailyDesk, 'day_state'>): string {
  switch (desk.day_state) {
    case 'VALIDATED': return 'VALIDATED TRADES TODAY'
    case 'EXPLORATION': return 'EXPLORATION ONLY · NOTHING VALIDATED'
    case 'NOT READY': return 'DESK NOT READY'
    default: return 'NO TRADE TODAY'
  }
}

function Card({ c }: { c: DailyDeskCard }) {
  const validated = c.lane === 'VALIDATED'
  return (
    <li className={`desk-card ${validated ? 'lane-validated' : 'lane-exploration'}`} data-testid={`desk-card-${c.symbol}`}>
      <div className="desk-card-head">
        <span className="desk-rank">{c.rank}</span>
        <strong>{c.symbol}</strong>
        <span className="desk-company">{c.company && c.company !== c.symbol ? c.company : ''}</span>
        <span className={`desk-badge ${stateClass(c.decision_state)}`} data-testid={`desk-state-${c.symbol}`}>{c.decision_state}</span>
        <span className={`desk-badge ${validated ? 'badge-validated' : 'badge-exploration'}`} data-testid={`desk-lane-${c.symbol}`}>
          {validated ? 'VALIDATED' : 'EXPLORATION · experimental paper'}
        </span>
      </div>
      <dl className="desk-grid">
        <div><dt>Entry</dt><dd>{fmtRupee(c.entry)}</dd></div>
        <div><dt>Target</dt><dd>{fmtRupee(c.target)}</dd></div>
        <div><dt>Stop</dt><dd>{fmtRupee(c.stop)}</dd></div>
        <div><dt>Quantity</dt><dd>{c.quantity ?? '—'}</dd></div>
        <div><dt>Capital</dt><dd>{fmtRupee(c.capital, 0)}</dd></div>
        <div><dt>Rupee risk</dt><dd>{fmtRupee(c.rupee_risk, 0)}</dd></div>
        <div><dt>Holding</dt><dd>{c.holding_period}</dd></div>
        <div><dt>Win probability</dt><dd data-testid={`desk-prob-${c.symbol}`}>{probabilityText(c.probability)}</dd></div>
        <div><dt>Net expectancy</dt><dd data-testid={`desk-exp-${c.symbol}`}>{c.expectancy?.available ? c.expectancy.text : 'insufficient evidence'}</dd></div>
        {c.fill_probability?.available ? (
          <div title={c.fill_probability.note}><dt>Chance the order fills</dt>
            <dd data-testid={`desk-fill-${c.symbol}`}>{c.fill_probability.text} <small className="desk-muted">{c.fill_probability.quality}</small></dd></div>
        ) : null}
      </dl>
      <p className="desk-line"><b>Why:</b> {c.rationale || '—'} <span className="desk-muted">{c.state_reason}</span></p>
      {c.invalidation ? <p className="desk-line"><b>Invalid if:</b> {c.invalidation}</p> : null}
      {c.exploration_rank?.eligible ? (
        <details className="desk-rankwhy">
          <summary>Exploration rank {c.exploration_rank.score?.toFixed(1)} / 100 · how it was ordered (not a probability)</summary>
          <ul>{(c.exploration_rank.components || []).map((p) => (
            <li key={p.name}>{p.name}: {p.value} → {p.points.toFixed(1)} of {p.max}</li>
          ))}</ul>
        </details>
      ) : null}
    </li>
  )
}

function FnoRow({ r }: { r: DailyDeskFnoRow }) {
  return (
    <li className="desk-card lane-exploration" data-testid={`desk-fno-${r.symbol}`}>
      <div className="desk-card-head">
        <strong>{r.symbol}</strong><span className="desk-company">{r.contract || ''} · {r.asset}</span>
        <span className={`desk-badge ${stateClass(r.decision_state)}`}>{r.decision_state}</span>
        <span className="desk-badge badge-exploration">EXPLORATION · experimental paper</span>
      </div>
      <p className="desk-line">
        Bid {fmtRupee(r.bid)} · ask {fmtRupee(r.ask)} · lot {r.lot_size ?? '—'} · expiry {r.expiry || '—'} · probability: {probabilityText(r.probability)}
      </p>
      <p className="desk-line desk-muted">{r.state_reason}</p>
    </li>
  )
}

export function DailyDeskView({ desk }: { desk: DailyDesk }) {
  const [tab, setTab] = useState<HorizonTab>('SWING')
  const horizon = desk.horizons?.[tab]
  const cards = (horizon?.cards || []) as (DailyDeskCard | DailyDeskFnoRow)[]
  const lanes = desk.lanes || {}
  const perf = desk.lane_performance || []
  const card = desk.scorecard
  return (
    <section className={`daily-desk day-${String(desk.day_state || '').toLowerCase().replace(/\s+/g, '-')}`} data-testid="daily-desk" aria-label="Daily desk">
      <header className="desk-head">
        <span className="desk-eyebrow">DAILY DESK{desk.session ? ` · session ${desk.session}` : ''} · LIVE TRADING {desk.live_trading}</span>
        <strong className="desk-state" data-testid="daily-desk-state">{dayHeadline(desk)}</strong>
        <p className="desk-text" data-testid="daily-desk-text">{desk.top_five?.text}</p>
        {desk.top_five?.ranking && (desk.top_five.cards || []).length ? (
          <p className="desk-note" data-testid="daily-desk-ranking">
            Ordering: <span className="desk-strong">{desk.top_five.ranking}</span>{desk.top_five.shadow_only ? ` · ${desk.top_five.shadow_only} tracked in shadow only` : ''} · {desk.top_five.ranking_rule}
          </p>
        ) : null}
      </header>

      <div className="desk-lanes" data-testid="daily-desk-lanes">
        <div className="desk-lane lane-validated" data-testid="lane-validated">
          <span className="desk-eyebrow">VALIDATED</span>
          <strong>{(lanes.VALIDATED?.strategies || []).length} strategies</strong>
          <small>{lanes.VALIDATED?.text}</small>
        </div>
        <div className="desk-lane lane-exploration" data-testid="lane-exploration">
          <span className="desk-eyebrow">EXPLORATION</span>
          <strong>{lanes.EXPLORATION?.used_today ?? 0} of {lanes.EXPLORATION?.cap_per_day ?? 0} used today</strong>
          <small>{lanes.EXPLORATION?.text}</small>
        </div>
        <div className="desk-lane lane-shadow" data-testid="lane-shadow">
          <span className="desk-eyebrow">SHADOW</span>
          <strong>{perf.find((p) => p.lane === 'SHADOW')?.settled ?? 0} settled, no capital</strong>
          <small>{lanes.SHADOW?.text}</small>
        </div>
      </div>

      <div className="desk-tabs" role="tablist" aria-label="Holding period">
        {HORIZON_TABS.map((t) => (
          <button key={t} type="button" role="tab" aria-selected={tab === t} className={tab === t ? 'is-active' : ''}
            data-testid={`desk-tab-${t.toLowerCase()}`} onClick={() => setTab(t)}>
            {desk.horizons?.[t]?.label || t} <span className="desk-count">{(desk.horizons?.[t]?.cards || []).length}</span>
          </button>
        ))}
      </div>
      {horizon?.note ? <p className="desk-note">{horizon.note}</p> : null}
      {cards.length ? (
        <ul className="desk-cards" data-testid="daily-desk-cards">
          {cards.map((c) => ('contract' in c
            ? <FnoRow key={`f-${c.symbol}`} r={c as DailyDeskFnoRow} />
            : <Card key={c.symbol} c={c as DailyDeskCard} />))}
        </ul>
      ) : <p className="desk-empty" data-testid="daily-desk-empty">No candidate in this holding period. No trade is a valid outcome.</p>}
      {tab === 'INTRADAY' ? <p className="desk-note" data-testid="daily-desk-fno-note">{desk.fno?.text}</p> : null}
      {tab === 'INTRADAY' && desk.fno?.futures_limits ? (
        <p className="desk-note" data-testid="daily-desk-futures-limits">
          Index futures (paper): margin at most {desk.fno.futures_limits.margin_per_underlying_pct}% and notional at
          most {desk.fno.futures_limits.notional_per_underlying_pct}% of capital per index, gross F&amp;O notional at
          most {desk.fno.futures_limits.gross_fno_notional_pct}%. {desk.fno.futures_limits.margin_source} Stock F&amp;O is analysis only.
        </p>
      ) : null}

      <IntelligenceBriefPanel desk={desk} />
      <AdaptivePanel desk={desk} />
      <RiskPanel desk={desk} />

      <div className="desk-two">
        <div className="desk-box" data-testid="daily-desk-scorecard">
          <span className="desk-eyebrow">TOP FIVE VERSUS THE UNIVERSE · OBSERVED, FORWARD ONLY</span>
          {card?.available ? (
            <table className="desk-table">
              <thead><tr><th>Holding</th><th>Sessions</th><th>Top 5</th><th>Universe</th><th>Momentum</th><th>Random</th><th>Verdict</th></tr></thead>
              <tbody>{(card.holdings || []).map((h) => (
                <tr key={h.holding_sessions}>
                  <td>{h.holding_sessions} session{h.holding_sessions > 1 ? 's' : ''}</td><td>{h.settled_sessions}</td>
                  {(['TOP5', 'MARKET', 'MOMENTUM5', 'RANDOM5'] as const).map((b) => (
                    <td key={b}>{h.mean_net_pct?.[b] == null ? '—' : `${h.mean_net_pct[b]!.toFixed(2)}%`}</td>))}
                  <td>{h.verdict}</td>
                </tr>))}</tbody>
            </table>
          ) : <p className="desk-note">{card?.text || 'No session frozen yet.'}</p>}
          <small className="desk-muted">{card?.definition}</small>
        </div>
        <div className="desk-box" data-testid="daily-desk-performance">
          <span className="desk-eyebrow">PERFORMANCE BY LANE</span>
          <ul className="desk-plain">{perf.map((p) => (
            <li key={p.lane}><b>{p.lane}</b> · {p.evidence} · {p.text}</li>))}</ul>
          <span className="desk-eyebrow">LEARNING ON VERSUS OFF · {desk.learning_on_off?.evidence}</span>
          <p className="desk-line desk-muted" data-testid="daily-desk-learning"><b>{desk.learning_on_off?.status}</b> · {desk.learning_on_off?.text}</p>
        </div>
      </div>

      <ScorecardPanel desk={desk} />

      <div className="desk-box" data-testid="daily-desk-strategies">
        <span className="desk-eyebrow">STRATEGIES · SOFTWARE FUNCTIONING IS NOT STATISTICAL PROOF</span>
        <table className="desk-table">
          <thead><tr><th>Strategy</th><th>Lane</th><th>Software</th><th>Statistically proven</th><th>Note</th></tr></thead>
          <tbody>{(desk.strategies || []).map((s) => (
            <tr key={s.id}><td>{s.name}</td><td>{s.lane}</td><td>{s.software}</td>
              <td className={s.proof === 'FAILED' ? 'proof-failed' : 'proof-unproven'}>{s.proof}</td><td>{s.note}</td></tr>))}</tbody>
        </table>
        <small className="desk-muted">{desk.labels?.probability} {desk.labels?.simulation}</small>
      </div>

      <div className="desk-box" data-testid="daily-desk-factors">
        <span className="desk-eyebrow">MARKET CONTEXT FACTORS · WHAT EACH ADDS · {desk.context_factors?.evidence_class || 'NOT RECORDED'}</span>
        {desk.context_factors?.available ? (
          <table className="desk-table">
            <thead><tr><th>Factor</th><th>Alone (rank IC, t)</th><th>After the others (rank IC, t)</th><th>Reading</th></tr></thead>
            <tbody>
              {(desk.context_factors.factors || []).map((f) => (
                <tr key={f.factor}><td>{f.factor}</td><td>{f.ic_alone.toFixed(3)} · t {f.t_alone.toFixed(1)}</td>
                  <td>{f.ic_incremental.toFixed(3)} · t {f.t_incremental.toFixed(1)}</td>
                  <td className={f.status === 'ADDS NOTHING' ? 'proof-failed' : 'proof-unproven'}>{f.status}</td></tr>))}
              {(desk.context_factors.unmeasured || []).map((f) => (
                <tr key={f.factor}><td>{f.factor}</td><td>—</td><td>—</td><td className="proof-unproven">{f.status} · {f.note}</td></tr>))}
            </tbody>
          </table>
        ) : <p className="desk-note">{desk.context_factors?.text}</p>}
        <small className="desk-muted">{desk.context_factors?.note}</small>
      </div>

      <DataPanel desk={desk} />
      <AllocatorPanel desk={desk} />

      <div className="desk-box" data-testid="daily-desk-research">
        <span className="desk-eyebrow">OVERNIGHT RESEARCH · LEARNED AND REJECTED</span>
        <p className="desk-note">{desk.overnight_research?.text}</p>
        {(desk.overnight_research?.events || []).length ? (
          <ul className="desk-plain">{(desk.overnight_research?.events || []).map((e, i) => (
            <li key={i}><b>{String(e.kind)}</b> · {String(e.at)}{Object.entries(e).filter(([k]) => k !== 'kind' && k !== 'at')
              .map(([k, v]) => ` · ${k}: ${String(v)}`).join('')}</li>))}</ul>
        ) : null}
      </div>

      {(desk.top_five?.rejected || []).length ? (
        <details className="desk-box" data-testid="daily-desk-rejections">
          <summary>{desk.top_five.rejected.length} setup(s) rejected for exploration, each with its reason</summary>
          <ul className="desk-plain">{desk.top_five.rejected.slice(0, 40).map((r) => (
            <li key={r.symbol}><b>{r.symbol}</b> · {r.decision_state} · {r.reason}</li>))}</ul>
        </details>
      ) : null}
    </section>
  )
}

export function DailyDeskPanel() {
  const [desk, setDesk] = useState<DailyDesk | null>(null)
  const [error, setError] = useState('')
  useEffect(() => {
    let alive = true
    const load = () => fetchDailyDesk()
      .then((d) => { if (alive) { setDesk(d); setError('') } })
      .catch((e: unknown) => { if (alive) setError(e instanceof Error ? e.message : 'Daily desk unavailable') })
    load()
    const id = window.setInterval(load, 60_000)
    return () => { alive = false; window.clearInterval(id) }
  }, [])
  if (error && !desk) return <section className="daily-desk" data-testid="daily-desk-error"><p className="desk-note">Daily desk unavailable: {error}</p></section>
  return desk ? <DailyDeskView desk={desk} /> : null
}
