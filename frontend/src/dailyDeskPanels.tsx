import type { DailyDesk, DeskAdaptive, DeskMeasureKey, DeskStat } from './productApi'

// Alpha Discovery release panels: the adaptive lane, the intelligence scorecard, the data sufficiency
// matrix and the research queue. Forward, replay and synthetic figures stay in separate columns.

export const MEASURES: [DeskMeasureKey, string][] = [
  ['prediction_accuracy', 'Prediction accuracy'], ['calibration', 'Calibration'], ['top_five_uplift', 'Top-five uplift'],
  ['net_expectancy', 'Net expectancy'], ['adaptation_delay', 'Adaptation delay'], ['false_discoveries', 'False discoveries'],
  ['drawdown', 'Drawdown'], ['learning_contribution', 'Learning contribution'], ['data_quality', 'Data quality'],
]

const ADAPTIVE_CLASS: Record<string, string> = {
  TRUST: 'state-enter', REDUCE: 'state-research', ROLLED_BACK: 'state-avoid', SAFETY_STOP: 'state-avoid', COLD_START: 'state-none',
}
const DATA_CLASS: Record<string, string> = {
  HELD: 'state-enter', PARTIAL: 'state-research', MISSING: 'state-avoid', QUARANTINED: 'state-wait', UNAVAILABLE: 'state-none',
}

export const fmtR = (x?: number | null) => (x == null || !Number.isFinite(Number(x)) ? '—' : `${Number(x) >= 0 ? '+' : ''}${Number(x).toFixed(3)}R`)
export const statText = (s?: DeskStat | null) =>
  !s || !s.n ? 'no settled session yet' : `${fmtR(s.mean)} a slot · 95% range ${fmtR(s.lower)} to ${fmtR(s.upper)} · ${s.n} session${s.n > 1 ? 's' : ''}`
const names = (xs?: string[]) => (xs && xs.length ? xs.join(', ') : 'none')

function AdaptiveToday({ a }: { a: DeskAdaptive }) {
  const vsBench = a.changed?.against_benchmark
  const vsPrev = a.changed?.against_previous_session
  if (!a.today?.available) return <p className="desk-note" data-testid="adaptive-today">No session has been ranked yet. The lane fills in after the next completed scan.</p>
  return (
    <ul className="desk-plain" data-testid="adaptive-today">
      <li><b>Session {a.today.session}</b> · {a.today.candidates} candidates ranked{a.today.regime ? ` · market ${a.today.regime}` : ''}</li>
      <li><b>Against the fixed rule:</b> added {names(vsBench?.added)} · dropped {names(vsBench?.dropped)}</li>
      {vsPrev ? <li><b>Against {vsPrev.previous}:</b> new {names(vsPrev.new)} · gone {names(vsPrev.gone)}</li> : null}
    </ul>
  )
}

export function AdaptivePanel({ desk }: { desk: DailyDesk }) {
  const a = desk.adaptive
  if (!a?.available) {
    return <div className="desk-box" data-testid="daily-desk-adaptive"><span className="desk-eyebrow">ADAPTIVE EXPLORATION LANE</span>
      <p className="desk-note">{a?.text || 'Adaptive lane not available; the fixed rule orders the lane.'}</p></div>
  }
  const fwd = a.forward
  return (
    <div className="desk-box" data-testid="daily-desk-adaptive">
      <div className="desk-card-head">
        <span className="desk-eyebrow">ADAPTIVE EXPLORATION LANE · ORDERS EXPLORATION ONLY</span>
        <span className={`desk-badge ${ADAPTIVE_CLASS[String(a.state)] || 'state-none'}`} data-testid="adaptive-state">{String(a.state).replace('_', ' ')}</span>
        <span className="desk-badge state-none" data-testid="adaptive-influence">influence {Math.round(100 * (a.influence ?? 0))}%</span>
      </div>
      <p className="desk-line" data-testid="adaptive-text">{a.text} <span className="desk-muted">Champion learner: {a.champion} ({a.champion_text}).</span></p>
      <div className="desk-three">
        <div data-testid="adaptive-changed">
          <span className="desk-eyebrow">HOW TODAY&apos;S DECISIONS CHANGED</span>
          <AdaptiveToday a={a} />
        </div>
        <div data-testid="adaptive-learned">
          <span className="desk-eyebrow">WHAT WAS LEARNED</span>
          {(a.learned || []).length ? (
            <ul className="desk-plain desk-scroll">{(a.learned || []).map((e, i) => (
              <li key={`${e.session}-${i}`}><b>{e.action.replace('_', ' ')}</b> · {e.session} · {e.why}</li>))}</ul>
          ) : <p className="desk-note">Nothing recorded yet.</p>}
        </div>
        <div data-testid="adaptive-stopped">
          <span className="desk-eyebrow">WHAT STOPPED WORKING</span>
          {(a.stopped_working || []).length ? (
            <ul className="desk-plain desk-scroll">{(a.stopped_working || []).map((s) => (
              <li key={s.strategy}><b>{s.strategy}</b> · {s.state} since {s.since || '—'} · {fmtR(s.mean_r)} over {s.days ?? 0} days</li>))}</ul>
          ) : <p className="desk-note">No setup is reduced, suspended or retired on forward evidence.</p>}
          {(a.strategy_events || []).slice(0, 4).map((e, i) => (
            <p className="desk-line desk-muted" key={i}>{e.session} · {e.strategy} · {e.action} · {e.why}</p>))}
        </div>
      </div>
      <div className="desk-two">
        <div data-testid="adaptive-forward">
          <span className="desk-eyebrow">ADAPTIVE VERSUS FIXED RULE · {fwd?.evidence || 'FORWARD SHADOW'}</span>
          {fwd?.sessions_settled ? (
            <ul className="desk-plain">
              <li><b>Adaptive minus fixed rule:</b> {statText(fwd.adaptive_minus_benchmark)}</li>
              <li><b>Lane minus equal weight:</b> {statText(fwd.lane_minus_equal_weight)}</li>
              <li><b>Lane after costs:</b> {statText(fwd.r_per_slot?.lane)}</li>
            </ul>
          ) : <p className="desk-note">{fwd?.text || 'No forward session has settled yet.'}</p>}
          <p className="desk-line desk-muted">
            {desk.learning_on_off?.evidence}: {desk.learning_on_off?.text}
          </p>
        </div>
        <div data-testid="adaptive-lead">
          <span className="desk-eyebrow">REGISTERED LEAD · {a.lead?.lane || 'SHADOW'} · NO CAPITAL</span>
          {a.lead?.registered ? (
            <p className="desk-line"><b>{a.lead.id}</b> · {a.lead.name} · <span className="proof-unproven">{a.lead.verdict}</span>
              <span className="desk-muted"> {a.lead.text}</span></p>
          ) : <p className="desk-note">No lead registered.</p>}
          <p className="desk-line desk-muted" data-testid="adaptive-fill-model">{a.fill_model?.text}</p>
        </div>
      </div>
      <small className="desk-muted">
        {a.warm_start ? `Warm start: ${a.warm_start.cohorts_learned} historical cohorts · ${a.warm_start.evidence_class}. ` : ''}{a.authority}
      </small>
    </div>
  )
}

const rupee = (x?: number | null) => (x == null || !Number.isFinite(Number(x)) ? '—' : `₹${Math.round(Number(x)).toLocaleString('en-IN')}`)

export function RiskPanel({ desk }: { desk: DailyDesk }) {
  const r = desk.book_risk
  if (!r?.available) return null
  const eq = r.equity
  const op = r.options
  return (
    <div className="desk-two" data-testid="daily-desk-risk">
      <div className="desk-box" data-testid="risk-concentration">
        <span className="desk-eyebrow">EQUITY BOOK · SECTOR CONCENTRATION · {eq?.positions ?? 0} OPEN</span>
        {(eq?.sectors || []).length ? (
          <table className="desk-table">
            <thead><tr><th>Sector</th><th>Names</th><th>Capital</th><th>Open risk</th><th>Status</th></tr></thead>
            <tbody>{(eq?.sectors || []).map((s) => (
              <tr key={s.sector}><td>{s.sector}</td><td>{s.names}</td><td>{s.capital_pct.toFixed(1)}%</td><td>{s.risk_pct.toFixed(2)}%</td>
                <td className={s.headroom === 'AT LIMIT' ? 'proof-failed' : ''}>{s.headroom}</td></tr>))}</tbody>
          </table>
        ) : <p className="desk-note">No equity paper position is open.</p>}
        <small className="desk-muted">{eq?.text}</small>
      </div>
      <div className="desk-box" data-testid="risk-greeks">
        <span className="desk-eyebrow">OPTION GREEKS · EACH POSITION AND THE BOOK · WARNINGS ONLY</span>
        {op?.available ? (
          <>
            <table className="desk-table">
              <thead><tr><th>Contract</th><th>Qty</th><th>Delta</th><th>₹ per 1% move</th><th>Theta ₹/day</th><th>Vega ₹/pt</th><th>Days</th><th>Inputs</th></tr></thead>
              <tbody>
                {(op.positions || []).map((p) => (
                  <tr key={p.symbol} data-testid={`greeks-row-${p.symbol}`}><td>{p.symbol}</td><td>{p.quantity}</td>
                    {p.available ? (<><td>{p.delta?.toFixed(2)}</td><td>{rupee(p.delta_rupees_per_1pct)}</td><td>{rupee(p.theta_rupees_per_day)}</td>
                      <td>{rupee(p.vega_rupees_per_vol_point)}</td></>) : <td colSpan={4} className="proof-unproven">{p.text}</td>}
                    <td>{p.days_to_expiry ?? '—'}</td><td>{p.inputs}</td></tr>))}
                <tr data-testid="greeks-book"><td><b>Book</b></td><td /><td /><td>{rupee(op.book?.delta_rupees_per_1pct)}</td>
                  <td>{rupee(op.book?.theta_rupees_per_day)}</td><td>{rupee(op.book?.vega_rupees_per_vol_point)}</td>
                  <td colSpan={2}>{op.book?.underlying_notional_pct == null ? 'Unknown exposure · reconcile before entry' : String(op.book.underlying_notional_pct) + '% of capital at underlying value'}</td></tr>
              </tbody>
            </table>
            {(op.warnings || []).length ? <ul className="desk-plain">{(op.warnings || []).map((w) => <li key={w} className="proof-unproven">{w}</li>)}</ul> : null}
          </>
        ) : null}
        <p className="desk-note">{op?.text}</p>
      </div>
    </div>
  )
}

export function ScorecardPanel({ desk }: { desk: DailyDesk }) {
  const s = desk.intelligence_scorecard
  if (!s?.available) return null
  const cols = [
    { key: 'forward', label: 'Forward', sec: s.forward, sub: `${s.forward?.sessions_settled ?? 0} sessions settled` },
    { key: 'replay', label: 'Historical replay', sec: s.replay, sub: s.replay?.window ? `${s.replay.window[0]} to ${s.replay.window[1]}` : '' },
    { key: 'synthetic', label: 'Synthetic laboratory', sec: s.synthetic, sub: s.synthetic?.seeds ? `${s.synthetic.seeds} seeds · ${s.synthetic.scenarios} scenarios` : '' },
  ] as const
  return (
    <div className="desk-box" data-testid="daily-desk-intelligence">
      <span className="desk-eyebrow">INTELLIGENCE SCORECARD · {s.rule}</span>
      <div className="desk-tablewrap">
        <table className="desk-table desk-score">
          <thead><tr><th>Measure</th>{cols.map((c) => (
            <th key={c.key} data-testid={`score-col-${c.key}`}>{c.label}<small>{c.sec?.evidence || 'NOT RECORDED'}{c.sub ? ` · ${c.sub}` : ''}</small></th>))}</tr></thead>
          <tbody>{MEASURES.map(([key, label]) => (
            <tr key={key}><td><b>{label}</b></td>{cols.map((c) => (
              <td key={c.key} data-testid={`score-${c.key}-${key}`} className={c.sec?.[key]?.text ? '' : 'desk-muted'}>
                {c.sec?.available === false ? (c.sec.text || 'not recorded') : c.sec?.[key]?.text || 'not measured'}</td>))}</tr>))}</tbody>
        </table>
      </div>
      <small className="desk-muted" data-testid="score-history">
        History kept across restarts: {s.history_days ?? 0} day{(s.history_days ?? 0) === 1 ? '' : 's'} recorded, one row after each close.
      </small>
    </div>
  )
}

export function DataPanel({ desk }: { desk: DailyDesk }) {
  const d = desk.data_sufficiency
  if (!d?.available) return null
  return (
    <details className="desk-box" data-testid="daily-desk-data" open>
      <summary className="desk-eyebrow">DATA SUFFICIENCY · {Object.entries(d.counts || {}).map(([k, v]) => `${v} ${k.toLowerCase()}`).join(' · ')}</summary>
      <div className="desk-tablewrap">
        <table className="desk-table">
          <thead><tr><th>Dataset</th><th>State</th><th>Coverage</th><th>Needed by</th><th>Lawful source</th><th>Value</th><th>Acquire</th></tr></thead>
          <tbody>{(d.matrix || []).map((r) => (
            <tr key={r.dataset} data-testid={`data-row-${r.dataset}`}>
              <td><b>{r.what}</b></td>
              <td><span className={`desk-badge ${DATA_CLASS[r.state] || 'state-none'}`}>{r.state}</span></td>
              <td>{r.coverage}</td><td>{(r.needed_by || []).join('; ')}</td><td>{r.lawful_source}</td><td>{r.expected_value}</td>
              <td>{r.worth_acquiring}{r.blocked_on ? <span className="desk-muted"> · {r.blocked_on}</span> : null}</td>
            </tr>))}</tbody>
        </table>
      </div>
      <small className="desk-muted">{d.rule}{(d.acquisition_order || []).length ? ` Acquisition order: ${d.acquisition_order!.join(', ')}.` : ''}</small>
    </details>
  )
}

export function AllocatorPanel({ desk }: { desk: DailyDesk }) {
  const q = desk.research_allocator
  if (!q?.available) return null
  return (
    <details className="desk-box" data-testid="daily-desk-allocator" open>
      <summary className="desk-eyebrow">RESEARCH QUEUE · {q.experiments_remembered ?? 0} EXPERIMENTS REMEMBERED · RANKED BY EXPECTED VALUE PER COST</summary>
      <div className="desk-tablewrap">
        <table className="desk-table">
          <thead><tr><th>Idea</th><th>Status</th><th>Chance it survives</th><th>Worth if true</th><th>Why this rank</th></tr></thead>
          <tbody>{(q.ideas || []).map((i) => (
            <tr key={i.id} data-testid={`idea-row-${i.id}`}>
              <td><b>{i.id}</b><br /><span className="desk-muted">{i.mechanism}</span></td>
              <td className={i.status === 'READY' ? '' : 'proof-unproven'}>{i.status}{i.waiting_for?.length ? ` · ${i.waiting_for.join(', ')}` : ''}</td>
              <td>{Math.round(100 * i.p_survives)}%</td>
              <td>{i.expected_value_rupees == null ? '—' : `₹${Math.round(i.expected_value_rupees).toLocaleString('en-IN')} a year, risk-weighted`}</td>
              <td className="desk-muted">{i.why}</td>
            </tr>))}</tbody>
        </table>
      </div>
      <small className="desk-muted">{q.rule}</small>
    </details>
  )
}

const EVIDENCE_CLASS: Record<string, string> = {
  OBSERVED: 'state-enter', FORWARD_SHADOW: 'state-wait', COUNTERFACTUAL: 'state-research',
  REPLAY: 'state-none', SYNTHETIC: 'state-none', OPERATIONAL: 'state-none',
}

/** Fourteen fixed questions answered from recorded evidence; each names its evidence class, nothing is guessed. */
export function IntelligenceBriefPanel({ desk }: { desk: DailyDesk }) {
  const b = desk.intelligence_brief
  if (!b?.questions?.length) return null
  return (
    <details className="desk-box" data-testid="daily-desk-brief" open>
      <summary className="desk-eyebrow">DAILY INTELLIGENCE · {b.answered ?? 0} OF {b.questions.length} ANSWERED FROM EVIDENCE</summary>
      <div className="desk-tablewrap">
        <table className="desk-table">
          <thead><tr><th>Question</th><th>Evidence</th><th>Answer</th></tr></thead>
          <tbody>{b.questions.map((q) => (
            <tr key={q.id} data-testid={`brief-row-${q.id}`}>
              <td><b>{q.question}</b></td>
              <td>{q.evidence.split(' + ').map((e) => (
                <span key={e} className={`desk-badge ${EVIDENCE_CLASS[e] || 'state-none'}`}>{e.replace('_', ' ')}</span>))}</td>
              <td className={q.available ? '' : 'desk-muted'}>{q.answer}</td>
            </tr>))}</tbody>
        </table>
      </div>
      <small className="desk-muted">{b.rule}</small>
    </details>
  )
}
