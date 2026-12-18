import type { DecisionFunnel, DecisionFunnelCandidate } from './productApi'

// The day's decision, in plain words (18 Dec 2026). Research candidates are never shown as trades.
const STATE_LABEL: Record<string, string> = {
  TRADES: 'TRADES TODAY',
  NO_TRADE: 'NO TRADE TODAY',
  DATA_STALE: 'WAITING FOR TODAY’S DATA',
  UNAVAILABLE: 'DECISION NOT READY',
}

const fmtR = (x?: number | null) => (x == null ? '—' : `${x >= 0 ? '+' : ''}${x.toFixed(3)}R`)
const fmtPx = (x?: number | null) => (x == null ? '—' : `₹${Number(x).toLocaleString('en-IN', { maximumFractionDigits: 2 })}`)

export function funnelHeadline(f: DecisionFunnel): string {
  return STATE_LABEL[f.state] || f.state
}

function CandidateRow({ c }: { c: DecisionFunnelCandidate }) {
  const research = c.decision_status === 'RESEARCH ONLY'
  return (
    <li className={`funnel-candidate ${research ? 'is-research' : 'is-eligible'}`}>
      <div className="funnel-candidate-head">
        <strong>{c.symbol}</strong>
        <span className={`funnel-badge ${research ? 'badge-research' : 'badge-eligible'}`}>
          {research ? 'RESEARCH ONLY · not a trade' : c.decision_status}
        </span>
      </div>
      <small>
        Entry {fmtPx(c.entry)} · stop {fmtPx(c.stop)} · target {fmtPx(c.target)}
        {c.reward_risk != null ? ` · ${Number(c.reward_risk).toFixed(1)}R reward` : ''}
      </small>
      <small>
        Measured edge {fmtR(c.edge_r)} per trade, cautious bound {fmtR(c.edge_lower_r)}
        {research ? ' — not proven, so QuantTerm will not trade it' : ''}
      </small>
      {c.why ? <small>{c.why}</small> : null}
    </li>
  )
}

export function DecisionFunnelPanel({ funnel }: { funnel?: DecisionFunnel | null }) {
  if (!funnel || !funnel.state) return null
  const stages = funnel.stages || []
  const max = Math.max(1, ...stages.map((s) => s.count || 0))
  const rej = funnel.matured_rejections
  return (
    <section className={`decision-funnel state-${funnel.state.toLowerCase()}`} aria-label="Today's decision funnel">
      <header className="decision-funnel-head">
        <span className="decision-funnel-eyebrow">TODAY&apos;S DECISION{funnel.session ? ` · session ${funnel.session}` : ''}</span>
        <strong className="decision-funnel-state">{funnelHeadline(funnel)}</strong>
        {funnel.why ? <p className="decision-funnel-why">{funnel.why}</p> : null}
        {funnel.what_would_change ? <p className="decision-funnel-change"><b>What would change it:</b> {funnel.what_would_change}</p> : null}
      </header>
      {stages.length ? (
        <ol className="decision-funnel-stages">
          {stages.map((s) => (
            <li key={s.stage} className={`funnel-stage stage-${s.stage}`}>
              <span className="funnel-stage-label">{s.label}</span>
              <span className="funnel-stage-bar" style={{ width: `${Math.max(2, (100 * (s.count || 0)) / max)}%` }} aria-hidden="true" />
              <span className="funnel-stage-count">{(s.count || 0).toLocaleString('en-IN')}</span>
            </li>
          ))}
        </ol>
      ) : null}
      {funnel.evidence && funnel.evidence.best_edge_r != null ? (
        <p className="decision-funnel-note">
          Evidence bar: cautious bound above 0 and at least {fmtR(funnel.evidence.bar_edge_r ?? 0.05)} per trade after costs.
          {' '}Closest today: {funnel.evidence.best_symbol || '—'} at {fmtR(funnel.evidence.best_edge_r)} (best bound {fmtR(funnel.evidence.best_lower_r)}).
        </p>
      ) : null}
      {rej && rej.available && (rej.n || 0) > 0 ? (
        <p className="decision-funnel-note">
          Setups this gate turned down since November ({rej.n} tracked over {rej.signal_days} signal days) averaged
          {' '}{(rej.mean_gross_pct ?? 0).toFixed(2)}% before costs and {(rej.mean_net_pct ?? 0).toFixed(2)}% after costs.
        </p>
      ) : null}
      {(funnel.eligible || []).length ? (
        <div className="decision-funnel-list">
          <span className="decision-funnel-eyebrow">ELIGIBLE TRADES</span>
          <ul>{(funnel.eligible || []).map((c) => <CandidateRow key={c.symbol} c={c} />)}</ul>
        </div>
      ) : null}
      {(funnel.research_only || []).length ? (
        <div className="decision-funnel-list">
          <span className="decision-funnel-eyebrow">CLOSEST RESEARCH CANDIDATES · NOT TRADES</span>
          <ul>{(funnel.research_only || []).map((c) => <CandidateRow key={c.symbol} c={c} />)}</ul>
        </div>
      ) : null}
    </section>
  )
}
