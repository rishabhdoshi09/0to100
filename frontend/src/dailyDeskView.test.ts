import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'
import { DailyDeskView } from './dailyDesk'
import type { DailyDesk } from './productApi'

const card = {
  symbol: 'AAA', company: 'AAA Ltd', rank: 1, lane: 'EXPLORATION', decision_state: 'RESEARCH ONLY', horizon: 'SWING',
  holding_period: '1-5 sessions', entry: 100, stop: 95, target: 104, quantity: 10000, capital: 1000000, rupee_risk: 50000,
  probability: { available: false, text: 'insufficient evidence' }, expectancy: { available: false, text: 'insufficient evidence' },
  rationale: 'Breakout with volume', invalidation: 'Closes below the stop at Rs 95.00.', state_reason: 'No proven edge after costs.',
  exploration_rank: { eligible: true, score: 71.5, components: [{ name: 'Reward to risk', value: '0.80', points: 6.7, max: 25 }] },
}

const desk: DailyDesk = {
  schema: 'daily-desk/1', session: '2026-12-18', day_state: 'EXPLORATION', live_trading: 'LOCKED', capital: 1e7, scan_available: true,
  top_five: { mode: 'EXPLORATION', text: 'No strategy is validated.', cards: [card], rejected: [{ symbol: 'ZZZ', decision_state: 'AVOID', reason: 'Blow-off momentum (RSI at or above 82).' }] },
  horizons: { SWING: { label: 'Swing · 1-5 sessions', cards: [card] }, POSITIONAL: { label: 'Positional · 5-20 sessions', cards: [] }, INTRADAY: { label: 'Intraday', cards: [] } },
  lanes: { VALIDATED: { strategies: [], text: 'Empty: no strategy has passed its registered test.' }, EXPLORATION: { cap_per_day: 8, used_today: 1, remaining: 7, text: 'A cap, not a quota.' }, SHADOW: { text: 'Tracked without capital.' } },
  fno: { text: 'No index F&O candidate right now.', session_ready: true, index: [] },
  lane_performance: [{ lane: 'VALIDATED', evidence: 'OBSERVED PAPER', settled: 0, text: 'Empty' }, { lane: 'SHADOW', evidence: 'TRACKED, NO CAPITAL', settled: 3, text: 'Tracked' }],
  scorecard: { available: true, definition: 'Equal weight', holdings: [{ holding_sessions: 5, settled_sessions: 3, verdict: 'INSUFFICIENT EVIDENCE', mean_net_pct: { TOP5: -0.21, MARKET: 0.1 } }] },
  strategies: [{ id: 'H-TS-01', name: 'Index trend exposure', lane: 'REJECTED', proof: 'FAILED', software: 'RAN ITS REGISTERED TEST', note: 'Failed.' }],
  learning_on_off: { status: 'FAIL', text: 'Not distinguishable from zero.', evidence: 'HISTORICAL SIMULATION' },
  labels: { probability: 'Scores are never probabilities.', simulation: 'Simulations are labelled.' },
}

describe('daily desk view', () => {
  const html = renderToStaticMarkup(createElement(DailyDeskView, { desk }))

  it('labels an exploration day and card as exploration, never as validated', () => {
    expect(html).toContain('EXPLORATION ONLY · NOTHING VALIDATED')
    expect(html).toContain('EXPLORATION · experimental paper')
    expect(html).toContain('data-testid="desk-state-AAA"')
    expect(html).toContain('RESEARCH ONLY')
    expect(html).toContain('0 strategies')
    expect(html).toContain('1 of 8 used today')
  })

  it('prints insufficient evidence where no probability or expectancy is earned', () => {
    expect(html).toMatch(/data-testid="desk-prob-AAA">insufficient evidence</)
    expect(html).toMatch(/data-testid="desk-exp-AAA">insufficient evidence</)
    expect(html).toContain('not a probability')
  })

  it('shows the scorecard verdict, failed strategies, the learning result and rejection reasons', () => {
    expect(html).toContain('INSUFFICIENT EVIDENCE')
    expect(html).toContain('-0.21%')
    expect(html).toContain('proof-failed')
    expect(html).toContain('HISTORICAL SIMULATION')
    expect(html).toContain('Blow-off momentum')
    expect(html).toContain('LIVE TRADING LOCKED')
  })
})
