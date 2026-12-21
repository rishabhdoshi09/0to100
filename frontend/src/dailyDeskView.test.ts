import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'
import { DailyDeskView } from './dailyDesk'
import type { DailyDesk } from './productApi'

const card = {
  symbol: 'AAA', company: 'AAA Ltd', rank: 1, lane: 'EXPLORATION', decision_state: 'RESEARCH ONLY', horizon: 'SWING',
  holding_period: '1-5 sessions', entry: 100, stop: 95, target: 104, quantity: 10000, capital: 1000000, rupee_risk: 50000,
  probability: { available: false, text: 'insufficient evidence' }, expectancy: { available: false, text: 'insufficient evidence' },
  rationale: 'Breakout with volume', invalidation: 'Closes below the stop at ₹95.00.', state_reason: 'No proven edge after costs.',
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

const adaptiveDesk: DailyDesk = {
  ...desk,
  top_five: { ...desk.top_five, ranking: 'ADAPTIVE', shadow_only: 2, ranking_rule: 'Adaptive exploration ranking.',
    cards: [{ ...card, fill_probability: { available: true, text: '71%', quality: 'HISTORICAL REPLAY ESTIMATE · NOT FORWARD-CALIBRATED', note: 'Says nothing about profit.' } }] },
  horizons: { ...desk.horizons, SWING: { label: 'Swing · 1-5 sessions', cards: [{ ...card, fill_probability: { available: true, text: '71%', quality: 'HISTORICAL REPLAY ESTIMATE · NOT FORWARD-CALIBRATED' } }] } },
  adaptive: {
    available: true, session: '2026-12-18', state: 'REDUCE', influence: 0.5, champion: 'medium', champion_text: 'recent sessions', text: 'Half influence.',
    today: { available: true, session: '2026-12-18', candidates: 41, lane: ['AAA'], benchmark: ['BBB'] },
    changed: { against_benchmark: { added: ['AAA'], dropped: ['BBB'] }, against_previous_session: { previous: '2026-12-17', new: ['AAA'], gone: [] } },
    learned: [{ session: '2026-12-17', action: 'REGIME_CHANGE', why: 'ranking skill broke' }],
    stopped_working: [{ strategy: 'signal:Breakout', state: 'SUSPEND', since: '2026-12-10', days: 24, mean_r: -0.212 }],
    forward: { evidence: 'FORWARD SHADOW · no capital', sessions_settled: 12, adaptive_minus_benchmark: { n: 12, mean: 0.021, lower: -0.04, upper: 0.082 } },
    lead: { registered: true, id: 'ALR-L1', name: 'Momentum-ranked candidates', lane: 'SHADOW', verdict: 'PENDING', text: '12 of 60 sessions settled.' },
    fill_model: { text: 'Fill chance. It is not a chance of profit.' }, authority: 'Orders exploration candidates only.',
  },
  intelligence_scorecard: {
    available: true, rule: 'Shown apart and never combined.', history_days: 3,
    forward: { evidence: 'FORWARD SHADOW AND OBSERVED PAPER', sessions_settled: 12, net_expectancy: { text: '+0.010R a slot after costs (forward shadow)' } },
    replay: { available: true, evidence: 'HISTORICAL SIMULATION · NOT EVIDENCE OF AN EDGE', window: ['2018-01-01', '2025-10-16'], net_expectancy: { text: 'After costs the lane loses.' } },
    synthetic: { available: true, evidence: 'SYNTHETIC LABORATORY · NOT MARKET EVIDENCE', seeds: 30, scenarios: 16, adaptation_delay: { text: 'Median delay 36 sessions.' } },
  },
  data_sufficiency: {
    available: true, counts: { HELD: 1, MISSING: 1 }, rule: 'Released only after its validation gate.', acquisition_order: ['delivery_volume'],
    matrix: [
      { dataset: 'daily_prices', what: 'Daily prices', state: 'HELD', coverage: '2316 instruments', needed_by: ['every study'], lawful_source: 'Upstox', expected_value: 'HIGH', worth_acquiring: 'HELD' },
      { dataset: 'delivery_volume', what: 'Delivery volume', state: 'MISSING', coverage: 'none', needed_by: ['delivery divergence'], lawful_source: 'DalalOS', expected_value: 'HIGH', worth_acquiring: 'YES', blocked_on: 'needs the DalalOS key' },
    ],
  },
  book_risk: {
    available: true,
    equity: { available: true, positions: 2, text: 'At most 25% of capital in one sector.', sectors: [{ sector: 'Banks', names: 2, capital_pct: 25, risk_pct: 1.5, headroom: 'AT LIMIT' }] },
    options: {
      available: true, text: 'Greeks are shown with warnings only.', warnings: ['NIFTY26DEC25000CE expires in 1 day(s).'],
      positions: [{ symbol: 'NIFTY26DEC25000CE', quantity: 75, available: true, delta: 0.55, delta_rupees_per_1pct: 10331, theta_rupees_per_day: -1210, vega_rupees_per_vol_point: 940, days_to_expiry: 1, inputs: 'LATEST QUOTE' }],
      book: { delta_rupees_per_1pct: 10331, theta_rupees_per_day: -1210, vega_rupees_per_vol_point: 940, underlying_notional_pct: 18.75 },
    },
  },
  research_allocator: {
    available: true, experiments_remembered: 48, rule: 'Score = chance x value / cost.',
    ideas: [
      { id: 'ALR-L1-FORWARD', family: 'momentum', mechanism: 'forward test', status: 'READY', waiting_for: [], score: 386363.6, p_survives: 0.182, expected_value_rupees: 38636, why: '1 lead so far' },
      { id: 'DELIVERY-DIVERGENCE', family: 'delivery', mechanism: 'delivery against price', status: 'WAITING FOR DATA', waiting_for: ['delivery_volume'], score: 0, p_survives: 0.1 },
    ],
  },
}

describe('alpha discovery release panels', () => {
  const html = renderToStaticMarkup(createElement(DailyDeskView, { desk: adaptiveDesk }))

  it('shows the adaptive lane state, what changed, what was learned and what stopped working', () => {
    expect(html).toMatch(/data-testid="adaptive-state">REDUCE</)
    expect(html).toContain('influence 50%')
    expect(html).toContain('added AAA · dropped BBB')
    expect(html).toContain('REGIME CHANGE')
    expect(html).toContain('signal:Breakout')
    expect(html).toContain('+0.021R a slot · 95% range -0.040R to +0.082R · 12 sessions')
    expect(html).toContain('ALR-L1')
    expect(html).toMatch(/data-testid="daily-desk-ranking">Ordering: <span class="desk-strong">ADAPTIVE<\/span> · 2 tracked in shadow only/)
  })

  it('labels the fill chance as a replay estimate and still shows no win probability', () => {
    expect(html).toMatch(/data-testid="desk-fill-AAA">71% <small[^>]*>HISTORICAL REPLAY ESTIMATE · NOT FORWARD-CALIBRATED</)
    expect(html).toMatch(/data-testid="desk-prob-AAA">insufficient evidence</)
    expect(html).toMatch(/data-testid="desk-exp-AAA">insufficient evidence</)
  })

  it('keeps forward, replay and synthetic measures in separate labelled columns', () => {
    expect(html).toMatch(/data-testid="score-col-forward">Forward<small>FORWARD SHADOW AND OBSERVED PAPER · 12 sessions settled</)
    expect(html).toMatch(/data-testid="score-col-replay">Historical replay<small>HISTORICAL SIMULATION · NOT EVIDENCE OF AN EDGE/)
    expect(html).toMatch(/data-testid="score-col-synthetic">Synthetic laboratory<small>SYNTHETIC LABORATORY · NOT MARKET EVIDENCE · 30 seeds/)
    expect(html).toMatch(/data-testid="score-forward-net_expectancy"[^>]*>\+0.010R a slot after costs \(forward shadow\)</)
    expect(html).toMatch(/data-testid="score-synthetic-net_expectancy"[^>]*>not measured</)
    expect(html).toContain('3 days recorded')
  })

  it('shows sector concentration and option Greeks with warnings only', () => {
    expect(html).toContain('data-testid="risk-concentration"')
    expect(html).toMatch(/<td>Banks<\/td><td>2<\/td><td>25.0%<\/td><td>1.50%<\/td><td class="proof-failed">AT LIMIT/)
    expect(html).toContain('data-testid="greeks-row-NIFTY26DEC25000CE"')
    expect(html).toContain('18.75% of capital at underlying value')
    expect(html).toContain('expires in 1 day(s)')
  })

  it('lists the data matrix and the research queue with what each idea waits for', () => {
    expect(html).toContain('data-testid="data-row-delivery_volume"')
    expect(html).toContain('needs the DalalOS key')
    expect(html).toContain('WAITING FOR DATA · delivery_volume')
    expect(html).toContain('48 EXPERIMENTS REMEMBERED')
  })

  it('renders the earlier desk unchanged when the new sections are absent', () => {
    const old = renderToStaticMarkup(createElement(DailyDeskView, { desk }))
    expect(old).toContain('data-testid="daily-desk-adaptive"')
    expect(old).not.toContain('data-testid="daily-desk-intelligence"')
    expect(old).not.toContain('data-testid="desk-fill-AAA"')
  })
})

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

describe('daily intelligence brief', () => {
  const briefDesk = {
    ...desk,
    intelligence_brief: {
      schema: 'intelligence-brief/1', answered: 1, rule: 'Each answer names its evidence class; classes are never merged; nothing missing is guessed.',
      questions: [
        { id: 'filters', question: 'Which filters helped or hurt?', answer: 'LOW_QUALITY_SETUP: UNDETERMINED (592 decisions, 7 sessions, -0.261R per rejected name)', evidence: 'COUNTERFACTUAL', available: true },
        { id: 'economics', question: 'Is the system economically improving over time?', answer: 'not measurable yet: no observed paper trade has closed', evidence: 'OBSERVED', available: false },
      ],
    },
  } as unknown as DailyDesk
  const html = renderToStaticMarkup(createElement(DailyDeskView, { desk: briefDesk }))
  it('shows every question with its evidence class and an honest not-yet', () => {
    expect(html).toContain('DAILY INTELLIGENCE · 1 OF 2 ANSWERED FROM EVIDENCE')
    expect(html).toContain('data-testid="brief-row-filters"')
    expect(html).toContain('COUNTERFACTUAL')
    expect(html).toContain('not measurable yet: no observed paper trade has closed')
  })
  it('renders nothing when the brief is absent', () => {
    expect(renderToStaticMarkup(createElement(DailyDeskView, { desk }))).not.toContain('DAILY INTELLIGENCE')
  })
})
