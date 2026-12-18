import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'
import { DecisionFunnelPanel } from './decisionFunnel'
import type { DecisionFunnel } from './productApi'

const NO_TRADE: DecisionFunnel = {
  state: 'NO_TRADE', binding_constraint: 'EVIDENCE', session: '2026-12-17',
  why: '34 setup(s) were technically ready, but none has a proven edge after costs.',
  what_would_change: 'A setup family must earn a lower bound above zero.',
  stages: [{ stage: 'universe', label: 'Stocks checked', count: 2491 }, { stage: 'evidence', label: 'Ready, but no proven after-cost edge', count: 34 }, { stage: 'eligible', label: 'Eligible trades', count: 0 }],
  evidence: { bar_edge_r: 0.05, best_edge_r: 0.052, best_symbol: 'DATAPATTNS', best_lower_r: -0.178 },
  research_only: [{ symbol: 'DATAPATTNS', decision_status: 'RESEARCH ONLY', entry: 100, stop: 95, target: 110, edge_r: 0.052, edge_lower_r: -0.339 }],
  matured_rejections: { available: true, n: 154, signal_days: 12, mean_gross_pct: -0.198, mean_net_pct: -0.654 },
}

describe('Home decision funnel', () => {
  it('says no trade, why, and what would change, with exact counts', () => {
    const html = renderToStaticMarkup(createElement(DecisionFunnelPanel, { funnel: NO_TRADE }))
    expect(html).toContain('NO TRADE TODAY')
    expect(html).toContain('none has a proven edge after costs')
    expect(html).toContain('What would change it')
    expect(html).toContain('2,491')
    expect(html).toContain('-0.65% after costs')
  })
  it('never shows a research candidate as a trade', () => {
    const html = renderToStaticMarkup(createElement(DecisionFunnelPanel, { funnel: NO_TRADE }))
    expect(html).toContain('RESEARCH ONLY · not a trade')
    expect(html).toContain('NOT TRADES')
    expect(html).not.toContain('ELIGIBLE TRADES')
  })
  it('lists eligible trades under their own heading', () => {
    const html = renderToStaticMarkup(createElement(DecisionFunnelPanel, { funnel: { ...NO_TRADE, state: 'TRADES', research_only: [], eligible: [{ symbol: 'INFY', decision_status: 'ENTER NOW', entry: 1500, stop: 1450, target: 1600 }] } }))
    expect(html).toContain('TRADES TODAY')
    expect(html).toContain('ELIGIBLE TRADES')
    expect(html).toContain('ENTER NOW')
  })
  it('renders nothing without a funnel', () => {
    expect(renderToStaticMarkup(createElement(DecisionFunnelPanel, { funnel: null }))).toBe('')
  })
})
