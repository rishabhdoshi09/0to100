import { describe, expect, it } from 'vitest'
import { dayHeadline, fmtRupee, HORIZON_TABS, probabilityText, stateClass } from './dailyDesk'

describe('daily desk truth rules', () => {
  it('shows insufficient evidence instead of a number when a probability is unavailable', () => {
    expect(probabilityText(null)).toBe('insufficient evidence')
    expect(probabilityText({ available: false, text: '70%' })).toBe('insufficient evidence')
    expect(probabilityText({ available: true, text: '55% (80% range 50%-60%)', quality: 'DESCRIPTIVE, NOT CALIBRATED' }))
      .toBe('55% (80% range 50%-60%) · DESCRIPTIVE, NOT CALIBRATED')
  })

  it('never presents an exploration day as validated', () => {
    expect(dayHeadline({ day_state: 'EXPLORATION' })).toBe('EXPLORATION ONLY · NOTHING VALIDATED')
    expect(dayHeadline({ day_state: 'NO TRADE' })).toBe('NO TRADE TODAY')
    expect(dayHeadline({ day_state: 'NOT READY' })).toBe('DESK NOT READY')
    expect(dayHeadline({ day_state: 'VALIDATED' })).toBe('VALIDATED TRADES TODAY')
  })

  it('maps the five decision states and falls back to no-trade styling', () => {
    expect(['ENTER NOW', 'WAIT FOR TRIGGER', 'RESEARCH ONLY', 'AVOID', 'NO TRADE'].map(stateClass))
      .toEqual(['state-enter', 'state-wait', 'state-research', 'state-avoid', 'state-none'])
    expect(stateClass('SOMETHING ELSE')).toBe('state-none')
  })

  it('has the three holding-period tabs and prints a missing price as a dash, never zero', () => {
    expect([...HORIZON_TABS]).toEqual(['SWING', 'POSITIONAL', 'INTRADAY'])
    expect(fmtRupee(null)).toBe('—')
    expect(fmtRupee(1234.5)).toBe('₹1,234.5')
  })
})
