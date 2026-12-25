import { expect, it } from 'vitest'
import { entryView, evidenceLabel } from './entryView'

it('uses the displayed entry even with competing quote and return fields', () => {
  const card = { cmp: 532.50, entry: 585, target: 684.30, upside_to_target_pct: 28.50, upside_from_entry_pct: 42 }
  expect(entryView(card)?.text).toBe('+16.97%')
  expect(entryView({ ...card, entry: null })).toBeNull()
})

it('shows the entire zone in ascending return order', () => {
  expect(entryView({ entry: 80, buy_zone_low: 100, buy_zone_high: 110, target: 132 })?.text).toBe('+20.00% to +32.00%')
  expect(entryView({ buy_zone_low: 100, buy_zone_high: 100, target: 110 })?.text).toBe('+10.00%')
})

it('rejects missing, invalid or reversed levels', () => {
  for (const entry of [0, -1, NaN, Infinity, null, undefined]) expect(entryView({ entry, target: 110 })).toBeNull()
  expect(entryView({ buy_zone_low: 120, buy_zone_high: 100 })).toBeNull()
  expect(entryView({ entry: 100 })?.text).toBe('—')
  expect(entryView({ entry: 100, target: 0 })?.text).toBe('—')
})

it('preserves downside and distinguishes zero evidence from missing evidence', () => {
  expect(entryView({ entry: 100, target: 90 })?.text).toBe('-10.00%')
  expect(evidenceLabel(96.2, 30)).toBe('Score 96.2 · weight 30 pts')
  expect(evidenceLabel(0, 20)).toBe('Score 0 · weight 20 pts')
  expect(evidenceLabel(null, 20)).toBe('Unmeasured')
})
