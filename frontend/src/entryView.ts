import { pct } from './format'

type Price = number | null | undefined
type Levels = { entry?: Price; buy_zone_low?: Price; buy_zone_high?: Price; target?: Price }

function valid(value: Price): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value > 0
}

// Use the same entry basis for both the price and its gross return.
// A quote or a stale precomputed percentage cannot substitute for a missing entry.
export function entryView(card: Levels) {
  const low = card.buy_zone_low ?? card.entry
  const high = card.buy_zone_high ?? low
  if (!valid(low) || !valid(high) || high < low) return null
  const target = card.target
  const range = high !== low
  const gross = (price: number) => valid(target) ? 100 * (target - price) / price : null
  const min = gross(high)
  const max = gross(low)
  const text = range && min != null && max != null ? `${pct(min)} to ${pct(max)}` : pct(min)
  return { low, high, range, text, downside: min != null && min < 0 }
}

export function evidenceLabel(score: Price, maxPoints: Price) {
  if (score == null || !Number.isFinite(score)) return 'Unmeasured'
  return valid(maxPoints) ? `Score ${score} · weight ${maxPoints} pts` : `Score ${score}`
}
