import { describe, expect, it } from 'vitest'
import { planReward, truthLabel } from './cardTruth'
import type { RecommendationCard } from './productApi'

// Synthetic values only (regression shape of the 2026-12-25 AEROFLEX card).
const base = {
  symbol: 'SYNTH', company: 'Synthetic', category_id: 'super_trends', category_label: 'Super Trends',
  action_badge: 'No judgment', risk_tier: 'Low', risk_label: 'Normal', setup_label: 'Watch',
  sector: 'X', score: 47, lifecycle: 'active', reco_tier_label: 'Watch',
  entry: 100, stop: 90, target: 120, cmp: 89, upside_to_target_pct: 34.8, upside_from_entry_pct: -11,
} as unknown as RecommendationCard

describe('card truth labels', () => {
  it('marks an invalidated setup and hides upside', () => {
    const card = { ...base, decision_truth: {
      classification: 'AVOID', setup_state: 'INVALIDATED',
      levels: { plan_reward_pct: 20, cmp_to_target_pct: null },
    } } as RecommendationCard
    expect(truthLabel(card)).toBe('AVOID · INVALIDATED')
    expect(planReward(card)).toBeNull()
  })

  it('uses entry→target reward, never CMP distance', () => {
    const card = { ...base, cmp: 95, decision_truth: {
      classification: 'WATCH', setup_state: 'ACTIVE', levels: { plan_reward_pct: 20 },
    } } as RecommendationCard
    expect(planReward(card)).toBe(20)
    expect(truthLabel(card)).toBe('Watch')
  })

  it('shows SHADOW for a retired strategy', () => {
    const card = { ...base, decision_truth: { classification: 'SHADOW', setup_state: 'ACTIVE' } } as RecommendationCard
    expect(truthLabel(card)).toBe('SHADOW')
  })
})
