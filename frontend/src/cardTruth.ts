import type { RecommendationCard } from './productApi'

/** One classification for list and sheet: the canonical card truth
 * (product/card_truth.py) when it says anything other than WATCH,
 * else the tier label. An invalidated setup is always marked. */
export function truthLabel(card: RecommendationCard): string {
  const truth = card.decision_truth
  if (truth && truth.classification && truth.classification !== 'WATCH') {
    return truth.setup_state === 'INVALIDATED' ? 'AVOID · INVALIDATED' : truth.classification
  }
  return card.reco_tier_label || card.opportunity_label || 'WATCH'
}

/** Plan reward is entry→target (same basis as reward:risk); null when the
 * setup is invalidated or levels are incomplete. Never CMP-vs-entry. */
export function planReward(card: RecommendationCard): number | null {
  const truth = card.decision_truth
  if (!truth) return card.upside_to_target_pct ?? null
  if (truth.setup_state !== 'ACTIVE') return null
  return truth.levels?.plan_reward_pct ?? null
}
