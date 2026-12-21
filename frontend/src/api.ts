import { reconcileDashboard } from './dashboardResilience'
import { DASHBOARD_FETCH_TIMEOUT_MS, fetchJson } from './http'
import { readSessionJson } from './sessionMemory'
import type { ChartBar, ControlName, DashboardPayload, OperationRecord } from './types'

function request<T>(url: string, init?: RequestInit & { timeoutMs?: number }): Promise<T> {
  return fetchJson<T>(url, { headers: { Accept: 'application/json' }, ...init })
}

export const fetchDashboard = async (): Promise<DashboardPayload> => {
  const incoming = await request<DashboardPayload>('/api/dashboard', { timeoutMs: DASHBOARD_FETCH_TIMEOUT_MS })
  const previous = readSessionJson<DashboardPayload>('quantterm-dashboard')
  return previous ? reconcileDashboard(previous, incoming) : incoming
}

export type AccessMode = {
  public_read_only: boolean
  mutation_policy: 'PRIVATE_OPERATOR' | 'READ_ONLY' | 'OPERATOR_TOKEN_REQUIRED' | string
  operator_token_configured: boolean
  unsafe_methods: string[]
  live_money_unlocked: boolean
}

export const fetchAccessMode = (): Promise<AccessMode> =>
  request<AccessMode>('/api/access', { timeoutMs: 4_000 })

export const fetchHealth = (): Promise<{
  ok: boolean
  service?: string
  lifecycle?: string
  reason?: string
  history?: { current?: boolean | null; provenance?: string; provenance_label?: string }
  /** Canonical non-secret access projection, re-verified on every probe. */
  access?: unknown
  operating_state?: { state: string; flags?: string[]; text?: string }
  resources?: {
    state?: string
    reason?: string
    api?: { pid?: number; fd_count?: number; fd_soft_limit?: number; fd_used_pct?: number }
    market_ops?: { pid?: number; fd_count?: number }
    active_operation_age_s?: number | null
    oldest_running_operation?: { kind?: string; age_s?: number; operation_id?: string } | null
  }
}> =>
  request('/api/health', { timeoutMs: 8_000 })

export const fetchChart = (symbol: string): Promise<{ symbol: string; bars: ChartBar[] }> =>
  request<{ symbol: string; bars: ChartBar[] }>(`/api/chart/${encodeURIComponent(symbol)}`)

export const fetchOperation = (operationId: string): Promise<OperationRecord> =>
  request<OperationRecord>(`/api/operations/${encodeURIComponent(operationId)}`)

export const fetchOperationsPayload = (): Promise<DashboardPayload['operations']> =>
  request<DashboardPayload['operations']>('/api/operations')

export const sendControl = (
  control: ControlName,
): Promise<{
  accepted: boolean
  control: string
  control_id?: string
  operation_id?: string
  operation_status?: string
  created?: boolean
}> =>
  request(`/api/controls/${control}`, { method: 'POST' })
